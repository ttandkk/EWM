import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from piper_policies.contract import action_reply, validate_request
from piper_policies.metadata import hello_metadata, load_metadata
from piper_policies.resources import ResourceResolver


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "checkpoint_step_42.pt").write_bytes(b"test checkpoint content")
    (tmp_path / "config.yaml").write_text("model:\n  training_mode: joint\n  event_camera_mode: dual\n  voxel_bins: 1\ndataloader:\n  chunk_size: 4\n")
    stats = dict(version=1, voxel=dict(num_bins=1, count_clip=15), sources=dict(conveyor=dict(
        dataset_dir="/old/dataset", collection_sha256="a" * 64, input_signature="b" * 64)))
    (tmp_path / "normalization.json").write_text(json.dumps(stats))
    return tmp_path


@pytest.fixture
def descriptor(bundle):
    return load_metadata(bundle)[3]


def observation(descriptor):
    request = dict(op="predict", raw=True, seed=4, sampling_steps=2, action_chunk_size=3,
                   prompt="move the object", step=42, observation_step=3, observation_time_s=.1,
                   timing=dict(obs_video_time_s=.1, proprio_time_s=.1, obs_event_start_s=2/30, obs_event_end_s=.1))
    request["event_time_contract" if descriptor["mode"] in ("joint", "rgb_action_event", "rgb_diff_action") else "observation_contract"] = descriptor[
        "event_time_contract" if descriptor["mode"] in ("joint", "rgb_action_event", "rgb_diff_action") else "observation_contract"]
    arrays = dict(obs_video=np.zeros((2, 3, 256, 256), np.uint8), proprio=np.zeros(8, np.float32))
    if descriptor["mode"] in ("joint", "rgb_action_event", "rgb_diff_action"):
        arrays["obs_voxel"] = np.zeros((2, 2, 256, 256), np.float32)
    return request, arrays


def test_content_identity_survives_relocation(bundle, tmp_path):
    import shutil
    descriptor = load_metadata(bundle)[3]
    moved = tmp_path / "moved" / "model"
    shutil.copytree(bundle, moved, ignore=shutil.ignore_patterns("moved"))
    assert load_metadata(moved)[3] == descriptor
    source = descriptor["training_data"]["conveyor"]
    assert "dataset_dir" not in source and "input_signature" not in source
    assert source["collection_sha256"] == "a" * 64
    assert source["legacy_input_signature"] == "b" * 64
    (moved / "normalization.json").write_text((moved / "normalization.json").read_text() + " ")
    assert load_metadata(moved)[3]["normalization_sha256"] != descriptor["normalization_sha256"]


def test_path_maps_use_boundaries_and_allowlisted_fields(tmp_path):
    resolver = ResourceResolver(project_root=tmp_path, pretrained_root=tmp_path / "weights",
                                path_maps=["/old=/moved", "/old/specific=/precise"])
    config = dict(dino_path="/old/specific/dino", text_path="/oldish/text", event_vae_path="/host/pretrained/vae", prompt="/old/prompt")
    relocated = resolver.ewm_model_config(config)
    assert relocated == dict(dino_path="/precise/dino", text_path="/oldish/text", event_vae_path=str(tmp_path / "weights/vae"), prompt="/old/prompt")
    assert config["dino_path"] == "/old/specific/dino"
    cfg = OmegaConf.create({"model": {"action_dit_pretrained_path": "relative.pt", "model_id": "vendor/model"}, "data": {"dataset_dir": "/old/data"}})
    moved = resolver.config(cfg, "fastwam")
    assert moved.model.action_dit_pretrained_path == str(tmp_path / "relative.pt")
    assert moved.model.model_id == "vendor/model" and moved.data.dataset_dir == "/old/data"


def test_roundtrip_action_plan(descriptor):
    from piper_bench.evaluation.wire import encode_message, decode_message
    request, arrays = observation(descriptor)
    header, decoded = decode_message(encode_message(request, arrays))
    obs = validate_request(header, decoded, descriptor)
    reply, actions = action_reply(np.ones((4, 7)), obs, descriptor, .023, prediction_recorded=False)
    reply, actions = decode_message(encode_message(reply, actions))
    assert actions["executed_actions"].shape == (3, 7)
    assert actions["executed_actions"].dtype == np.float32
    assert reply["observation_time_s"] == .1 and reply["observation_step"] == 3
    assert reply["control_hz"] == 30 and reply["inference_seconds"] == .023


@pytest.mark.parametrize("mode,cameras", [("rgb_action", 2), ("rgb_action", 1), ("joint", 2), ("rgb_action_event", 2)])
def test_hello_camera_count_reaches_post_trial_decoder(descriptor, monkeypatch, mode, cameras):
    from types import SimpleNamespace
    from piper_bench.evaluation import prediction_recording as recording
    from piper_bench.evaluation.wire import encode_message, decode_message

    descriptor = {**descriptor, "mode": mode, "event_cameras": cameras,
                  "event_camera_mode": "dual" if cameras == 2 else "wrist_only"}
    original = dict(descriptor)
    hello, _ = decode_message(encode_message(hello_metadata(descriptor)))
    assert descriptor == original
    assert hello["policy_descriptor"] == original
    rgb = mode in ("rgb_action", "rgb_action_event")
    if rgb:
        assert hello["rgb_cameras"] == cameras
    else:
        assert "rgb_cameras" not in hello
        assert hello["event_cameras"] == cameras
        return  # Event rendering needs OpenCV/GL; this regression targets RGB metadata.
    values = np.zeros((4, cameras, 3 if rgb else 2, 256, 256),
                      dtype=np.uint8 if rgb else np.float32)
    kind = "rgb" if rgb else "events"

    def request(conn, message):
        if message["op"] == "visualization_end":
            return {"recorded_predictions": 1, "peak_archive_bytes": 0}, {}
        return decode_message(encode_message(
            {"source_observation_step": 0, "prediction_kind": kind},
            {"future_rgb" if rgb else "future_voxel": values}))

    def append(path, rows, *, decode, cameras, **kwargs):
        result, _ = decode(0)
        assert result.shape == values.shape
        assert len(cameras) == values.shape[1]
        return {"decoded_predictions": 1}

    monkeypatch.setattr(recording, "append_prediction_video", append)
    args = SimpleNamespace(_prediction_session="regression", policy_mode=mode,
                           record_predictions=True, predicted_event_threshold=1 / 30,
                           predicted_event_min_neighbors=0)
    result = recording.finish_recording(args, None, hello, request,
                                       SimpleNamespace(path="unused", ffmpeg="unused"), [], None)
    assert result["decoded_predictions"] == 1
    assert result["prediction_decode_phase"] == "post_trial"
    assert result["prediction_decode_in_equivalent_latency"] is False


@pytest.mark.parametrize("change", [
    {"step": 43}, {"raw": False}, {"raw_observation": False}, {"control_hz": 60}, {"observation_step": 4},
    {"observation_time_s": float("nan")}, {"observation_row_offset": 1},
    {"action_chunk_size": 5}, {"sampling_steps": 0}, {"seed": -1}, {"prompt": ""},
    {"event_time_contract": "old"}, {"decode_future_events": True},
    {"timing": {"obs_video_time_s": .1, "proprio_time_s": .1, "obs_event_start_s": .1, "obs_event_end_s": .1}},
])
def test_invalid_requests_fail_before_inference(descriptor, change):
    request, arrays = observation(descriptor)
    request.update(change)
    with pytest.raises(ValueError):
        validate_request(request, arrays, descriptor)


def test_array_contract_and_no_future_labels(descriptor):
    request, arrays = observation(descriptor)
    arrays["future_voxel"] = arrays["obs_voxel"]
    with pytest.raises(ValueError, match="exactly"):
        validate_request(request, arrays, descriptor)
    del arrays["future_voxel"]
    arrays["proprio"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_request(request, arrays, descriptor)


@pytest.mark.parametrize("mode", ["joint", "action_only", "rgb_action"])
def test_real_websocket_and_inference_thread(descriptor, tmp_path, mode):
    descriptor.update(mode=mode, observation_contract=("rgb_state_pre_action_rgb_latent_v1" if mode == "rgb_action" else "rgb_state_pre_action_v1"))
    from websockets.sync.client import connect
    from piper_bench.evaluation.wire import decode_message, encode_message
    from piper_policies.server import serve_policy
    owner_ids, errors = [], []

    class Policy:
        def __init__(self):
            self.descriptor = descriptor
        def handle(self, request, arrays):
            owner_ids.append(threading.get_ident())
            obs = validate_request(request, arrays, self.descriptor)
            return action_reply(np.zeros((4, 7)), obs, self.descriptor, .01)

    ready = tmp_path / "ready.json"
    def run():
        try:
            serve_policy(Policy(), ready_file=ready)
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.monotonic() + 10
    while not ready.exists() and not errors and time.monotonic() < deadline:
        time.sleep(.02)
    assert not errors
    metadata = json.loads(ready.read_text())
    with connect(metadata["url"], max_size=16 * 1024**2, compression=None) as socket:
        socket.send(encode_message({"op": "hello"}))
        hello, _ = decode_message(socket.recv())
        assert hello["policy_descriptor"] == descriptor
        assert hello["training_mode"] == mode
        request, arrays = observation(descriptor)
        socket.send(encode_message({**request, "seed": -1}, arrays))
        assert decode_message(socket.recv())[0]["ok"] is False
        socket.send(encode_message(request, arrays))
        reply, actions = decode_message(socket.recv())
        assert reply["ok"] and actions["executed_actions"].shape == (3, 7)
        socket.send(encode_message({"op": "shutdown"}))
        assert decode_message(socket.recv())[0]["ok"]
    thread.join(timeout=10)
    assert not thread.is_alive() and not errors
    assert set(owner_ids) == {thread.ident}
    assert not ready.exists()


def test_describe_does_not_import_models(bundle):
    import subprocess
    import sys
    code = "from piper_policies.cli import main; main(['describe','--checkpoint-dir',%r]); import sys; assert 'torch' not in sys.modules; assert 'sapien' not in sys.modules" % str(bundle)
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["checkpoint_step"] == 42


def test_explicit_checkpoint_step_selects_older_file_and_rejects_ambiguity(bundle):
    from piper_policies.metadata import select_checkpoint
    (bundle / "checkpoint_step_100.pt").write_bytes(b"newer")
    assert select_checkpoint(bundle, "ewm", checkpoint_step=42)[1] == 42
    assert select_checkpoint(bundle, "ewm")[1] == 100
    (bundle / "checkpoint_step_000042.pt").write_bytes(b"duplicate step")
    with pytest.raises(ValueError, match="ambiguous"):
        select_checkpoint(bundle, "ewm", checkpoint_step=42)


def test_pooled_normalization_file_sources_are_verified(bundle, tmp_path):
    import hashlib
    from piper_bench.evaluation.runner import verify_policy_data
    dataset = tmp_path / "dataset"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "piper_collection_config.json").write_text("{}")
    sources = {}
    for name in ("info.json", "ewm_normalization_stats.json"):
        (meta / name).write_text('{"test": 1}')
        sources[f"datasets/piper_conveyor/meta/{name}"] = hashlib.sha256((meta / name).read_bytes()).hexdigest()
    sources["datasets/piper_conveyor/data/chunk-000/file-000.parquet"] = [123, 456]
    stats_path = bundle / "normalization.json"
    stats = json.loads(stats_path.read_text())
    stats.update(source_stats="eight_dynamic_pooled_raw_train_rows", tasks=["conveyor"], sources=sources)
    stats_path.write_text(json.dumps(stats))
    original = stats_path.read_bytes()
    descriptor = load_metadata(bundle)[3]
    result = verify_policy_data(descriptor, "conveyor", dataset, None)
    assert result["status"] == "verified"
    assert result["scope"] == "training_info_and_normalization_metadata"
    assert stats_path.read_bytes() == original
    with pytest.raises(ValueError, match="does not contain task"):
        verify_policy_data(descriptor, "moving_carton", dataset, None)
    (meta / "info.json").write_text('{"test": 2}')
    with pytest.raises(ValueError, match="metadata differs: info.json"):
        verify_policy_data(descriptor, "conveyor", dataset, None)
    del sources["datasets/piper_conveyor/meta/info.json"]
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="missing/invalid pooled"):
        load_metadata(bundle)


@pytest.mark.parametrize("mode,kind", [("rgb_action_event", "rgb"), ("rgb_diff_action", "rgb_diff")])
def test_event_conditioned_descriptor(bundle, mode, kind):
    from types import SimpleNamespace
    from piper_bench.evaluation.policy_client import validate_descriptor

    cfg = OmegaConf.load(bundle / "config.yaml")
    cfg.model.training_mode = mode
    cfg.dataloader.type = "ewm_piper_multitask_rgb_action_event"
    OmegaConf.save(cfg, bundle / "config.yaml")
    d = load_metadata(bundle)[3]
    assert d["prediction_kind"] == kind
    args = SimpleNamespace(min_execution_steps=2, latency_controller="continuous", checkpoint_step=42,
                           record_predictions=True, decode_predicted_events=False)
    step, cameras = validate_descriptor(hello_metadata(d), args)
    assert args.policy_mode == mode and step == 42 and len(cameras) == 2
    header, arrays = observation(d)
    assert validate_request(header, arrays, d).voxel.shape == (2, 2, 256, 256)
    del arrays["obs_voxel"]
    with pytest.raises(ValueError, match="observation arrays"):
        validate_request(header, arrays, d)
