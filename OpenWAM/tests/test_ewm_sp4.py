"""Portable SP4 presets, event conditioning, luma targets and cache bounds."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openwam.dataloader.utils.rgb_frame_cache import CACHE_FORMAT, RGBFrameCache, file_signature
from openwam.model.architectures.ewm_checkpoint import normalize_policy_payload
from openwam.model.architectures.lean_event_codec import LeanEventCodec
from openwam.model.architectures.lean_rgb_codec import LeanRGBCodec
from openwam.model.architectures.rgb_difference import bipolar_difference
from scripts.train_ewm.sp4_config import preset
from tests.test_ewm_model import FakeLeanVAE, small_model, small_batch


@pytest.mark.parametrize("name,mode,widths", [
    ("event_action_small", "joint", (384, 512)),
    ("event_action_large", "joint", (1280, 896)),
    ("rgb_action_small", "rgb_action", (384, 512)),
    ("rgb_action_large", "rgb_action", (1280, 896)),
    ("rgb_action_event_medium", "rgb_action_event", (768, 512)),
    ("rgb_action_event_large", "rgb_action_event", (1280, 896)),
    ("rgb_diff_medium", "rgb_diff_action", (768, 512)),
])
def test_preset(name, mode, widths):
    cfg = preset(name)
    assert cfg.model.get("training_mode", "joint") == mode
    assert (cfg.model.visual_hidden_dim, cfg.model.action_hidden_dim) == widths
    assert cfg.model.dim == 768 and cfg.model.event_patch_size == 4
    assert cfg.model.event_temporal_downsample == 2
    assert cfg.model.event_horizon == cfg.dataloader.chunk_size == 24
    assert cfg.training.max_steps == 80000 and len(cfg.dataloader.tasks) == 8
    assert cfg.dataloader.event_camera_mode == cfg.model.event_camera_mode == "dual"


def test_adjacent_luma_polarities_before_temporal_sampling():
    gray = torch.tensor([100, 120, 110, 110, 255, 0], dtype=torch.uint8)
    video = gray.view(1, -1, 1, 1, 1, 1).expand(-1, -1, 2, 3, 1, 1)
    result = bipolar_difference(video[:, 0], video[:, 1:], 40)
    expected = torch.tensor([[0., .5], [.25, 0.], [0., 0.], [0., 1.], [1., 0.]])
    torch.testing.assert_close(result[0, :, 0, :, 0, 0], expected)


@pytest.mark.parametrize("mode", ["rgb_action_event", "rgb_diff_action"])
def test_event_conditioning_and_forecast(mode):
    rgb = mode == "rgb_action_event"
    codec = (LeanRGBCodec if rgb else LeanEventCodec)(vae=FakeLeanVAE())
    model = small_model(training_mode=mode, visual_hidden_dim=24, expert_init_seed=23,
                        event_codec_impl="leanvae16_rgb_joint" if rgb else "leanvae16_joint",
                        event_codec=codec, rgb_diff_clip=None if rgb else 40,
                        event_camera_mode="dual", event_patch_size=4, event_temporal_compression=4)
    batch = small_batch(4, cameras=2)
    del batch["future_voxel"]
    batch["obs_rgb"] = batch["obs_video"]
    batch["future_rgb"] = torch.randint(256, (1, 4, 2, 3, 32, 32), dtype=torch.uint8)
    metrics = model(batch, diagnostics=True)
    torch.testing.assert_close(metrics["loss"], metrics["loss_action"] + metrics["loss_rgb" if rgb else "loss_rgb_diff"])
    metrics["loss"].backward()
    for head in (model.event_head, model.action_head):
        assert torch.isfinite(head[-1].weight.grad).all()
    inputs = {k: v for k, v in batch.items() if k not in ("action", "future_rgb")}
    if not rgb:
        del inputs["obs_rgb"]
    out = model.sample_policy(inputs, horizon=4, num_steps=1, return_observed_latent=True,
                              normalizer=SimpleNamespace(denormalize_action=lambda a: a))
    anchor = codec.encode(inputs["obs_rgb" if rgb else "obs_voxel"][:, None])[:, 0]
    torch.testing.assert_close(out["observed_latent"], anchor)
    forecast = out["future_rgb" if rgb else "future_rgb_diff"]
    assert forecast.shape == (1, 4, 2, 3 if rgb else 2, 32, 32)
    assert out["action"].shape == (1, 4, 7)
    with pytest.raises(ValueError, match="incompatible"):
        normalize_policy_payload({"format": "ewm_wan_latent_v2", "model_config": {"training_mode": mode}})


def test_cache_offsets_and_stale_source(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"source")
    array = tmp_path / "frames.npy"
    frames = np.arange(4 * 3 * 2 * 2, dtype=np.uint8).reshape(4, 3, 2, 2)
    np.save(array, frames)
    manifest = dict(format=CACHE_FORMAT, shape=[3, 2, 2],
                    arrays={array.name: dict(cache_bytes=array.stat().st_size, frames=4)},
                    files={video.name: dict(source=file_signature(video), array=array.name, offset=1, frames=3)})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    cache = RGBFrameCache(tmp_path, tmp_path, 2, 2)
    np.testing.assert_array_equal(cache.read(video, np.array([0, 2, 2])), frames[[1, 3, 3]])
    with pytest.raises(IndexError):
        cache.read(video, np.array([3]))
    video.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source changed"):
        RGBFrameCache(tmp_path, tmp_path, 2, 2)
