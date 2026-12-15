import pytest
import torch
from safetensors.torch import load_file, save_file

from openwam.dataloader.piper_alpha_cache import PiperAlphaCache, cached_inputs, file_sha256
from openwam.model.architectures.base import BaseWAMArchitecture


def test_cached_inputs_keep_usable_clip_and_prompt_shapes():
    frames = torch.randn(48, 3, 24, 20, dtype=torch.bfloat16)
    text = torch.randn(512, 4096, dtype=torch.bfloat16)
    sample = {"piper_alpha_encodings": {"input_latents": frames, "context": text, "seq_lens": torch.tensor(19)}}
    result = cached_inputs([sample], dtype=torch.bfloat16, device="cpu")
    assert result["input_latents"].shape == (1, 48, 3, 24, 20)
    assert torch.equal(result["first_frame_latents"], frames[None, :, :1])
    assert result["first_frame_latents"].data_ptr() != result["input_latents"].data_ptr()
    assert result["seq_lens"].tolist() == [19]
    assert torch.equal(result["context"][0], text)
    assert (result["num_frames"], result["height"], result["width"]) == (9, 384, 320)


def test_text_table_uses_the_actual_local_batch_and_rebuilds_padding(tmp_path):
    path = tmp_path / "batch_text.safetensors"
    base = torch.arange(2 * 3 * 4).reshape(2, 3, 4).bfloat16()
    base[0, 2:] = 0
    save_file(
        {
            "contexts": torch.stack([base, base * 2]),
            "seq_lens": torch.tensor([2, 3]),
            "batch_to_table": torch.tensor([0, 1]),
        },
        str(path),
    )
    source = dict(table_path=str(path), table_sha256=file_sha256(path), input_latents=torch.zeros(2, 1, 1, 1))
    samples = [{"piper_alpha_encodings": dict(source, prompt_id=i)} for i in (1, 0)]
    for size in (1, 2):
        features = cached_inputs(samples[:size], dtype=torch.bfloat16, device="cpu")
        assert torch.equal(features["context"][:, :3], base[[1, 0][:size]] * size)
        assert features["context"].shape == (size, 512, 4)
        assert features["context"][:, 3:].count_nonzero() == 0
        assert features["seq_lens"].tolist() == [3, 2][:size]
    with pytest.raises(ValueError, match="local batch"):
        cached_inputs(samples * 2, dtype=torch.bfloat16, device="cpu")


def test_detach_only_frozen_components_and_export_full_checkpoint(tmp_path):
    backbone = torch.nn.Module()
    backbone.needs_first_frame_skip = True
    backbone.video_encoder = None
    for key in ("vae", "text_encoder", "dit"):
        setattr(backbone, key, torch.nn.Linear(3, 2, bias=False))
    arch = torch.nn.Module()
    arch.video_backbone = backbone
    org = tmp_path / "original.safetensors"
    save_file(arch.state_dict(), str(org))
    cache = object.__new__(PiperAlphaCache)
    cache.weights_sha256 = file_sha256(org)
    with pytest.raises(ValueError, match="frozen"):
        cache.detach_frozen_encoders(arch, str(org))
    for key in ("vae", "text_encoder"):
        getattr(backbone, key).eval().requires_grad_(False)
    cache.detach_frozen_encoders(arch, str(org))
    assert backbone.vae is None and backbone.text_encoder is None
    assert backbone.dit.weight.requires_grad
    with torch.no_grad():
        backbone.dit.weight.add_(1)
    exported = tmp_path / "after.safetensors"
    BaseWAMArchitecture.save_checkpoint(arch, str(exported))
    tensors = load_file(str(exported))
    before = load_file(str(org))
    assert before.keys() == tensors.keys()
    assert torch.equal(tensors["video_backbone.vae.weight"], before["video_backbone.vae.weight"])
    assert torch.equal(tensors["video_backbone.text_encoder.weight"], before["video_backbone.text_encoder.weight"])
    assert torch.equal(tensors["video_backbone.dit.weight"], before["video_backbone.dit.weight"] + 1)


def test_two_steps_share_frozen_weights_and_native_loader_restores_both(tmp_path):
    from openwam.dataloader.piper_alpha_cache import save_piper_weight_shards

    model = torch.nn.Module()
    model.video_backbone = torch.nn.Module()
    model.video_backbone.vae = torch.nn.Linear(2, 2)
    model.action = torch.nn.Linear(2, 1)
    source = tmp_path / "foundation.safetensors"
    save_file(model.state_dict(), str(source))
    original = model.video_backbone.vae.weight.detach().clone()
    steps = [tmp_path / f"checkpoint_step_{i}.safetensors" for i in (10000, 20000)]
    for i, step in enumerate(steps):
        state = {k: torch.full_like(v, i + 1) for k, v in model.state_dict().items() if k.startswith("action.")}
        save_piper_weight_shards(step, state, source)
    assert len(list(tmp_path.glob("*frozen*.safetensors"))) == 1
    for i, step in enumerate(steps):
        model.video_backbone.vae.weight.data.zero_()
        BaseWAMArchitecture.load_checkpoint(model, str(step))
        assert torch.equal(model.video_backbone.vae.weight, original)
        assert torch.all(model.action.weight == i + 1)
