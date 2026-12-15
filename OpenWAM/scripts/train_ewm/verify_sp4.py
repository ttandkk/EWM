"""Verify real SP4 inputs, gradients and both training and inference anchors."""
import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch
from scripts.train_ewm.sp4_config import preset
from torch.utils.data import default_collate
from openwam.model.architectures.ewm_checkpoint import normalize_policy_payload
from openwam.model.architectures.rgb_difference import bipolar_difference
from openwam.dataloader.registry import build_dataset
from openwam.model.architectures.ewm import EWMModel

def verify_rgb_event(size):
    cfg = preset("rgb_action_event_" + size)
    rgb = preset("rgb_action_large")
    event = preset("event_action_large")
    model = EWMModel.from_config(cfg.model)
    widths = (cfg.model.visual_hidden_dim, cfg.model.action_hidden_dim)
    assert all((b.event.qkv.in_features, b.action.qkv.in_features) == widths for b in model.blocks)
    print("Trainable parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))
    hybrid = build_dataset(cfg.dataloader)
    event_data = build_dataset(event.dataloader)
    rgb_data = build_dataset(rgb.dataloader)
    assert hybrid.lengths == event_data.lengths == rgb_data.lengths
    for task, length in enumerate(hybrid.lengths):
        for window in (17, length - 1):
            item, reference, rgb_reference = (data[task, window] for data in (hybrid, event_data, rgb_data))
            assert item.keys() == rgb_reference.keys() | {"obs_voxel"}
            for key in rgb_reference:
                if isinstance(item[key], torch.Tensor):
                    assert torch.equal(item[key], rgb_reference[key]), (task, window, key)
                else:
                    assert item[key] == rgb_reference[key]
            assert torch.equal(item["obs_voxel"], reference["obs_voxel"])
    print("PASS 16 windows (8 tasks, interior and tail), both camera events and all RGB/action fields", flush=True)

    # Use the full denoiser with spatially cropped inputs for the CPU check.
    codec = model.event_codec
    sample = hybrid[0,17]
    batch = {k:v[None] for k,v in sample.items() if isinstance(v, torch.Tensor)}
    for key in ("obs_rgb","future_rgb","obs_voxel"):
        batch[key] = batch[key][..., :32, :32].contiguous()
    ctx = (torch.zeros(1,2,cfg.model.dim), torch.ones(1,2,dtype=torch.bool))
    expected_event = codec.encode_event_observation(batch["obs_voxel"].float().clamp(0,15)/15)
    rgb_obs = codec.encode(batch["obs_rgb"][:,None])[:,0]
    assert not torch.allclose(expected_event,rgb_obs)
    with patch.object(model,"predict_velocity",wraps=model.predict_velocity) as predict, patch.object(
            model,"_decode_future",wraps=model._decode_future) as decode:
        result = model(batch,context=ctx,diagnostics=True)
        torch.testing.assert_close(predict.call_args.args[0],expected_event)
        rgb_clip = torch.cat((batch["obs_rgb"][:,None],batch["future_rgb"][:,1::2]),dim=1)
        torch.testing.assert_close(decode.call_args.args[0],codec.encode(rgb_clip)[:,0])
        torch.testing.assert_close(result["loss"],result["loss_action"]+result["loss_rgb"])
        result["loss"].backward()
        for head in (model.event_head,model.action_head):
            assert torch.isfinite(head[-1].weight.grad).all()
        out = model.sample_policy(batch,horizon=24,num_steps=1,context=ctx,
                 normalizer=SimpleNamespace(denormalize_action=lambda x:x),return_observed_latent=True)
        torch.testing.assert_close(predict.call_args.args[0],expected_event)
        torch.testing.assert_close(out["observed_latent"],rgb_obs)
        torch.testing.assert_close(decode.call_args.args[0],rgb_obs)
        assert out["future_latent"].shape[1:3] == (3,2) and out["action"].shape == (1,24,7)
    print("PASS real LeanVAE train/backward, inference event conditions, RGB decode anchors, 3 future slices", flush=True)


def verify_rgb_diff():
    cfg = preset("rgb_diff_medium")
    gray = torch.tensor([100,120,110,110,255,0],dtype=torch.uint8)
    video = gray.view(1,-1,1,1,1,1).expand(-1,-1,2,3,1,1)
    diff = bipolar_difference(video[:,0],video[:,1:],40)
    expected = torch.tensor([[0.,.5],[.25,0.],[0.,0.],[0.,1.],[1.,0.]])
    torch.testing.assert_close(diff[0,:,0,:,0,0],expected)
    print("PASS signed differences, polarity, clipping, zero motion", flush=True)

    data = build_dataset(cfg.dataloader)
    model = EWMModel.from_config(cfg.model)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 265233927
    assert all((b.event.qkv.in_features,b.action.qkv.in_features) == (768,512) for b in model.blocks)
    assert model.temporal_sampling.indices(24).tolist() == list(range(1,24,2))
    assert model.temporal_sampling.mask(torch.arange(24)[None] < 15).tolist() == [[True,False,False]]
    payload = normalize_policy_payload(dict(format="ewm_rgb_diff_action_latent_v1",
        model_config=dict(cfg.model), model=model.policy_state_dict()))
    model.load_policy_state_dict(payload["model"])
    print("PASS Medium model and policy format", params, flush=True)
    batch = default_collate([data[0,17]])
    assert "future_voxel" not in batch and batch["future_valid_mask"].all()
    # Independent reference from int32 RGB differences, sampled only after subtraction.
    frames = torch.cat((batch["obs_rgb"][:,None],batch["future_rgb"]),1).int()
    r,g,b = frames.diff(dim=1).unbind(3)
    signed = (299*r + 587*g + 114*b).float() / (1000 * cfg.model.rgb_diff_clip)
    expected = torch.stack((-signed,signed),3).clamp(0,1)[:,1::2]
    event = batch["obs_voxel"].float().clamp(0,15) / 15
    assert expected.abs().max() > 0
    with patch.object(model.event_codec,"encode",wraps=model.event_codec.encode) as encode, patch.object(
            model,"predict_velocity",wraps=model.predict_velocity) as predict:
        result = model(batch, diagnostics=True)
        clip = encode.call_args.args[0]
        assert clip.shape == (1,13,2,2,256,256)
        torch.testing.assert_close(clip[:,0],event)
        torch.testing.assert_close(clip[:,1:],expected)
        obs,_,noisy = predict.call_args.args[:3]
        assert noisy.shape == (1,3,2,16,32,32)
        tokens = (1 + noisy.size(1)) * noisy.size(2) * (32 // cfg.model.event_patch_size)**2
        assert tokens == 512
        torch.testing.assert_close(result["loss"],result["loss_action"] + result["loss_rgb_diff"])
        assert torch.isfinite(result["rgb_diff_x0_mse"])
        result["loss"].backward()
        for head in (model.event_head,model.action_head):
            grad = head[-1].weight.grad
            assert torch.isfinite(grad).all() and grad.abs().max() > 0
        print("PASS real 256x256 dual-camera forward/backward, 512 tokens", {k:float(v.detach()) for k,v in result.items()},flush=True)
        model.zero_grad(set_to_none=True)
        inputs = {k:batch[k] for k in ("obs_voxel","current_dino_features","proprio","prompt")}
        sampled = model.sample_policy(inputs,horizon=24,normalizer=data.normalizer,num_steps=1)
        inference_obs = predict.call_args.args[0]
        torch.testing.assert_close(inference_obs,model.event_codec.encode(event[:,None])[:,0])
        assert sampled["future_rgb_diff"].shape == (1,24,2,2,256,256)
        assert sampled["action"].shape == (1,24,7)
        print("PASS current-only inference and bipolar decode", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("rgb_diff_medium", "rgb_action_event_medium", "rgb_action_event_large"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.variant == "rgb_diff_medium":
        verify_rgb_diff()
    else:
        verify_rgb_event(args.variant.rsplit("_", 1)[1])
