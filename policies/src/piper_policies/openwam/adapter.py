"""Piper image/state adapter around OpenWAM's native deployment engine."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from ..contract import action_reply, validate_request
from ..metadata import load_metadata
from ..resources import ResourceResolver
from .normalization import build_compatible_normalizer


class OpenWAMPolicy:
    alpha = False
    multiview = False
    compile_core = False

    def __init__(self, checkpoint_dir, *, device="cuda", resolver=None, compile_core=False,
                 compile_mode="default", **metadata_options):
        import torch
        from omegaconf import OmegaConf
        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.model_loader import load_from_checkpoint_dir

        cfg, checkpoint, stats, self.descriptor = load_metadata(checkpoint_dir, "openwam", **metadata_options)
        if stats != (Path(checkpoint_dir).resolve() / "normalization_stats.npy"):
            raise ValueError("OpenWAM native loader requires normalization_stats.npy in checkpoint-dir")
        cfg = (resolver or ResourceResolver()).config(cfg, "openwam")
        self.alpha = cfg.dataloader.get("type") == "piper_alpha"
        self.compile_core = compile_core
        self.compile_mode = compile_mode
        if self.compile_core:
            if not self.alpha or cfg.model.architecture.variant != "joint_self_attn":
                raise ValueError("Piper native compile requires OpenWAM-alpha joint_self_attn")
            OmegaConf.update(cfg, "optimization.compile", dict(enabled=True, self_attn=dict(
                torch_mode=compile_mode, dynamic=False)), force_add=True)
        if self.descriptor["post_trial_visualization_supported"]:
            from piper_bench.evaluation.prediction_recording import PredictionArchive
            self.archive = PredictionArchive()
        if self.alpha:
            from openwam.dataloader.piper_alpha import validate_alpha_canvas
            self.multiview = validate_alpha_canvas(cfg.dataloader)
        dims = (80, 80) if self.alpha else (7, 8)
        if ((int(cfg.model.architecture.action_dim), int(cfg.model.architecture.state_dim)) != dims
                or (not self.alpha and (int(cfg.dataloader.height), int(cfg.dataloader.width)) != (256, 512))
                or str(cfg.dataloader.action_mode) != "eef" or bool(cfg.dataloader.get("unify_action", False)) != self.alpha):
            raise ValueError("checkpoint is incompatible with the Piper dual-camera delta-EEF contract")
        stride = int(cfg.dataloader.get("video_stride", 1))
        horizon = self.descriptor["action_horizon"]
        if self.alpha:
            from openwam.dataloader.utils.unify_action import parse_unify_spec
            for key in ("unify_action_map", "unify_state_map"):
                slots = cfg.dataloader.get(key, cfg.dataloader.unify_action_map)
                if not np.array_equal(parse_unify_spec(slots, 80), np.arange(10)):
                    raise ValueError("Piper alpha expects the single-arm slots 0 through 9")
            if (horizon, stride) != (32, 4):
                raise ValueError("Piper alpha expects 32 actions and stride 4")
        if stride <= 0 or horizon % stride or (horizon // stride) % 4:
            raise ValueError("training horizon/video stride is incompatible with Wan video geometry")
        self.video_frames = horizon // stride + 1
        self.video_stride = stride
        cfg, self.model = load_from_checkpoint_dir(str(Path(checkpoint_dir).resolve()), device=device,
                                                   ckpt_name=str(checkpoint), config_override=cfg)
        if self.descriptor["normalization_adapter"]["mapping"]:
            self.model.attach_normalizer(build_compatible_normalizer(
                cfg, stats, self.descriptor["normalization_adapter"]))
        OmegaConf.update(cfg, "inference", {"denoise_steps": 20, "denoise_mode": "sync"}, merge=True, force_add=True)
        OmegaConf.update(cfg, "optimization.decode_video", False, force_add=True)
        self.engine = JointInferenceEngine(cfg, architecture=self.model)
        self.device = torch.device(device)

    def warmup(self, *, warmup_iters, benchmark_iters, sampling_steps, prompt):
        """Exercise the native request path before publishing server readiness."""
        if min(warmup_iters, benchmark_iters) < 0 or sampling_steps < 1:
            raise ValueError("Invalid warmup, benchmark or sampling steps")
        arrays = {"obs_video": np.zeros((2, 3, 256, 256), dtype=np.uint8),
                  "proprio": np.zeros(8, dtype=np.float32)}
        request = dict(op="predict", prompt=prompt, sampling_steps=sampling_steps,
                       observation_contract=self.descriptor["observation_contract"],
                       timing=dict(obs_video_time_s=0., proprio_time_s=0.))
        times = []
        for i in range(warmup_iters + benchmark_iters):
            reply, _ = self.handle(dict(request, seed=i), arrays)
            times.append(reply["inference_seconds"])
        self.optimization = dict(compile_core_active=self.compile_core, warmup_iters=warmup_iters,
                                 warmup_sampling_steps=sampling_steps,
                                 warmup_seconds=times[:warmup_iters],
                                 startup_benchmark=dict(iterations=benchmark_iters,
                                                        inference_seconds=times[warmup_iters:]))
        if self.compile_core:
            self.optimization.update(compile_mode=self.compile_mode, compiled_mot_calls=self.model.compiled_mot_calls)
        print(f"OpenWAM startup timing (seconds): {self.optimization}", flush=True)

    def decode_rgb(self, observed, future):
        import torch
        from PIL import Image

        canvas = self.model.video_backbone.decode_video(torch.cat((observed, future), dim=2), tiled=False)
        if len(canvas) != self.video_frames:
            raise ValueError("Wan decoder output length differs from training video geometry")
        panels = []
        for frame in canvas[1:]:
            if self.multiview:
                if frame.size != (320, 384):
                    raise ValueError("Unexpected alpha video canvas size")
                boxes = [(0, 0, 320, 256), (0, 256, 160, 384)]
            else:
                if frame.size != (512, 256):
                    raise ValueError("Unexpected horizontal video canvas size")
                boxes = [(0, 0, 256, 256), (256, 0, 512, 256)]
            panels.append([np.asarray(frame.crop(box).resize((256, 256), Image.Resampling.BILINEAR))
                           for box in boxes])
        return np.ascontiguousarray(np.asarray(panels).transpose(0, 1, 4, 2, 3))

    def handle(self, request, arrays):
        import torch
        from PIL import Image

        if request.get("op", "").startswith("visualization_") and self.descriptor["post_trial_visualization_supported"]:
            return self.archive.handle(request, self.model, decode_rgb=self.decode_rgb, frame_stride=self.video_stride)
        if request.get("op") != "predict":
            raise ValueError("Unknown OpenWAM operation")
        obs = validate_request(request, arrays, self.descriptor)
        front, wrist = (Image.fromarray(view.transpose(1, 2, 0)) for view in obs.video)
        if self.multiview:
            from openwam.dataloader.piper_alpha import compose_alpha_frame
            frame = compose_alpha_frame(front, wrist)
        else:
            frame = Image.new("RGB", (512, 256))
            frame.paste(front, (0, 0))
            frame.paste(wrist, (256, 0))
        state = obs.proprio
        if self.alpha:
            from openwam.dataloader.piper_eef import joint_state_to_eef
            state = joint_state_to_eef(state)
        conditions = dict(prompt=obs.prompt, first_frame_image=[frame],
                          proprio=state, num_frames=self.descriptor["action_horizon"] + 1,
                          video_num_frames=self.video_frames, height=frame.height, width=frame.width,
                          seed=obs.seed, denoise_steps=obs.sampling_steps, tiled=False)
        recording = request.get("record_prediction") is not None
        if recording:
            conditions["return_video_latents"] = True
        if self.compile_core:
            calls_before = getattr(self.model, "compiled_mot_calls", 0)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            result = self.engine.generate(conditions)
        if self.compile_core and (getattr(self.model, "_compiled_mot_run_joint_loop", None) is None
                                  or self.model.compiled_mot_calls <= calls_before):
            raise RuntimeError("Requested native MoT compile did not execute; refusing eager results")
        if recording:
            latents = result["video_latents"]
            self.archive.record({**request, "step": self.descriptor["checkpoint_step"], "seed": obs.seed,
                                 "sampling_steps": obs.sampling_steps, "timing": obs.timing},
                                {"observed_latent": latents[:, :, :1], "future_latent": latents[:, :, 1:]})
        # The native architecture already unnormalizes actions. Only apply its
        # documented final binary command projection, as WAMPolicy does.
        actions = np.asarray(result["actions"], dtype=np.float32).copy()
        if self.alpha:
            from openwam.dataloader.piper_eef import eef_to_command
            actions = eef_to_command(actions)
        for dim in getattr(self.model, "binary_command_dims", ()):
            actions[..., dim] = np.where(actions[..., dim] > .5, 1., -1.)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return action_reply(actions, obs, self.descriptor, time.perf_counter() - started, prediction_recorded=recording)
