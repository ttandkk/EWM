"""Eight-task Piper data for fine-tuning the official OpenWAM-α checkpoint."""
from pathlib import Path
import os
import tempfile

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from openwam.dataloader.piper_eef import command_to_eef, eef_to_command, joint_state_to_eef
from openwam.dataloader.piper_rgb import PiperRGBDataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from openwam.dataloader.utils.video_io import decode_video_frames
from openwam.dataloader.utils.normalization import apply_normalization, pin_rot6d_identity
from openwam.dataloader.utils.unify_action import map_to_unify, parse_unify_spec


STATS = "openwam_alpha_normalization_stats.npy"
SLOTS = np.arange(10)
PIPER_CAMERA_LAYOUT = ("observation.images.cam0", "observation.images.cam_wrist", None)


def validate_alpha_canvas(config):
    multiview = bool(config.get("multiview", False))
    size = (int(config["height"]), int(config["width"]))
    if multiview:
        if size != (384, 320) or tuple(config.get("camera_layout") or ()) != PIPER_CAMERA_LAYOUT:
            raise ValueError("Expected the 384x320 Piper front/wrist/empty alpha layout")
    elif size != (256, 512) or config.get("camera_layout"):
        raise ValueError("Legacy Piper alpha checkpoints use a 256x512 horizontal canvas")
    return multiview


def compose_alpha_frame(front, wrist):
    # Match LeRobotV3Reader._decode_one_camera's slot-sized PyAV outputs.
    frames = {PIPER_CAMERA_LAYOUT[0]: front.resize((320, 256), Image.Resampling.LANCZOS),
              PIPER_CAMERA_LAYOUT[1]: wrist.resize((160, 128), Image.Resampling.LANCZOS)}
    return assemble_multiview_layout(frames, PIPER_CAMERA_LAYOUT, 384, 320)


class PiperAlphaDataset(PiperRGBDataset):
    action_dim = state_dim = 80
    multiview = False
    encoding_cache = None

    @classmethod
    def from_config(cls, config, split="train"):
        if (not config.get("unify_action") or config.get("normalize_mode") != "min-max"
                or config.get("action_mode") != "eef"):
            raise ValueError("Piper alpha requires unified min-max EEF coordinates")
        for key in ("unify_action_map", "unify_state_map"):
            if not np.array_equal(parse_unify_spec(config.get(key, config["unify_action_map"]), 80), SLOTS):
                raise ValueError("Piper alpha uses single-arm slots 0 through 9")
        multiview = validate_alpha_canvas(config)
        reader = super().from_config(config, split=split)
        reader.multiview = multiview
        if config.get("encoding_cache_dir"):
            from openwam.dataloader.piper_alpha_cache import PiperAlphaCache
            reader.encoding_cache = PiperAlphaCache(config["encoding_cache_dir"], reader)
        return reader

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.num_frames, self.video_stride) != (33, 4):
            raise ValueError("OpenWAM-α requires 32 actions and 9 RGB frames")
        self.normalization_stats_path = str(self.root / STATS)
        self.eef_stats = np.load(self.normalization_stats_path, allow_pickle=True).item()

    def visual_fields(self, directory, info, fields, offsets, length, prompt):
        if self.encoding_cache is None:
            return super().visual_fields(directory, info, fields, offsets, length, prompt)
        encodings = self.encoding_cache.sample(directory, info, fields, int(offsets[0]), length, prompt)
        return {"piper_alpha_encodings": encodings}

    def read_video(self, directory, info, fields, offsets, length):
        if not self.multiview:
            return super().read_video(directory, info, fields, offsets, length)
        indices = offsets[offsets < length].tolist()
        views = []
        for camera in PIPER_CAMERA_LAYOUT[:2]:
            height, width, _ = info["features"][camera]["shape"]
            path = directory / info["video_path"].format(**fields, video_key=camera)
            views.append(decode_video_frames(str(path), indices, height, width))
        video = [compose_alpha_frame(front, wrist) for front, wrist in zip(*views)]
        return video + [video[-1]] * (len(offsets) - len(video))

    @property
    def normalization_stats(self):
        return self.eef_stats["eef"]

    def denormalize_action(self, values):
        stats = self.normalization_stats
        eef = (np.asarray(values)[..., SLOTS] + 1) * .5 * (stats["max"] - stats["min"]) + stats["min"]
        return eef_to_command(eef)

    def encode_controls(self, raw_action, state, valid):
        def encode(values, key):
            return map_to_unify(apply_normalization(values, self.eef_stats[key], "min-max"), SLOTS)

        action, action_mask = encode(command_to_eef(raw_action), "eef")
        proprio, proprio_mask = encode(joint_state_to_eef(state), "eef_state")
        action_mask = (np.arange(self.horizon) < valid)[:, None] & action_mask
        if self.multiview:
            # Official readers zero-fill padded targets in normalized coordinates.
            action[valid:] = 0
        return dict(action=torch.from_numpy(action), action_mask=torch.from_numpy(action_mask),
                    proprio=torch.from_numpy(proprio), proprio_mask=torch.from_numpy(proprio_mask[None, :]))


def prepare_stats(root):
    """Fit on the same training episodes used by the RGB reader, once before DDP."""
    import json
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    blocks = {"eef": [], "eef_state": []}
    for task in manifest["tasks"]:
        paths = sorted((root / task["task"] / "data").glob("*/*.parquet"))
        if len(paths) != task["episodes"]:
            raise ValueError(f"Incomplete training export for {task['task']}")
        for path in paths:
            t = pq.read_table(path, columns=["action", "observation.state"])
            blocks["eef"].append(command_to_eef(t[0].to_pylist()))
            blocks["eef_state"].append(joint_state_to_eef(t[1].to_pylist()))
    stats = {}
    for key, parts in blocks.items():
        x = np.concatenate(parts)
        if len(x) != manifest["frames"] or not np.isfinite(x).all():
            raise ValueError(f"Invalid training population for {key}")
        block = dict(min=x.min(0), max=x.max(0), mean=x.mean(0), std=x.std(0),
                     q01=np.quantile(x, .01, axis=0), q99=np.quantile(x, .99, axis=0))
        pin_rot6d_identity(block, range(3, 9))
        block["min"][9], block["max"][9] = -1, 1
        stats[key] = block
    with tempfile.NamedTemporaryFile(dir=root, suffix=".npy", delete=False) as f:
        try:
            np.save(f, stats)
            f.flush()
            os.replace(f.name, root / STATS)
        finally:
            Path(f.name).unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("rgb_export")
    prepare_stats(parser.parse_args().rgb_export)
