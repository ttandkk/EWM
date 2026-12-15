"""Read frozen Piper features and preserve the standard deploy checkpoint format."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class PiperAlphaCache:
    def __init__(self, directory, dataset):
        self.root = Path(directory)
        manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text())
        if (
            self.manifest["format"] != "openwam_alpha_piper_frozen_v1"
            or not dataset.multiview
            or dataset.window_stride != 1
            or self.manifest["dataset_sha256"] != file_sha256(dataset.root / "manifest.json")
        ):
            raise ValueError("Incompatible Piper dataset or frozen encoding cache")
        source_path = self.root / "source.json"
        if file_sha256(source_path) != self.manifest["source_sha256"]:
            raise ValueError("Encoding cache source checksum mismatch")
        self.source = json.loads(source_path.read_text())
        text_path = self.root / "text.safetensors"
        if file_sha256(text_path) != self.manifest["text_sha256"]:
            raise ValueError("Encoding cache text checksum mismatch")
        self.text_table = self.manifest.get("text_by_batch")
        if self.text_table:
            self.table_path = str((self.root / self.text_table["file"]).resolve())
            _text_tables(self.table_path, self.text_table["sha256"])
        else:
            self.text = load_file(text_path)
        self.prompt_ids = {p: i for i, p in enumerate(self.manifest["prompts"])}
        self.checked = set()
        self.weights_sha256 = self.manifest["checkpoint_sha256"]

    def sample(self, directory, info, fields, start, length, prompt):
        from openwam.dataloader.piper_alpha import PIPER_CAMERA_LAYOUT

        name = f"{directory.name}/episode_{fields['episode_index']:06d}.safetensors"
        path = self.root / name
        if name not in self.checked:
            entry = self.manifest["shards"][name]
            if entry["windows"] != length - 1 or file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Invalid cache shard: {path}")
            videos = [directory / info["video_path"].format(**fields, video_key=cam) for cam in PIPER_CAMERA_LAYOUT[:2]]
            if [file_sha256(v) for v in videos] != self.source["inputs"][name]:
                raise ValueError(f"Source RGB changed for {name}")
            self.checked.add(name)
        latent = self._latents(str(path))[start]
        i = self.prompt_ids[prompt]
        if self.text_table:
            return {
                "input_latents": latent,
                "prompt_id": i,
                "table_path": self.table_path,
                "table_sha256": self.text_table["sha256"],
            }
        return {"input_latents": latent, "context": self.text["context"][i], "seq_lens": self.text["seq_lens"][i]}

    @staticmethod
    @lru_cache(maxsize=16)
    def _latents(path):
        # safetensors maps the shard. Only the selected window is accessed.
        with safe_open(path, framework="pt") as f:
            return f.get_tensor("input_latents")

    def detach_frozen_encoders(self, architecture, checkpoint):
        if not checkpoint or file_sha256(checkpoint) != self.weights_sha256:
            raise ValueError("Cached features require the matching foundation checkpoint")
        backbone = architecture.video_backbone
        modules = {name: getattr(backbone, name) for name in ("vae", "text_encoder")}
        if (
            not backbone.needs_first_frame_skip
            or backbone.video_encoder is not None
            or any(m.training or any(p.requires_grad for p in m.parameters()) for m in modules.values())
        ):
            raise ValueError("Piper cached training requires frozen native TI2V VAE and text encoder")
        # The original verified file supplies the deploy-only tensors at export.
        architecture._piper_frozen_weights = str(checkpoint)
        for name in modules:
            setattr(backbone, name, None)


def restore_frozen_weights(state, checkpoint):
    state = dict(state)
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        for k in handle.keys():
            if k.startswith(("video_backbone.vae.", "video_backbone.text_encoder.")):
                if k in state:
                    raise ValueError(f"Unexpected duplicate frozen weight {k}")
                state[k] = handle.get_tensor(k)
    return state


def save_piper_weight_shards(step_path, trainable, foundation):
    """Publish a standard safetensors shard index; each step shares the frozen encoders."""
    step_path = Path(step_path)
    shared = step_path.parent / "piper_frozen_encoders.safetensors"
    shared_partial = shared.with_suffix(".partial")
    step_partial = step_path.with_suffix(".partial")
    index_path = Path(str(step_path) + ".index.json")
    index_partial = index_path.with_suffix(".partial")
    try:
        if not shared.exists():
            save_file(restore_frozen_weights({}, foundation), str(shared_partial))
            os.replace(shared_partial, shared)
        with safe_open(shared, framework="pt") as tensors:
            frozen_keys = tensors.keys()
        if set(trainable).intersection(frozen_keys):
            raise ValueError("Frozen tensors present in the trainable shard")
        save_file(trainable, str(step_partial))
        mapping = dict.fromkeys(frozen_keys, shared.name)
        mapping.update(dict.fromkeys(trainable, step_path.name))
        index_partial.write_text(json.dumps({"weight_map": mapping}, sort_keys=True))
        os.replace(index_partial, index_path)
        os.replace(step_partial, step_path)
    finally:
        for partial in (step_partial, shared_partial, index_partial):
            partial.unlink(missing_ok=True)


@lru_cache(maxsize=2)
def _text_tables(path, checksum):
    if file_sha256(path) != checksum:
        raise ValueError("Text batch table checksum mismatch")
    return load_file(path)


def cached_inputs(samples, *, dtype, device):
    def stack(key):
        return torch.stack([s["piper_alpha_encodings"][key] for s in samples]).to(device)

    latents = stack("input_latents").to(dtype)
    entries = [s["piper_alpha_encodings"] for s in samples]
    if "table_path" in entries[0]:
        first = entries[0]
        if any(e["table_path"] != first["table_path"] or e["table_sha256"] != first["table_sha256"] for e in entries):
            raise ValueError("Mixed Piper text caches in a batch")
        tables = _text_tables(first["table_path"], first["table_sha256"])
        if len(entries) > len(tables["batch_to_table"]):
            raise ValueError(f"No UMT5 encodings for local batch {len(entries)}; extend the text cache")
        ids = [e["prompt_id"] for e in entries]
        compact = tables["contexts"][int(tables["batch_to_table"][len(entries) - 1]), ids].to(
            device=device, dtype=dtype
        )
        context = torch.nn.functional.pad(compact, (0, 0, 0, 512 - compact.shape[1]))
        seq_lens = tables["seq_lens"][ids].to(device)
    else:
        context, seq_lens = stack("context").to(dtype), stack("seq_lens")
    return dict(
        input_latents=latents,
        context=context,
        seq_lens=seq_lens,
        height=384,
        width=320,
        num_frames=9,
        first_frame_latents=latents[:, :, :1].clone(),
        fuse_vae_embedding_in_latents=True,
        num_clean_prefix_frames=0,
        clip_feature=None,
        y=None,
        vace_context=None,
    )
