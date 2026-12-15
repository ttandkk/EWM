"""Create and verify frozen OpenWAM-alpha encodings for Piper training windows."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from hydra import compose, initialize_config_dir
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from openwam.dataloader.piper_alpha import PIPER_CAMERA_LAYOUT, PiperAlphaDataset, compose_alpha_frame
from openwam.dataloader.piper_alpha_cache import file_sha256 as sha
from openwam.dataloader.utils.video_io import decode_video_frames
from openwam.model.video_backbone.wan import encode
from openwam.model.video_backbone.wan.models.text_encoder import HuggingfaceTokenizer, WanTextEncoder
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE38


def put_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def put_tensors(path, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    save_file(tensors, str(temp))
    os.replace(temp, path)


def component(cls, prefix, weights):
    with init_empty_weights(include_buffers=False):
        module = cls()
    with safe_open(weights, framework="pt", device="cpu") as handle:
        state = {k[len(prefix) :]: handle.get_tensor(k) for k in handle.keys() if k.startswith(prefix)}
        module.load_state_dict(state, strict=True, assign=True)
    return module.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)


def episode_inputs(ep):
    directory, info, _, number, n = ep
    fields = dict(episode_chunk=number // info["chunks_size"], episode_index=number)
    return [directory / info["video_path"].format(**fields, video_key=cam) for cam in PIPER_CAMERA_LAYOUT[:2]]


def frames_for_episode(ep):
    n = ep[-1]
    views = [decode_video_frames(str(path), list(range(n)), 256, 256) for path in episode_inputs(ep)]
    frames = np.stack([np.asarray(compose_alpha_frame(a, b)) for a, b in zip(*views)])
    return torch.from_numpy(frames).to("cuda")


def pixels_for_windows(frames, starts):
    starts = torch.as_tensor(starts, device=frames.device)[:, None]
    last = (len(frames) - 1 - starts) // 4
    indices = starts + 4 * torch.minimum(torch.arange(9, device=frames.device), last)
    return frames[indices].permute(0, 4, 1, 2, 3).contiguous().bfloat16().mul_(2 / 255).add_(-1)


def metrics(actual, reference):
    a, b = actual.float(), reference.float()
    diff = a - b
    rel = float(diff.norm() / b.norm().clamp_min(1e-10))
    maximum = float(diff.abs().max())
    if not torch.isfinite(diff).all() or rel > 0.01:
        raise ValueError(f"Frozen outputs differ: relative L2={rel}, maximum={maximum}")
    return dict(relative_l2=rel, max_abs=maximum, exact=torch.equal(actual, reference))


def shard_name(ep):
    return f"{ep[0].name}/episode_{ep[3]:06d}.safetensors"


def validate_shard(path, n, digest):
    with safe_open(path, framework="pt") as handle:
        s = handle.get_slice("input_latents")
        if s.get_shape() != [n - 1, 48, 3, 24, 20] or s.get_dtype() != "BF16":
            raise ValueError(f"Invalid latent shard {path}")
    if sha(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def prepare(ds, weights, out):
    signature = dict(
        format="openwam_alpha_piper_frozen_v1",
        checkpoint_sha256=sha(weights),
        dataset_sha256=sha(ds.root / "manifest.json"),
        canvas=[384, 320],
        video_stride=4,
        source_frames=33,
        latent_shape=[48, 3, 24, 20],
    )
    prompts = sorted({prompt for ep in ds.episodes for prompt in ep[2].values()})
    token_dir = weights.parent / "tokenizer/google/umt5-xxl"
    signature["tokenizer"] = {f.name: sha(f) for f in sorted(token_dir.iterdir()) if f.is_file()}
    signature["prompts"] = prompts
    signature["inputs"] = {shard_name(ep): [sha(p) for p in episode_inputs(ep)] for ep in ds.episodes}
    # Refuse to reuse any existing shards with a different source identity.
    signature_path = out / "source.json"
    if signature_path.exists() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Cache source differs; choose a new output directory")
    put_json(signature_path, signature)
    tokenizer = HuggingfaceTokenizer(str(token_dir), seq_len=512, clean="whitespace", local_files_only=True)
    text_encoder = component(WanTextEncoder, "video_backbone.text_encoder.", weights)

    def embed(text, encoder):
        return encode.encode_text(text, tokenizer=tokenizer, text_encoder=encoder, device="cuda")

    ctx, lens = embed(prompts, text_encoder)
    put_tensors(out / "text.safetensors", dict(context=ctx.cpu(), seq_lens=lens.cpu()))
    saved = load_file(out / "text.safetensors")
    fresh, lengths = embed(prompts * 2, text_encoder)
    assert torch.equal(saved["seq_lens"].repeat(2), lengths.cpu())
    text_check = metrics(saved["context"].repeat(2, 1, 1), fresh.cpu())
    del text_encoder, ctx, fresh
    torch.cuda.empty_cache()
    vae = component(WanVideoVAE38, "video_backbone.vae.", weights)
    selected = {}
    for index, ep in enumerate(ds.episodes):
        selected.setdefault(ep[0].name, index)
    reference, candidates, labels = [], [], []
    for task, index in selected.items():
        ep = ds.episodes[index]
        n = ep[-1]
        frames = frames_for_episode(ep)
        for start in (n // 2, n - 2):
            sample = ds[(ds.ends[index - 1] if index else 0) + start]
            raw = encode.preprocess_video(sample["video"], device="cuda", dtype=torch.bfloat16)
            pixels = pixels_for_windows(frames, [start])
            if not torch.equal(pixels, raw):
                raise ValueError(f"Pixel mismatch: {task}/{start}")
            candidates.append(pixels)
            reference.append(raw)
            labels.append(f"{task}/{start}")
    ref = encode.encode_video(torch.cat(reference), vae=vae).bfloat16().cpu()
    actual = encode.encode_video(torch.cat(candidates), vae=vae).bfloat16().cpu()
    assert actual.shape == (16, 48, 3, 24, 20)
    checks = {label: metrics(a, b) for label, a, b in zip(labels, actual, ref)}
    put_json(out / "validation.json", dict(text=text_check, windows=checks, text_sha256=sha(out / "text.safetensors")))
    print("Validated text and 16 ordinary/tail windows", flush=True)


def cache_text_batches(ds, weights, out, max_batch):
    """Add a text table for each local batch shape, keeping the verified trajectory files."""
    if max_batch < 1:
        raise ValueError("max_batch must be positive")
    manifest = json.loads((out / "manifest.json").read_text())
    source_path = out / "source.json"
    source = json.loads(source_path.read_text())
    token_dir = weights.parent / "tokenizer/google/umt5-xxl"
    prompts = sorted({prompt for ep in ds.episodes for prompt in ep[2].values()})
    if (
        sha(source_path) != manifest["source_sha256"]
        or sha(weights) != source["checkpoint_sha256"]
        or sha(ds.root / "manifest.json") != source["dataset_sha256"]
        or prompts != manifest["prompts"]
        or {f.name: sha(f) for f in token_dir.iterdir() if f.is_file()} != source["tokenizer"]
    ):
        raise ValueError("Text cache sources no longer match the video cache")
    tokenizer = HuggingfaceTokenizer(str(token_dir), seq_len=512, clean="whitespace", local_files_only=True)
    encoder = component(WanTextEncoder, "video_backbone.text_encoder.", weights)
    lens = load_file(out / "text.safetensors")["seq_lens"]
    width = int(lens.max())

    def collect(order, size):
        table = torch.empty(len(prompts), width, 4096, dtype=torch.bfloat16)
        for offset in range(0, len(order), size):
            ids = [order[(offset + j) % len(order)] for j in range(size)]
            context, actual_lens = encode.encode_text(
                [prompts[i] for i in ids], tokenizer=tokenizer, text_encoder=encoder, device="cuda"
            )
            if not torch.equal(actual_lens.cpu(), lens[ids]) or context[:, width:].count_nonzero().item():
                raise ValueError("Unexpected UMT5 lengths or padding")
            n = min(size, len(order) - offset)
            table[ids[:n]] = context[:n, :width].cpu()
        return table

    tables, lookup = [], []
    order = list(range(len(prompts)))
    for size in range(1, max_batch + 1):
        table = collect(order, size)
        if not table.isfinite().all() or not torch.equal(table, collect(order[::-1], size)):
            raise ValueError(f"UMT5 differs between prompt orders at local batch {size}")
        slot = next((i for i, old in enumerate(tables) if torch.equal(old, table)), len(tables))
        if slot == len(tables):
            tables.append(table)
        lookup.append(slot)
    name = f"text_batches_sm{''.join(map(str, torch.cuda.get_device_capability()))}_b{max_batch}.safetensors"
    put_tensors(out / name, dict(contexts=torch.stack(tables), batch_to_table=torch.tensor(lookup), seq_lens=lens))
    manifest["text_by_batch"] = dict(
        file=name,
        sha256=sha(out / name),
        max_batch=max_batch,
        unique_tables=len(tables),
        device=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
    )
    put_json(out / "manifest.json", manifest)
    print(
        f"Validated {len(prompts)} prompts at local batches 1..{max_batch}; {len(tables)} distinct tables", flush=True
    )


def build(ds, weights, out, rank, world, batch):
    if not (out / "validation.json").is_file():
        raise RuntimeError("Preflight has not passed")
    vae = component(WanVideoVAE38, "video_backbone.vae.", weights)
    # Greedy partition by episode length balances the workers.
    bins = [0] * world
    for ep in sorted(ds.episodes, key=lambda e: -e[-1]):
        worker = bins.index(min(bins))
        bins[worker] += ep[-1] - 1
        if worker != rank:
            continue
        name = shard_name(ep)
        path = out / name
        receipt = path.with_suffix(".json")
        if receipt.exists():
            validate_shard(path, ep[-1], json.loads(receipt.read_text())["sha256"])
            continue
        start_time = time.monotonic()
        frames = frames_for_episode(ep)
        n = len(frames) - 1
        latent = torch.empty((n, 48, 3, 24, 20), dtype=torch.bfloat16)
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            pixels = pixels_for_windows(frames, range(start, stop))
            block = encode.encode_video(pixels, vae=vae).bfloat16()
            latent[start:stop].copy_(block)
        if not latent.isfinite().all():
            raise ValueError(f"Nonfinite latent in {name}")
        put_tensors(path, dict(input_latents=latent))
        put_json(receipt, dict(sha256=sha(path), windows=n))
        print(f"{name} {n} windows {time.monotonic() - start_time:.1f}s", flush=True)


def finalize(ds, out):
    source = json.loads((out / "source.json").read_text())
    checks = json.loads((out / "validation.json").read_text())
    if sha(out / "text.safetensors") != checks["text_sha256"]:
        raise ValueError("Text checksum")
    shards = {}
    for ep in ds.episodes:
        name = shard_name(ep)
        path = out / name
        receipt = json.loads(path.with_suffix(".json").read_text())
        validate_shard(path, ep[-1], receipt["sha256"])
        assert receipt["windows"] == ep[-1] - 1
        shards[name] = receipt
    assert sum(r["windows"] for r in shards.values()) == len(ds)
    put_json(
        out / "manifest.json",
        dict(
            format=source["format"],
            source_sha256=sha(out / "source.json"),
            checkpoint_sha256=source["checkpoint_sha256"],
            dataset_sha256=source["dataset_sha256"],
            prompts=source["prompts"],
            text_sha256=checks["text_sha256"],
            shards=shards,
            windows=len(ds),
        ),
    )
    print(f"Complete: {len(shards)} episodes / {len(ds)} windows", flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prepare", "build", "finalize", "text"])
    p.add_argument("output", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
        cfg = compose(config_name="train_openwam_alpha_piper", overrides=["dataloader.encoding_cache_dir=null"])
    ds = PiperAlphaDataset.from_config(cfg.dataloader)
    weights = Path(os.environ["OPENWAM_ALPHA_CKPT"]) / "checkpoint_step_154000.safetensors"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        prepare(ds, weights, out)
    elif args.phase == "build":
        build(ds, weights, out, args.rank, args.world, args.batch)
    elif args.phase == "text":
        cache_text_batches(ds, weights, out, args.batch)
    else:
        finalize(ds, out)
        cache_text_batches(ds, weights, out, args.batch)


if __name__ == "__main__":
    main()
