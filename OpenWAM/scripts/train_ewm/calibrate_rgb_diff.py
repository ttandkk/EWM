"""Fit one fixed luma clip on balanced training windows, before mapping to LeanVAE."""
import json
import argparse

import numpy as np
import torch
from scripts.train_ewm.sp4_config import preset
from openwam.dataloader.registry import build_dataset
from openwam.model.architectures.rgb_difference import adjacent_delta

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=argparse.FileType('x'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rgb = build_dataset(preset("rgb_action_event_medium").dataloader)
    event = build_dataset(preset("event_action_large").dataloader)
    assert rgb.lengths == event.lengths
    rng = np.random.default_rng(42)
    hist = np.zeros(255001, dtype=np.int64)
    event_energy = 0.0
    windows = {}
    for task, child in enumerate(rgb.datasets):
        starts = child._cumulative[:-1]
        valid_counts = np.maximum(np.diff(child._cumulative) - 24, 0)
        choices = np.concatenate([np.arange(start, start + n) for start, n in zip(starts, valid_counts)])
        indices = rng.choice(choices, size=16, replace=False).tolist()
        windows[rgb.tasks[task]] = indices
        for window in indices:
            a, b = rgb[task, window], event[task, window]
            assert a['future_valid_mask'].all() and torch.equal(a['obs_voxel'], b['obs_voxel'])
            delta = adjacent_delta(a['obs_rgb'][None], a['future_rgb'][None])[:, 1::2]
            hist += np.bincount(delta.abs().numpy().astype(np.int32).ravel(), minlength=len(hist))
            off, on = b['future_voxel'][1::2].float().clamp_(0, 15).div_(15).unbind(2)
            event_energy += (off.square() + on.square() + ((off + on) * .5).square()).sum(dtype=torch.float64).item()
        print(rgb.tasks[task], 'complete', flush=True)

    levels = np.arange(len(hist)) / 1000
    # One active polarity contributes d^2, and the middle channel contributes d^2/4.
    def energy(clip):
        return 1.25 * np.sum(hist * np.minimum(levels / clip, 1.0) ** 2)

    lo, hi = 0.001, 255.0
    assert energy(lo) >= event_energy > 0
    while energy(hi) > event_energy:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi) / 2
        if energy(mid) > event_energy:
            lo = mid
        else:
            hi = mid
    clip = round(hi, 6)
    count = int(hist.sum())
    report = dict(method='BT.601 adjacent luma, shared clip matching pre-VAE pseudo-RGB RMS',
                  seed=42, samples=sum(map(len, windows.values())), pixels=count, clip=clip,
                  event_rms=(event_energy / (3 * count)) ** .5,
                  diff_rms=float((energy(clip) / (3 * count)) ** .5),
                  clipped_fraction=float(hist[levels > clip].sum() / count))
    print(report, flush=True)
    args.output.write(json.dumps(dict(report, train_windows=windows), indent=2) + '\n')


if __name__ == '__main__':
    main()
