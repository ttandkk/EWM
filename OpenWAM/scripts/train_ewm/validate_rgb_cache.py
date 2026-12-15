"""Verify full training samples and time paired reads through both RGB backends."""
import os
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from scripts.train_ewm.sp4_config import preset
from openwam.dataloader.ewm_piper_rgb_multitask import PiperMultiTaskRGBActionDataset


def main():
    data = preset('rgb_action_small').dataloader
    cache = os.environ['EWM_RGB_FRAME_CACHE_ROOT']
    os.environ.pop('EWM_RGB_FRAME_CACHE_ROOT', None)
    reference = PiperMultiTaskRGBActionDataset(data)
    os.environ['EWM_RGB_FRAME_CACHE_ROOT'] = cache
    cached = PiperMultiTaskRGBActionDataset(data)
    assert reference.lengths == cached.lengths
    rng = np.random.default_rng(42)
    windows = []
    for task, size in enumerate(reference.lengths):
        child = reference.datasets[task]
        episodes = np.linspace(0, len(child.episodes) - 1, 4, dtype=int)
        boundaries = [int(child._cumulative[i]) for i in episodes]
        boundaries += [int(child._cumulative[i+1]) - 1 for i in episodes]
        choices = sorted(set(boundaries + rng.choice(size, size=8, replace=False).tolist()))
        for window in choices:
            index = (task, window)
            a, b = reference[index], cached[index]
            assert a.keys() == b.keys()
            for key in a:
                if isinstance(a[key], torch.Tensor):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0, msg=f'{index}: {key}')
                else:
                    assert a[key] == b[key], (index, key)
            windows.append(index)
        print(f'{reference.tasks[task]}: {len(choices)} pixel-exact samples', flush=True)
    print(f'{len(windows)} samples identical across all fields', flush=True)

    rng.shuffle(windows)
    for name, dataset in [('pyav', reference), ('mmap', cached)]:
        times = []
        for index in windows:
            started = perf_counter()
            dataset[index]
            times.append((perf_counter() - started) * 1000)
        print(f'{name}: n={len(times)} mean={mean(times):.2f} ms '
              f'median={median(times):.2f} ms p90={np.percentile(times, 90):.2f} ms', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
