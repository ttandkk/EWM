"""Read lossless, frame-indexed PyAV RGB exports for the SP4 training run."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

CACHE_FORMAT = 'piper_pyav_rgb_uint8_chw_v2'


def file_signature(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


@lru_cache(maxsize=32)
def _mmap(path, shape):
    frames = np.load(path, mmap_mode='r', allow_pickle=False)
    if frames.shape != shape or frames.dtype != np.uint8:
        raise ValueError(f'Unexpected RGB cache shape or dtype in {path}')
    return frames


class RGBFrameCache:
    def __init__(self, dataset_dir, cache_dir, height, width):
        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)
        manifest = json.loads((self.cache_dir / 'manifest.json').read_text())
        if manifest['format'] != CACHE_FORMAT or manifest['shape'] != [3, height, width]:
            raise ValueError(f'Incompatible RGB frame cache: {self.cache_dir}')
        self.files = manifest['files']
        self.arrays = manifest['arrays']
        for array, entry in self.arrays.items():
            if (self.cache_dir / array).stat().st_size != entry['cache_bytes']:
                raise ValueError(f'RGB cache missing or truncated: {self.cache_dir / array}')
        for relative, entry in self.files.items():
            if file_signature(self.dataset_dir / relative) != entry['source']:
                raise ValueError(f'RGB source changed after caching: {self.dataset_dir / relative}')
        self.frame_shape = (3, height, width)

    def read(self, source, indices):
        relative = source.relative_to(self.dataset_dir)
        entry = self.files[relative.as_posix()]
        if len(indices) and (indices.min() < 0 or indices.max() >= entry['frames']):
            raise IndexError(f'RGB frame outside cached video: {source}')
        array = entry['array']
        frames = _mmap(self.cache_dir / array, (self.arrays[array]['frames'], *self.frame_shape))
        offset = entry['offset']
        if len(indices) and np.all(np.diff(indices) == 1):
            first = offset + int(indices[0])
            return frames[first:first + len(indices)]
        return frames[offset + indices]
