"""Decode each camera for a task into an atomically published uint8 array."""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image
from openwam.dataloader.utils.rgb_frame_cache import CACHE_FORMAT, file_signature

CAMERAS = ('observation.images.cam0', 'observation.images.cam_wrist')
VIDEO_FILE = re.compile(r'chunk-\d+/file-\d+\.mp4')


def decode_video(source, destination, height, width):
    with av.open(str(source), options={'hwaccel': 'none'}) as container:
        stream = container.streams.video[0]
        pts_per_frame = stream.duration / stream.frames
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            # Match the index conversion used by the online seek path.
            if index >= len(destination) or frame.pts is None or round(frame.pts / pts_per_frame) != index:
                raise ValueError(f'Unexpected frame index or PTS in {source} at {index}')
            image = frame.to_image().resize((width, height), resample=Image.LANCZOS)
            destination[index] = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)
            count += 1
        if count != len(destination):
            raise ValueError(f'Expected {len(destination)} frames in {source}, decoded {count}')


def build_camera(source, target, camera, height, width):
    video_dir = source / 'videos' / camera
    videos = sorted(p for p in video_dir.glob('chunk-*/*.mp4')
                    if VIDEO_FILE.fullmatch(p.relative_to(video_dir).as_posix()))
    if not videos:
        raise FileNotFoundError(f'No packed RGB videos in {video_dir}')
    array = f'{camera}.npy'
    path = target / array
    metadata = path.with_suffix('.json')
    signatures = {p.relative_to(source).as_posix(): file_signature(p) for p in videos}
    if metadata.is_file() and path.is_file():
        existing = json.loads(metadata.read_text())
        if (existing['format'] == CACHE_FORMAT and existing['shape'] == [3, height, width]
                and existing['array']['cache_bytes'] == path.stat().st_size
                and signatures == {relative: entry['source'] for relative, entry in existing['files'].items()}):
            return array, existing
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    count = 0
    for video in videos:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            if not stream.frames or not stream.duration:
                raise ValueError(f'Missing RGB frame count or duration in {video}')
            length = stream.frames
        relative = video.relative_to(source).as_posix()
        files[relative] = {'source': signatures[relative], 'array': array, 'offset': count, 'frames': length}
        count += length
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        frames = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=(count, 3, height, width))
        for relative, entry in files.items():
            start = entry['offset']
            decode_video(source / relative, frames[start:start + entry['frames']], height, width)
            if file_signature(source / relative) != entry['source']:
                raise ValueError(f'Source changed during decode: {source / relative}')
        frames.flush()
        del frames
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {'format': CACHE_FORMAT, 'shape': [3, height, width], 'files': files,
                'array': {'frames': count, 'cache_bytes': path.stat().st_size}}
    publish_json(metadata, manifest)
    print(f'{source.name}/{camera}: {len(files)} videos, {count} frames', flush=True)
    return array, manifest


def publish_json(path, payload):
    pending = path.with_suffix(f'.{os.getpid()}.tmp')
    pending.write_text(json.dumps(payload, indent=2) + '\n')
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('tasks', nargs='+')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        height = width = 256
        by_task = {}
        for task in args.tasks:
            source = args.datasets / f'piper_{task}'
            target = args.output / source.name
            by_task[task] = (target, [pool.submit(build_camera, source, target, camera, height, width)
                                      for camera in CAMERAS])
        for task, (target, futures) in by_task.items():
            slots = [future.result() for future in futures]
            manifest = {'format': CACHE_FORMAT, 'shape': [3, height, width],
                        'files': {video: entry for _, camera in slots for video, entry in camera['files'].items()},
                        'arrays': {array: camera['array'] for array, camera in slots}}
            publish_json(target / 'manifest.json', manifest)
            print(f'{task}: published {len(slots)} RGB frame arrays', flush=True)


if __name__ == '__main__':
    main()
