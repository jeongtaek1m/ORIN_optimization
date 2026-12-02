"""Attach cached UniDepth cell depth to every bevunify CARLA sample as ``depth_mu``.

The lookup uses the same image the sample actually loads, so the VP (ER/VR/CR)
and CTS (EXT/IMG/CAL) image swaps pick up the matching depth automatically.
"""
import os
import pathlib
import threading

import numpy as np
import torch

from bevunify.carla_data import LoadDataTransform

CACHE_DIR = pathlib.Path(os.environ.get('UD_CACHE_DIR', '/home/user/robogeo_unidepth/depth_cache'))
_index = {}
_lock = threading.Lock()


def _load_dir(dirname):
    with _lock:
        if dirname not in _index:
            entries = {}
            for npy in sorted(CACHE_DIR.glob(f'{dirname}__*.npy')):
                if npy.name.endswith('.tmp.npy'):
                    continue
                arr = np.load(npy, mmap_mode='r')
                for row, name in enumerate(npy.with_suffix('.txt').read_text().split()):
                    entries[name] = (arr, row)
            _index[dirname] = entries
    return _index[dirname]


def lookup(path):
    arr, row = _load_dir(path.parent.name)[path.name]
    return torch.from_numpy(np.array(arr[row], dtype=np.float32))


def resolved_path(t, image_path, cam):
    """Mirror of the image selection in carla_data.LoadDataTransform.get_cameras."""
    is_target = t.eval_target_cameras is None or cam in t.eval_target_cameras
    if t.eval_viewpoint_variant and t.viewpoint_metadata and t.eval_image_swap and is_target:
        return t._swap_image_path(image_path, cam)
    if t.cts_img_to_sedan:
        return t.dataset_dir / t._cts_path_to_sedan(image_path, cam)
    return t.dataset_dir / image_path


def install():
    original = LoadDataTransform.get_cameras

    def get_cameras(self, sample, h, w, top_crop):
        result = original(self, sample, h, w, top_crop)
        result['depth_mu'] = torch.stack([
            lookup(pathlib.Path(resolved_path(self, p, cam)))
            for p, cam in zip(sample.images, sample.cam_channels)])
        return result

    LoadDataTransform.get_cameras = get_cameras

    # nuScenes (bevunify nuscenes_toggle -> GaussianLSS LoadDataTransform, no image augmentation)
    from GaussianLSS.data.transforms import LoadDataTransform as NuscLoadDataTransform
    nusc_original = NuscLoadDataTransform.get_cameras

    def nusc_get_cameras(self, sample, h, w, top_crop):
        result = nusc_original(self, sample, h, w, top_crop)
        result['depth_mu'] = torch.stack([lookup(pathlib.Path(self.dataset_dir) / p) for p in sample.images])
        return result

    NuscLoadDataTransform.get_cameras = nusc_get_cameras
