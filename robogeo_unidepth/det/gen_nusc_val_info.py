"""BEVDepth-format nuScenes val infos (scripts/gen_info.py, val split only) -> det/nusc/nuscenes_infos_val.pkl."""
import sys

import mmcv
from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits

sys.path.insert(0, '/data1/BEVFormer/BEVFormer/BEVDepth/scripts')
from gen_info import generate_info  # noqa: E402

nusc = NuScenes(version='v1.0-trainval', dataroot='/data1/nuscenes', verbose=True)
infos = generate_info(nusc, splits.val)
mmcv.dump(infos, '/home/user/robogeo_unidepth/det/nusc/nuscenes_infos_val.pkl')
print('val infos', len(infos))
