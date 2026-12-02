"""Official BEVDepth nuScenes 2key exp (released ckpt) with UniDepth cell depth injected at inference."""
import sys

sys.path.insert(0, '/home/user/robogeo_unidepth/det')
from bevdepth.exps.base_cli import run_cli  # noqa: E402
from bevdepth.exps.nuscenes.mv.bev_depth_lss_r50_256x704_128x128_24e_2key import \
    BEVDepthLightningModel as Base  # noqa: E402
from ud_bevdepth import patch_exp  # noqa: E402

NUSC = '/data1/nuscenes'


@patch_exp
class BEVDepthLightningModel(Base):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_root = NUSC
        self.val_info_paths = '/home/user/robogeo_unidepth/det/nusc/nuscenes_infos_val.pkl'
        self.evaluator.data_root = NUSC


if __name__ == '__main__':
    run_cli(BEVDepthLightningModel, 'nusc_2key_ud')
