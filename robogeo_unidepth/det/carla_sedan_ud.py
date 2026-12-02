"""BEVDepth CARLA sedan exp with UniDepth cell depth injected at inference (see ud_bevdepth.py)."""
import os
import sys

sys.path.insert(0, '/home/user/robogeo_unidepth/det')
from bevdepth.exps.base_cli import run_cli  # noqa: E402
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase  # noqa: E402
from ud_bevdepth import patch_exp  # noqa: E402


@patch_exp
class BEVDepthLightningModel(CarlaBEVDepthBase):
    VEHICLE = 'sedan'


if __name__ == '__main__':
    # UD_RUN keeps each run's evaluator output (results json) in its own directory: concurrent runs on the
    # same vehicle otherwise overwrite each other's predictions before they are scored.
    run_cli(BEVDepthLightningModel, 'carla_sedan_ud' + os.environ.get('UD_RUN', ''), use_ema=False,
            extra_trainer_config_args={'precision': 32})
