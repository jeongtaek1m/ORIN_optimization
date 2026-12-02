"""bevunify train/eval entry with UniDepth cell depth in the batch.

  python run.py train +experiment=gaussianlss model._target_=udglss.model.GaussianLSSDepthPrior ...
  python run.py eval  +experiment=gaussianlss model._target_=udglss.model.GaussianLSSUniDepth ...

Training with +init_ckpt=<ckpt> starts from that checkpoint's weights (fine-tuning; the
optimizer and schedule start fresh).
"""
import os
import sys

import torch

from udglss.depth_cache import install

if __name__ == '__main__':
    mode = sys.argv.pop(1)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('UD_GPU_FRACTION', 0.55)))
    install()
    if mode == 'train':
        import bevunify.train as train
        from bevunify.common import load_backbone

        setup = train.setup_experiment

        def setup_from_init(cfg):
            model_module, data_module, viz = setup(cfg)
            if cfg.get('init_ckpt'):
                model_module.backbone = load_backbone(cfg.init_ckpt, backbone=model_module.backbone)
            return model_module, data_module, viz

        train.setup_experiment = setup_from_init
        main = train.main
    else:
        from bevunify.eval import main
    main()
