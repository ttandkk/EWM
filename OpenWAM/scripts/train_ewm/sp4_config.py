"""Resolve the same SP4 Hydra defaults used by scripts/train.py."""
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def preset(name):
    directory = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name="train_ewm_sp4_" + name)
        OmegaConf.resolve(cfg)
        return cfg
