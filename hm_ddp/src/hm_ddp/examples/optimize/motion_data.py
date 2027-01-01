"""Locate optional motion recordings outside the source tree."""

import os
from pathlib import Path


CMU_DIR = Path(os.environ.get(
    "HM_DDP_CMU_DIR", Path.home()/".local/share/hm-ddp/motion_data/cmu_mocap")).expanduser()


def cmu_file(recording, folder=None):
    """Find an external CMU BVH file or explain how to configure its location."""
    path = Path(folder if folder is not None else CMU_DIR)/f"{recording}.bvh"
    if not path.is_file():
        raise FileNotFoundError(
            f"CMU recording {path.name} is not bundled. Obtain the BVH conversion "
            "from https://github.com/una-dinosauria/cmu-mocap and set "
            "HM_DDP_CMU_DIR to the directory containing the BVH files.")
    return path
