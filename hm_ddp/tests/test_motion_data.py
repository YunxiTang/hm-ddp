import os
from pathlib import Path
import subprocess
import sys

import pytest

from hm_ddp.examples.optimize.motion_data import cmu_file
from hm_ddp.examples.optimize.retarget import Bvh


def test_missing_recording_explains_external_setup(tmp_path):
    with pytest.raises(FileNotFoundError, match="HM_DDP_CMU_DIR"):
        cmu_file("13_29", tmp_path)


def test_external_recording_can_be_resolved_and_parsed(tmp_path):
    source = tmp_path/"13_29.bvh"
    source.write_text("""HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 End Site
 {
  OFFSET 0 1 0
 }
}
MOTION
Frames: 2
Frame Time: 0.033333
0 0 0 0 0 0
1 0 0 0 0 0
""")
    motion = Bvh(cmu_file("13_29", tmp_path))
    assert motion.names[0] == "Hips" and motion.pos.shape[0] == 2


def test_environment_selects_the_external_directory(tmp_path):
    env = dict(os.environ, HM_DDP_CMU_DIR=str(tmp_path))
    result = subprocess.check_output([
        sys.executable, "-c",
        "from hm_ddp.examples.optimize.motion_data import CMU_DIR; print(CMU_DIR)"], env=env, text=True)
    assert Path(result.strip()) == tmp_path
