"""Skip optional recording-based tests when external CMU data is unavailable."""

import pytest

from hm_ddp.examples.optimize.motion_data import CMU_DIR
from hm_ddp.examples.optimize.retarget import CLIPS


def pytest_collection_modifyitems(items):
    for item in items:
        marker = item.get_closest_marker("cmu_data")
        if marker is None:
            continue
        names = marker.args or sorted({clip[0] for clip in CLIPS.values()})
        missing = [name for name in names if not (CMU_DIR/f"{name}.bvh").is_file()]
        if missing:
            item.add_marker(pytest.mark.skip(
                reason="External CMU recordings unavailable; configure HM_DDP_CMU_DIR"))
