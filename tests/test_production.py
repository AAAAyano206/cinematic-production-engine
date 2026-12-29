from fractions import Fraction

import numpy as np
import pytest
from cinematic_production_engine import api


def test_template_requires_explicit_rollover_cue():
    with pytest.raises(ValueError, match="rollover"):
        api.plan("arbitrary story")
    assert api.plan("四秒翻滚")["story"]["planner"] == "template-v1"


def test_camera_and_cue_use_same_time_origin():
    design = api.plan("rollover", "wide")
    states = [{"instances": [{"position_m": [i / 120, 0, 0.56]}]} for i in range(480)]
    cams = api.camera_states(design["project"], design["shot"], states, 320, 180)
    assert [cams[0]["t_s"], cams[-1]["t_s"]] == [0, 95 / 24]
    matrix = np.array(cams[23]["world_to_camera"])
    assert np.isclose(np.linalg.det(matrix[:, :3]), 1)
    cue = api.conform_audio_events(design["project"], design["shot"], [{"t_s": 1.25}])[
        0
    ]
    assert cue["picture_frame"] == 30
    assert cue["audio_sample"] == 60000
    timeline = api.Timeline(
        [
            {
                "start": 0,
                "end_exclusive": 6,
                "physics_in": 0,
                "physics_out": 1,
                "name": "test",
            }
        ],
        24,
    )
    assert timeline.source_time(3) == Fraction(1, 2)
    with pytest.raises(ValueError, match="outside timeline"):
        timeline.source_time(6)
