"""Where the mission node sends the car: frames, waypoint changes, operator commands."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hound_nav.noros.mission_logic import Mission, wgs84_to_enu


def file_mission(tmp_path, **cfg):
    f = tmp_path / "m.yaml"
    f.write_text(
        "frame_id: map\nwaypoints:\n- {x: 10.0, y: 5.0, z: 0.0, yaw: 0.0}\n- {x: 20.0, y: 5.0, z: 0.0, yaw: 1.0}\n"
    )
    on = {"mode": "rviz", "mission_file": str(f), "load_on_start": True, "publish_goals": True, "wp_radius": 2.0}
    return Mission({**on, **cfg})


def state(x, y, yaw=0.0):
    return [x, y, 0, 0, 0, yaw]


def test_map_waypoints_in_odom(tmp_path):
    m = file_mission(tmp_path)
    m.on_state(state(0, 0))
    assert m.goal()[1] is None and "map_odom" in m.waiting_for()
    s = math.sqrt(0.5)
    m.map_odom = np.array([10.0, 0.0, 0.0, s, 0.0, 0.0, s])  # odom sits at x = 10 in the map, turned 90 deg left
    first, goal = m.goal()
    np.testing.assert_allclose(goal, [5.0, 0.0, -math.pi / 2], atol=1e-9)
    m.map_odom = np.array([10.1, 0.0, 0.0, s, 0.0, 0.0, s])  # the filter corrects: same waypoint, same id
    again, goal = m.goal()
    assert again == first and abs(goal[1] - 0.1) < 1e-9
    m.on_state(state(4.0, 0.0))
    second, goal = m.goal()
    assert second != first and abs(goal[1] + 9.9) < 1e-9
    m.on_state(state(5.0, -9.0))
    last, goal = m.goal()
    assert last == second and m.done and goal is not None


def test_not_driven_unless_asked(tmp_path):
    for off in ({"record": True}, {"publish_goals": False}, {"load_on_start": False}, {"enabled": False}):
        assert not len(file_mission(tmp_path, **off).waypoints)


def test_operator(tmp_path):
    m = file_mission(tmp_path)
    m.on_state(state(1.0, 1.0))
    before = m.id
    m.on_command("goal", [1.0, 6.0])
    gid, goal = m.goal()
    assert gid != before
    np.testing.assert_allclose(goal, [1.0, 6.0, math.pi / 2])
    m.on_command("cancel")
    assert m.goal()[0] != gid and m.goal()[1] is None
    m.on_command("mission")
    for bad in (("goal", [1.0]), ("goal", [math.nan, 1.0]), ("goal", [1.0, 1.0], "gps"), ("fly",)):
        with pytest.raises(ValueError):
            m.on_command(*bad)
        assert len(m.waypoints) == 2  # what ran before stays


def test_gps():
    m = Mission({"mode": "gps", "wp_radius": 2.0, "min_fix_type": 3, "max_h_acc_m": 2.5})
    m.on_state(state(100.0, 50.0))
    m.pending = np.array([[47.0001, -122.0, 0.0], [47.0001, -121.9999, 0.0]])
    m.fix_type = 3
    m.on_gps(47.0, -122.0, 0.0, [25.0] + [0.0] * 8)
    assert m.goal()[1] is None and "accuracy 5.00" in m.waiting_for()
    m.on_gps(47.0, -122.0, 0.0, [1.0] + [0.0] * 8)
    first, goal = m.goal()
    north = wgs84_to_enu([47.0001, -122.0, 0.0], [47.0, -122.0, 0.0])[1]
    assert 11.0 < north < 11.3
    np.testing.assert_allclose(goal, [100.0, 50.0 + north, math.pi / 2], atol=1e-6)
    m.on_state(state(100.0, 50.0 + north - 1.0))
    assert m.goal()[0] == first + 1


def test_bezier(tmp_path):
    m = file_mission(tmp_path, path_interp="bezier", lookahead=4.0)
    m.map_odom = np.array([0.0, 0, 0, 1, 0, 0, 0])
    m.on_state(state(10.0, 5.0))
    gid, goal = m.goal()
    assert 13.5 < goal[0] < 14.5 and gid == m.id
