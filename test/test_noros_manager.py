"""The manager without ROS: when it asks for a plan, when it holds the car, what a moved goal does to the path."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hound_nav.noros.manager_logic import Manager
from hound_nav.pdef_codec import pack_plan, unpack_pdef, unpack_track

CFG = {"planner_hz": 5.0, "lookahead": 14.0, "wp_radius": 2.0, "Map_config": {}, "Dynamics_config": {},
       "Sampling_config": {}, "Cost_config": {}, "MPPI_config": {"TIMESTEPS": 16},
       "Planner_config": {"unstuck_expansions": 400,
                          "experiment_info_default": {"hysteresis": 10, "max_expansions": 100}}}


def ready(**cfg):
    m = Manager({**CFG, **cfg})
    fresh_map(m, 0.0)
    return m


def fresh_map(m, now):
    m.on_map({"origin": np.array([-5.0, -5.0, 0.0]), "resolution": 0.1, "elevation": np.zeros((100, 100), np.float32),
              "costmap": np.full((100, 100), 255.0, np.float32)}, now)


def step(m, now, x=0.0):
    state = np.zeros(17)
    state[0] = x
    m.on_state(state)
    return {name: (value, meta) for name, value, meta in m.tick(now)}


def plan(m, n=40, dt=0.05):
    path = np.zeros((n, 6))  # x y yaw v clock g
    path[:, 0], path[:, 3], path[:, 4] = np.arange(n) * 0.1, 2.0, np.arange(n) * dt
    path[:, 5] = np.where(np.arange(n) < n // 2, path[:, 4], path[:, 4] - n * dt)  # Bi-IGHA*: minus on the goal half
    m.on_plan(*pack_plan(path, success=True, expansions=5))


def held(out):
    return unpack_track(*out["track"])["goal_reached"]


def test_drives_only_with_goal_path_and_fresh_map():
    m = ready()
    out = step(m, 0.0)
    assert "map" in out and "pdef" not in out and held(out)
    m.on_goal({"id": 1, "pose": np.array([30.0, 0.0, 0.5])})
    out = step(m, 0.1)
    q = unpack_pdef(*out["pdef"])
    np.testing.assert_allclose(q["goal"], [14.0, 0.0, 0.5])  # cut to the lookahead
    assert held(out)
    plan(m)
    out = step(m, 0.2, x=1.0)
    track = unpack_track(*out["track"])
    assert not track["goal_reached"] and abs(track["reference"][0, 0]) < 1e-9
    assert not held(step(m, 1.0)) and held(step(m, 1.1))  # the last map came at 0.0
    fresh_map(m, 1.2)
    assert not held(step(m, 1.2))
    m.on_goal({"id": 2, "pose": np.zeros(0)})
    assert held(step(m, 1.25))


def test_moved_goal_keeps_the_path_and_the_running_query():
    m = ready()
    m.on_goal({"id": 1, "pose": np.array([10.0, 0.0, 0.0])})
    assert "pdef" in step(m, 0.0)
    m.on_goal({"id": 1, "pose": np.array([10.0, 0.05, 0.0])})
    plan(m)
    assert not held(step(m, 0.1))
    m.on_goal({"id": 2, "pose": np.array([10.0, 5.0, 0.0])})
    out = step(m, 0.3)
    assert held(out) and "pdef" in out
    m.on_goal({"id": 3, "pose": np.array([5.0, 5.0, 0.0])})
    plan(m)  # the answer for goal 2
    assert held(step(m, 0.4))


def test_when_a_new_plan_is_asked():
    for replan, at_half_second in (("path_end", False), ("period", True)):
        m = ready(replan=replan)
        m.on_goal({"id": 1, "pose": np.array([30.0, 0.0, 0.0])})
        step(m, 0.0)
        plan(m)  # 2 s long
        fresh_map(m, 0.5)
        assert ("pdef" in step(m, 0.5)) == at_half_second
        fresh_map(m, 2.5)
        m.asked = None
        assert "pdef" in step(m, 2.5)


def test_goal_reached_holds():
    m = ready()
    m.on_goal({"id": 1, "pose": np.array([10.0, 0.0, 0.0])})
    step(m, 0.0)
    plan(m)
    assert not held(step(m, 0.1, x=7.0)) and held(step(m, 0.2, x=8.5))
