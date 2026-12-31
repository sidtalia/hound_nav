"""Goal, state and map in; planner queries, the controller's map and its reference out. The path is kept in odom."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hound_nav.nav_config import as_float, stack_config
from hound_nav.noros import path_body
from hound_nav.pdef_buffer import LocalMapSnapshot, PDefBuffer
from hound_nav.pdef_codec import pack_map, pack_pdef, pack_track, unpack_plan
from hound_nav.track_time import need_plan
from hound_nav.traj_buffer import TrajBuffer
from hound_nav.utils import update_goal

QUERY_TIMEOUT_S = 5.0
MAP_TIMEOUT_S = 1.0  # the mapper has stopped: do not drive on an old map
LOG_PERIOD_S = 5.0

Out = List[Tuple[str, Any, Dict[str, Any]]]


class Manager:
    """Times are seconds of any steady clock."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        stack = stack_config(cfg)
        planner = stack["Planner_config"]
        info = planner["experiment_info_default"]
        if cfg.get("open_loop"):
            raise ValueError("open_loop is only in the ROS manager")
        self.timesteps = int(stack["MPPI_config"]["TIMESTEPS"])
        self.lookahead, self.wp_radius = as_float(stack["lookahead"]), as_float(stack["wp_radius"])
        self.metric = str(cfg.get("track_ref_metric", "screw"))
        self.screw_length = float(cfg.get("screw_length_m", 1.0))
        self.period = 1.0 / max(float(cfg.get("planner_hz", 5.0)), 0.1)
        # path_end: a new plan when the clock has passed the end of the path (branch R6). period: at planner_hz (main).
        self.replan = str(cfg.get("replan", "path_end"))
        if self.replan not in ("path_end", "period"):
            raise ValueError(f"replan must be path_end or period, not {self.replan!r}")
        self.hysteresis = int(info["hysteresis"])
        self.expansions = self.default_expansions = int(info["max_expansions"])
        self.max_expansions = int(planner["unstuck_expansions"])
        self.dims = int(cfg.get("control_state_dims", 17))

        self.buffer = PDefBuffer(state_dims=self.dims)
        self.traj = TrajBuffer()
        self.goal_id: Optional[int] = None
        self.target: Optional[np.ndarray] = None  # [[x, y, yaw]] of the waypoint
        self.goal, self.goal_index, self.reached = None, 0, False
        self.pdef = None  # the newest map, as the planner wants it
        self.new_map = self.new_state = False
        self.map_time = -np.inf
        self.asked: Optional[Tuple[int, float]] = None  # goal id and time of the query that runs
        self.last_query = -np.inf
        self.found_one = False
        self.count = dict.fromkeys(("maps", "queries", "plans", "tracks", "held"), 0)
        self.log_time: Optional[float] = None

    def on_state(self, data) -> None:
        if len(data) < self.dims:
            raise ValueError(f"control_state has {len(data)} values, nav needs {self.dims}")
        if not np.isfinite(data[: self.dims]).all():
            raise ValueError("control_state is not finite")
        self.buffer.set_state_vector(data)
        self.new_state = True

    def on_map(self, body: Dict[str, Any], now: float) -> None:
        origin = body["origin"]
        self.buffer.set_local_map(
            LocalMapSnapshot(
                elevation=body["elevation"],
                cost=body["costmap"],
                origin_x=float(origin[0]),
                origin_y=float(origin[1]),
                resolution=float(body["resolution"]),
            )
        )
        self.new_map, self.map_time = True, now
        self.count["maps"] += 1

    def on_goal(self, body: Dict[str, Any]) -> Out:
        """The same id: the waypoint moved a little in odom, the path stays. Another id: a new waypoint."""
        pose = body["pose"]
        self.target = np.array(pose, dtype=np.float64).reshape(1, 3) if len(pose) else None
        if body["id"] == self.goal_id:
            if self.target is None:
                self.traj.clear()
            return []
        self.goal_id = body["id"]
        self.goal, self.goal_index, self.reached = None, 0, False
        if self.target is not None and self.replan == "period":
            return []  # drives on along the old path until the new one is there
        self.traj.clear()
        return [self._path(np.zeros((0, 3)))]

    def on_plan(self, value, metadata: Dict[str, Any]) -> Out:
        path, ok, _expansions, _t, _diag = unpack_plan(value, metadata)
        asked, self.asked = self.asked, None
        if asked is None or asked[0] != self.goal_id or self.target is None:
            return []  # for a goal that is gone
        if not ok or path is None:
            if not self.found_one:
                self.expansions = min(self.expansions * 2, self.max_expansions)
            return []
        self.count["plans"] += 1
        self.found_one, self.expansions = True, self.default_expansions
        stored = np.array(path, dtype=np.float64)
        if stored.shape[1] >= 6:
            stored[:, -2] += asked[1]  # the path's clock starts at the query
        self.traj.replace(stored)
        return [self._path(path)]

    def tick(self, now: float) -> Out:
        out: Out = []
        state = self.buffer.get_state_copy()
        if state is None:
            return out
        if self.new_map:
            self.new_map = False
            self.pdef = self.buffer.snapshot_pdef()
            if self.pdef is not None:
                p = self.pdef
                out.append(("map", *pack_map(p.costmap, p.height_bev, p.normal_bev, map_center=p.map_center,
                                             map_res=p.map_res, map_gen=self.buffer.map_generation())))
        fresh = now - self.map_time <= MAP_TIMEOUT_S
        if self.target is not None:
            self.goal, self.reached, self.goal_index = update_goal(
                self.goal, state[:2], self.target, self.goal_index, self.lookahead, wp_radius=self.wp_radius,
                yaw=float(state[5]), screw_length_m=self.screw_length)
            if fresh and self.pdef is not None and not self.reached:
                out += self._query(state, now)
        if self.new_state:
            self.new_state = False
            out.append(self._track(state, fresh))
        self._log(now, fresh)
        return out

    def _query(self, state: np.ndarray, now: float) -> Out:
        if now - self.last_query < self.period or (self.asked and now - self.asked[1] < QUERY_TIMEOUT_S):
            return []
        if self.replan == "path_end" and not need_plan(self.traj.get(), now, 1):
            return []
        p = self.pdef
        self.last_query, self.asked = now, (self.goal_id, now)
        self.count["queries"] += 1
        goal = np.array([self.goal[0], self.goal[1], self.target[0, 2]])
        return [("pdef", *pack_pdef(p.costmap, p.height_bev, map_center=p.map_center, map_res=p.map_res, start=state,
                                    goal=goal, hysteresis=self.hysteresis, expansion_limit=self.expansions,
                                    query_t=now))]

    def _track(self, state: np.ndarray, fresh: bool):
        horizon = None
        if self.target is not None and fresh and not self.reached:
            horizon, _near_end = self.traj.horizon(state[:2], self.timesteps, yaw=float(state[5]), metric=self.metric,
                                                   screw_length_m=self.screw_length)
        hold = horizon is None
        self.count["tracks"] += 1
        self.count["held"] += hold
        return ("track", *pack_track(state, np.zeros((self.timesteps, 4)) if hold else horizon, goal_reached=hold))

    def _path(self, path):
        return "path", path_body("/hound_nav/local_plan", path), {}

    def _log(self, now: float, fresh: bool) -> None:
        if self.log_time is None:
            self.log_time = now
        if now - self.log_time < LOG_PERIOD_S:
            return
        why = ("no goal" if self.target is None else "goal reached" if self.reached else
               "no fresh map" if not fresh else "no path" if self.traj.empty() else "driving")
        c = " ".join(f"{k}={v / (now - self.log_time):.1f}/s" for k, v in self.count.items())
        print(f"[hound_manager] {why}: {c}", flush=True)
        self.log_time, self.count = now, dict.fromkeys(self.count, 0)
