#!/usr/bin/env python3
"""Dora planner: IGHA* search only. Input pdef (start, goal, map) → plan."""

from __future__ import annotations

import sys
from pathlib import Path

_HOUND_NAV_ROOT = Path(__file__).resolve().parent.parent
if _HOUND_NAV_ROOT.is_dir():
    sys.path.insert(0, str(_HOUND_NAV_ROOT))

import os
import time
import traceback
from typing import Any, Dict, Optional

from hound_nav.cuda_cache import ensure_torch_extensions_dir
from hound_nav.deps_path import setup_dependency_paths

_jit_dir = ensure_torch_extensions_dir()
print(f"[hound_planner] TORCH_EXTENSIONS_DIR={_jit_dir}", flush=True)

import numpy as np
import torch
from dora import Node
from hound_nav.pdef_codec import pack_plan, unpack_pdef
from perception_models.dora_io import Health


def _search(
    planner: Any,
    *,
    map_center: np.ndarray,
    start_state: np.ndarray,
    goal_xy: np.ndarray,
    costmap: np.ndarray,
    heightmap: np.ndarray,
    map_res: float,
    hysteresis: int,
    expansion_limit: int,
    stop: bool,
    cruise_speed_mps: float,
    holonomic: bool = False,
    min_goal_dist_m: float = 0.3,
) -> tuple[bool, Optional[np.ndarray], int]:
    goal_dist = float(np.linalg.norm(start_state[:2] - goal_xy[:2]))
    # Too close to bother searching (already at goal). Was hard-coded 5.0 m,
    # which rejected normal RViz goals a few meters away.
    if goal_dist < min_goal_dist_m:
        print(
            f"[hound_planner] skip search: goal_dist={goal_dist:.2f}m "
            f"< min={min_goal_dist_m:.2f}m",
            flush=True,
        )
        return False, None, 0

    bitmap = torch.ones(
        (costmap.shape[0], costmap.shape[1], 2), dtype=torch.float32
    )
    bitmap[..., 0] = torch.from_numpy(np.ascontiguousarray(costmap))
    bitmap[..., 1] = torch.from_numpy(np.ascontiguousarray(heightmap))
    offset = map_res * np.array(bitmap.shape[:2], dtype=np.float64) * 0.5
    # holonomic_6D state is x, y, yaw, vx, vy, omega. Kinodynamic stays 4.
    n = 6 if holonomic else 4
    start = torch.zeros(n, dtype=torch.float32)
    goal = torch.zeros(n, dtype=torch.float32)
    start[:2] = torch.from_numpy(start_state[:2] + offset - map_center)
    goal[:2] = torch.from_numpy(goal_xy[:2] + offset - map_center)
    yaw = float(start_state[5])
    dx = float(goal[0] - start[0])
    dy = float(goal[1] - start[1])
    # A clicked pose carries its own heading. Otherwise aim along the goal bearing.
    goal_yaw = (
        float(goal_xy[2]) if goal_xy.size >= 3 else float(np.arctan2(dy, dx))
    )
    if n == 6:
        start[2] = yaw
        start[3] = float(start_state[6])
        start[4] = float(start_state[7]) if start_state.size > 7 else 0.0
        start[5] = float(start_state[14]) if start_state.size > 14 else 0.0
        goal[2] = goal_yaw
        goal[3] = 0.0 if stop else float(cruise_speed_mps)
    else:
        start[2] = yaw
        start[3] = float(np.linalg.norm(start_state[6:8]))
        if start[3] > 1.0 and start_state[6] > 0.5:
            v = start_state[6:8]
            dx_v = v[0] * np.cos(yaw) - v[1] * np.sin(yaw)
            dy_v = v[0] * np.sin(yaw) + v[1] * np.cos(yaw)
            start[2] = float(np.arctan2(dy_v, dx_v))
        goal[2] = goal_yaw
        goal[3] = 0.0 if stop else float(cruise_speed_mps)

    # IGHA* pybind expects int hysteresis_threshold (not float).
    success = planner.search(
        start, goal, bitmap, int(expansion_limit), int(hysteresis), True
    )
    prof = planner.get_profiler_info()
    expansions = int(prof[7]) if prof is not None and len(prof) > 7 else 0
    if not success:
        return False, None, expansions
    path = planner.get_best_path().numpy()
    path = np.flip(path, axis=0)
    path[..., :2] -= offset
    path[..., :2] += map_center
    return True, path, expansions


def main() -> None:
    setup_dependency_paths()
    from hound_nav.deps_path import load_class

    # The search from IGHAStar with the vehicle models of simplified_nav_models.
    create_planner = load_class("simplified_nav_models/load_model.py", "load_model")
    from hound_nav.nav_config import load_hound_nav_config, stack_config

    launch_cfg = load_hound_nav_config()
    Config = stack_config(launch_cfg)
    cruise_speed_mps = float(launch_cfg.get("cruise_speed_mps", 10.0))

    planner_cfg = Config["Planner_config"]
    bidirectional = bool(
        planner_cfg["experiment_info_default"].get("bidirectional", False)
    )

    planner = None
    dt_sum = 0.0
    dt_n = 0
    n_ok = 0
    dt_log_t = 0.0
    log_period_s = 1.0
    dora = Node()
    health = Health(dora, "nav_planner")
    for event in dora:
        if event is None or event.get("type") == "STOP":
            break
        if event.get("type") != "INPUT":
            continue
        health.send()
        if event.get("id") != "pdef":
            continue
        try:
            pdef = unpack_pdef(event.get("value"), event.get("metadata") or {})
        except Exception:
            traceback.print_exc()
            arr, meta = pack_plan(None, success=False, expansions=0, query_t=0.0)
            dora.send_output("plan", arr, meta)
            continue

        query_t = float(pdef.get("query_t", 0.0))

        if planner is None:
            planner_cfg["experiment_info_default"]["node_info"]["map_res"] = float(
                pdef["map_res"]
            )
            planner = create_planner(planner_cfg, bidirectional=bidirectional)
            print(
                f"[hound_planner] IGHA* ready bi={bidirectional} "
                f"map_res={pdef['map_res']} cruise={cruise_speed_mps:.1f} m/s",
                flush=True,
            )

        t0 = time.perf_counter()
        try:
            ok, path, expansions = _search(
                planner,
                map_center=pdef["map_center"],
                start_state=pdef["start"],
                goal_xy=pdef["goal"],
                costmap=pdef["costmap"],
                heightmap=pdef["height"],
                map_res=pdef["map_res"],
                hysteresis=pdef["hysteresis"],
                expansion_limit=pdef["expansion_limit"],
                stop=False,
                cruise_speed_mps=cruise_speed_mps,
                holonomic=str(
                    planner_cfg["experiment_info_default"]["node_info"].get(
                        "node_type", ""
                    )
                )
                == "holonomic_6D",
            )
        except Exception:
            traceback.print_exc()
            ok, path, expansions = False, None, 0
        dt = time.perf_counter() - t0
        health.add("search", dt * 1e3)
        n = 0 if path is None else len(path)
        gxy = pdef["goal"]
        sxy = pdef["start"]
        gdist = float(np.linalg.norm(sxy[:2] - gxy[:2]))
        arr, meta = pack_plan(
            path,
            success=ok,
            expansions=expansions,
            query_t=query_t,
            dt_s=dt,
            goal_dist_m=gdist,
            expansion_limit=int(pdef.get("expansion_limit", 0)),
        )
        dora.send_output("plan", arr, meta)
        dt_sum += dt
        dt_n += 1
        if ok:
            n_ok += 1
        now = time.perf_counter()
        if dt_log_t <= 0.0:
            dt_log_t = now
        elif now - dt_log_t >= log_period_s:
            mean_dt = dt_sum / max(dt_n, 1)
            print(
                f"[hound_planner] dt={mean_dt:.3f}s (n={dt_n} ok={n_ok} "
                f"last={dt:.3f}s ok={ok} path={n} exp={expansions} "
                f"goal_dist={gdist:.2f}m)",
                flush=True,
            )
            dt_log_t = now
            dt_sum = 0.0
            dt_n = 0
            n_ok = 0


if __name__ == "__main__":
    main()
