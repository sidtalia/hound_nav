#!/usr/bin/env python3
"""Dora mission node: waypoints -> goal (mission_logic.py has the rules).

Inputs: control_state, map_odom, gps, gps_fix_type, mission_gps, goal (body: action, pose, frame), tick.
Outputs: goal (body: id, pose = x y yaw in odom, or empty = stop), sent every tick, so a restarted manager gets it too;
waypoints (a path for RViz), once a second; health.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from dora import Node
from perception_models.dora_io import Health, decode, encode

from hound_nav.nav_config import load_hound_nav_config
from hound_nav.noros import path_body
from hound_nav.noros.mission_logic import Mission


def handle(mission: Mission, name: str, body) -> None:
    if name == "control_state":
        mission.on_state(body["data"])
    elif name == "map_odom":
        mission.map_odom = np.array(body["pose"], dtype=np.float64)
    elif name == "gps":
        mission.on_gps(body["lat"], body["lon"], body["alt"], body["covariance"])
    elif name == "gps_fix_type":
        mission.fix_type = int(body["data"])
    elif name == "mission_gps":
        if mission.gps_mode and len(body["poses"]):  # lat, lon, alt in x, y, z
            mission.pending = np.array(body["poses"], dtype=np.float64)[:, :3]
            print(f"[hound_mission] GPS mission with {len(mission.pending)} waypoints", flush=True)
    elif name == "goal":
        print(f"[hound_mission] operator: {body}", flush=True)
        mission.on_command(body["action"], [float(v) for v in body.get("pose", [])], body.get("frame", "odom"))


def main() -> None:
    dora = Node()
    mission = Mission(load_hound_nav_config().get("mission_manager") or {})
    next_path = next_log = 0.0
    health = Health(dora, "nav_mission")
    for event in dora:
        if event["type"] == "STOP":
            break
        if event["type"] != "INPUT":
            continue
        if event["id"] != "tick":
            try:
                handle(mission, event["id"], decode(event["value"])[1])
            except Exception:  # a bad message or a missing mission file must not end the mission that runs
                traceback.print_exc()
            continue
        health.send()
        t0 = time.perf_counter()
        gid, pose = mission.goal()
        dora.send_output("goal", encode("goal", {"id": gid, "pose": np.zeros(0) if pose is None else pose}))
        health.add("goal", (time.perf_counter() - t0) * 1e3)
        now = time.monotonic()
        if now >= next_path:
            next_path = now + 1.0
            w = mission.in_odom()
            w = np.zeros((0, 3)) if w is None else np.nan_to_num(w)
            dora.send_output("waypoints", encode("path", path_body("/hound_nav/mission/waypoints", w)))
        if now >= next_log and mission.waiting_for():
            next_log = now + 5.0
            print(f"[hound_mission] waiting for {mission.waiting_for()}", flush=True)


if __name__ == "__main__":
    main()
