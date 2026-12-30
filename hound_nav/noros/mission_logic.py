"""Which waypoint the robot drives to: a mission file, the autopilot's GPS mission, or one goal typed by the operator.

Every goal is given in the odom frame. It keeps its id while the same waypoint only moves in that frame (the particle
filter or the GPS shifts it a little all the time); a new id means a new waypoint.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

from hound_nav.path_bezier import carrot_on_path, interpolate_path

_EARTH_RADIUS_M = 6378137.0


def wgs84_to_enu(p, origin) -> np.ndarray:
    """East, north, up (m) of p = lat, lon (deg), alt (m) seen from origin."""
    north = math.radians(p[0] - origin[0]) * _EARTH_RADIUS_M
    east = math.radians(p[1] - origin[1]) * _EARTH_RADIUS_M * math.cos(math.radians(origin[0]))
    return np.array([east, north, p[2] - origin[2]])


def rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def load_mission(path: str) -> Tuple[str, np.ndarray]:
    """Frame and waypoints (x, y, z, yaw) of a mission file."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    rows = [
        [float(w["x"]), float(w["y"]), float(w.get("z", 0.0)), float(w.get("yaw", 0.0))]
        for w in data["waypoints"]
    ]
    if not rows or not np.isfinite(rows).all():
        raise ValueError(f"{path}: no waypoints, or one that is not a number")
    return str(data.get("frame_id", "map")), np.array(rows)


class Mission:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        """cfg: the ``mission_manager`` block of the SSoT."""
        self.gps_mode = str(cfg.get("mode", "gps")).lower() == "gps"
        self.file = str(cfg.get("mission_file") or "")
        self.radius = float(cfg.get("wp_radius", 1.0))
        self.min_fix = int(cfg.get("min_fix_type", 3))
        self.max_h_acc = float(cfg.get("max_h_acc_m", 2.5))
        self.bezier = str(cfg.get("path_interp", "none")).lower() in ("bezier", "bezier_curve", "spline")
        self.samples = int(cfg.get("bezier_samples", 40))
        self.lookahead = float(cfg.get("lookahead", 8.0))
        self.robot: Optional[np.ndarray] = None  # x, y, yaw in odom
        self.map_odom: Optional[np.ndarray] = None  # odom's pose in the map: x y z qw qx qy qz
        self.fix: Optional[np.ndarray] = None  # lat, lon, alt
        self.fix_robot: Optional[np.ndarray] = None  # where the robot was in odom at that fix
        self.h_acc = math.inf
        self.fix_type = 0
        self.pending: Optional[np.ndarray] = None  # a GPS mission that waits for a good fix
        self.id = time.time_ns()  # not 0: a restarted node must not repeat an id
        self.clear()
        # As the ROS node: with record on, or publish_goals off, the file is not driven.
        if (
            not self.gps_mode
            and cfg.get("enabled", True)
            and cfg.get("load_on_start")
            and cfg.get("publish_goals")
            and not cfg.get("record")
        ):
            self.load()

    def start(self, frame: str, waypoints) -> None:
        self.frame, self.waypoints = frame, np.asarray(waypoints, dtype=np.float64)
        self.index, self.done = 0, False
        self.id += 1

    def clear(self) -> None:
        self.start("odom", np.zeros((0, 4)))

    def load(self) -> None:
        self.start(*load_mission(self.file))
        print(f"[hound_mission] {len(self.waypoints)} waypoints in {self.frame} from {self.file}", flush=True)

    # Inputs
    def on_state(self, state) -> None:
        self.robot = np.array([state[0], state[1], state[5]], dtype=np.float64)

    def on_gps(self, lat: float, lon: float, alt: float, covariance) -> None:
        self.fix, self.fix_robot = np.array([lat, lon, alt], dtype=np.float64), self.robot
        c = float(covariance[0])
        self.h_acc = math.sqrt(c) if c > 0.0 and math.isfinite(c) else math.inf

    def on_command(self, action: str, pose=(), frame: str = "odom") -> None:
        """goal (pose = x, y[, yaw]) | cancel | mission (the file again, from its first waypoint)."""
        if action == "goal":
            if len(pose) not in (2, 3) or not np.isfinite(pose).all() or frame not in ("odom", "map"):
                raise ValueError(f"goal needs x y [yaw] in odom or map, not {pose} in {frame}")
            self.start(frame, [[pose[0], pose[1], 0.0, pose[2] if len(pose) == 3 else math.nan]])
        elif action == "cancel":
            self.clear()
        elif action == "mission":
            self.load()
        else:
            raise ValueError(f"unknown command {action!r}")
        self.pending = None

    # Output
    def in_odom(self) -> Optional[np.ndarray]:
        """The waypoints as x, y, yaw in odom; None while what places their frame is missing. Yaw NaN: free."""
        w = self.waypoints
        if self.frame == "odom":
            return w[:, [0, 1, 3]]
        if self.frame == "gps":
            if self.fix is None or self.fix_robot is None:
                return None
            xy = np.array([wgs84_to_enu(p, self.fix)[:2] for p in w[:, :3]]) + self.fix_robot[:2]
            return np.column_stack([xy, np.full(len(w), math.nan)])
        if self.map_odom is None:
            return None
        R = rotation(self.map_odom[3:7])  # row vectors times R: the inverse rotation
        xyz = (w[:, :3] - self.map_odom[:3]) @ R
        ahead = np.column_stack([np.cos(w[:, 3]), np.sin(w[:, 3]), np.zeros(len(w))]) @ R
        return np.column_stack([xyz[:, :2], np.arctan2(ahead[:, 1], ahead[:, 0])])

    def waiting_for(self) -> str:
        if self.pending is not None:
            return (
                f"a GPS fix for the new mission: type {self.fix_type} (needs {self.min_fix}), "
                f"accuracy {self.h_acc:.2f} m (needs < {self.max_h_acc:.2f})"
            )
        if not len(self.waypoints):
            return "a mission or a goal"
        if self.robot is None:
            return "control_state"
        if self.in_odom() is None:
            return "gps" if self.frame == "gps" else "map_odom (the particle filter)"
        return ""

    def goal(self) -> Tuple[int, Optional[np.ndarray]]:
        """The goal's id and x, y, yaw in odom (None: no goal, the robot stops)."""
        if (
            self.pending is not None
            and self.fix is not None
            and self.fix_type >= self.min_fix
            and self.h_acc < self.max_h_acc
        ):
            self.start("gps", np.column_stack([self.pending, np.full(len(self.pending), math.nan)]))
            self.pending = None
        w = self.in_odom() if len(self.waypoints) else None
        if w is None or self.robot is None:
            return self.id, None
        if self.bezier and len(w) > 1:
            xy, yaw, self.done = carrot_on_path(
                interpolate_path(w, self.samples), self.robot[:2], self.lookahead, self.radius
            )
            return self.id, np.array([*xy, yaw])
        while not self.done and math.dist(w[self.index, :2], self.robot[:2]) < self.radius:
            last = len(w) - 1
            print(f"[hound_mission] waypoint {self.index}/{last} reached", flush=True)
            if self.index == last:
                self.done = True
            else:
                self.index += 1
                self.id += 1
        out = w[self.index].copy()
        if math.isnan(out[2]):  # straight at it
            d = out[:2] - self.robot[:2]
            out[2] = math.atan2(d[1], d[0]) if d @ d > 1e-8 else self.robot[2]
        return self.id, out
