"""The nav nodes without ROS: mission -> manager -> planner (../planner_dora_node.py) -> manager -> controller.

composite_sensing's dora/dataflow.py wires them. The ROS versions (../manager_dora_node.py, ../controller_dora_node.py,
../mission_manager_node.py) are for the holonomic base and its simulator.
"""

import time

import numpy as np


def path_body(topic, path, frame_id="odom"):
    """Body of a ``path`` message from rows x, y, yaw, ...; z is the last column of a planner path (signed time)."""
    p = np.asarray(path, dtype=np.float64)
    poses = np.zeros((len(p), 7))  # x y z qw qx qy qz
    if len(p):
        poses[:, :2] = p[:, :2]
        poses[:, 2] = p[:, -1] if p.shape[1] > 4 else 0.0
        poses[:, 3], poses[:, 6] = np.cos(p[:, 2] / 2), np.sin(p[:, 2] / 2)
    return {"topic": topic, "stamp_ns": time.time_ns(), "frame_id": frame_id, "latched": False, "poses": poses}
