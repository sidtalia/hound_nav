#!/usr/bin/env python3
"""Dora controller node: MPPI follows the track. Inputs: map, track. Outputs: drive_command, for the FCU node
(steering angle in rad and speed in m/s; with 3 controls a twist), health.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dora import Node

COOLDOWN_S = 1.0  # the halt after a step where every sample was lethal


def main() -> None:
    dora = Node()  # before the slow imports: dora starts no node until all have connected

    import numpy as np
    import torch
    from perception_models.dora_io import Health, encode

    from hound_nav.cuda_cache import ensure_torch_extensions_dir
    from hound_nav.deps_path import load_class, setup_dependency_paths
    from hound_nav.nav_config import load_hound_nav_config, stack_config
    from hound_nav.pdef_codec import unpack_map, unpack_track
    from hound_nav.wire_scale import to_wire

    ensure_torch_extensions_dir()
    setup_dependency_paths()
    from mppi.MPPI import MPPI

    cfg = load_hound_nav_config()
    stack = stack_config(cfg)
    state_dims = int(cfg.get("control_state_dims", 17))
    dyn_cfg = dict(stack["Dynamics_config"], NX=state_dims, state_dims=state_dims, throttle_to_wheelspeed=1.0,
                   steering_max=1.0)  # MPPI samples rad and m/s
    cost_cfg, sample_cfg = stack["Cost_config"], stack["Sampling_config"]
    mppi_cfg, map_cfg = stack["MPPI_config"], stack["Map_config"]
    nu = int(sample_cfg["control_dim"])
    if "steer_lim" in sample_cfg:
        steer_lim, max_spd = float(sample_cfg["steer_lim"]), float(sample_cfg["max_spd"])
        min_spd = float(sample_cfg.get("min_spd", 0.0))
    else:
        steer_lim, max_spd = 1.0, float(sample_cfg.get("max_thr", 1.0))
        min_spd = float(sample_cfg.get("min_thr", 0.0))

    device = torch.device("cuda")
    costs = load_class(cost_cfg["file"], cost_cfg["class"])(cost_cfg, map_cfg, device=device)
    sampling = load_class(sample_cfg["file"], sample_cfg["class"])(sample_cfg, mppi_cfg, device=device)
    dynamics = load_class(dyn_cfg["file"], dyn_cfg["class"])(dyn_cfg, map_cfg, mppi_cfg, device=device)
    controller = MPPI(dynamics, costs, sampling, mppi_cfg, device)
    print(f"[hound_controller] ready: steering <= {steer_lim:.3f} rad, speed {min_spd:.2f} to {max_spd:.2f} m/s", flush=True)

    def tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=torch.float32)

    def send(act) -> None:
        if nu == 3:
            vx, vy, wz = to_wire(float(act[0]), float(act[1]), float(act[2]))
            dora.send_output("drive_command", encode("twist_command", {"vx": vx, "vy": vy, "wz": wz}))
            return
        dora.send_output("drive_command", encode("drive_command", {
            "stamp_ns": time.time_ns(), "frame_id": "base_link",
            "steering_angle": float(np.clip(act[0], -steer_lim, steer_lim)),
            "speed": float(np.clip(act[1], -max_spd, max_spd))}))

    center = None  # of the map, in odom
    map_gen = -1
    action = np.zeros(nu)
    cooldown_until = log_time = halt_log = 0.0
    times = []
    health = Health(dora, "nav_controller")

    def on_map(m) -> None:
        nonlocal center, map_gen
        if m["map_gen"] == map_gen:
            return
        t0 = time.perf_counter()
        height, normal = tensor(m["height"]), tensor(m["normals"])
        controller.Dynamics.set_BEV(height, normal)
        controller.Costs.set_BEV(height, normal, tensor(m["costmap"]))
        center, map_gen = np.array(m["map_center"][:2], dtype=np.float64), m["map_gen"]
        health.add("take a new map", (time.perf_counter() - t0) * 1e3)

    def on_track(tr) -> None:
        nonlocal action, cooldown_until, log_time, halt_log
        if tr["goal_reached"] or len(tr["reference"]) < 1:
            action = np.zeros(nu)
            send(action)
            return
        t0 = time.perf_counter()
        # The reference is relative to the robot; MPPI wants both relative to the middle of the map.
        state, ref = np.copy(tr["state"]), np.copy(tr["reference"])
        ref[:, :2] += state[:2] - center
        controller.Costs.set_path(tensor(ref))
        state[:2] -= center
        state[2] = 0.0  # the map's heights are relative to its middle cell
        if nu == 2:
            state[-2:] = action  # the last command
        action = controller.forward(tensor(state), num_iters=int(mppi_cfg["n_iter"])).cpu().numpy().astype(np.float64)[0]
        if nu == 2:
            action = np.clip(action, [-steer_lim, min_spd], [steer_lim, max_spd])
        now = time.perf_counter()
        times.append(now - t0)
        health.add("MPPI", (now - t0) * 1e3)
        if controller.Costs.constraint_violation:
            if state[6] > 0.5:
                controller.reset()
            cooldown_until = now + COOLDOWN_S
            if now - halt_log >= 1.0:
                halt_log = now
                print("[hound_controller] every sample is lethal: halt", flush=True)
        if not np.isfinite(action).all():
            raise ValueError(f"MPPI returned {action}")
        if now < cooldown_until:
            action = np.zeros(nu)
        send(action)
        if now - log_time >= 5.0:
            log_time = now
            print(f"[hound_controller] {np.mean(times) * 1e3:.1f} ms (max {max(times) * 1e3:.1f}, n {len(times)}) "
                  f"command {np.array2string(action, precision=3)}", flush=True)
            times.clear()

    for event in dora:
        if event["type"] == "STOP":
            break
        if event["type"] != "INPUT":
            continue
        health.send()
        try:
            if event["id"] == "map":
                on_map(unpack_map(event["value"], event["metadata"]))
            elif event["id"] == "track" and center is not None:
                on_track(unpack_track(event["value"], event["metadata"]))
        except Exception:  # no command goes out: the FCU node stops the car
            traceback.print_exc()
            action = np.zeros(nu)


if __name__ == "__main__":
    main()
