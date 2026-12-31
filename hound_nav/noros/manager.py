#!/usr/bin/env python3
"""Dora manager node (manager_logic.py has the logic).

Inputs: control_state, local_map, goal, plan, tick (the control rate). Outputs: pdef, map and track (formats in
pdef_codec.py), path (for RViz), health.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dora import Node
from perception_models.dora_io import Health, decode, encode

from hound_nav.nav_config import load_hound_nav_config
from hound_nav.noros.manager_logic import Manager


def main() -> None:
    dora = Node()
    manager = Manager(load_hound_nav_config())
    health = Health(dora, "nav_manager")

    def handle(event):
        name = event["id"]
        if name == "tick":
            return manager.tick(time.monotonic())
        if name == "plan":
            return manager.on_plan(event["value"], event["metadata"])
        body = decode(event["value"])[1]
        if name == "goal":
            return manager.on_goal(body)
        if name == "control_state":
            manager.on_state(body["data"])
        elif name == "local_map":
            manager.on_map(body, time.monotonic())
        return []

    for event in dora:
        if event["type"] == "STOP":
            break
        if event["type"] != "INPUT":
            continue
        health.send()
        t0, new_map = time.perf_counter(), False
        try:
            for output, value, metadata in handle(event):
                dora.send_output(output, encode("path", value) if output == "path" else value, metadata)
                new_map |= output == "map"
            if event["id"] == "tick":
                health.add("step with a new map" if new_map else "step", (time.perf_counter() - t0) * 1e3)
        except ValueError:  # a bad message: the car stops if no good one follows
            traceback.print_exc()


if __name__ == "__main__":
    main()
