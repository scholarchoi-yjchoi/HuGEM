#!/usr/bin/env python3
"""Check that the evaluation scenes are consistent with the datasets.

For every scene, the goal-level instruction must be one of the Goal dataset's instructions and the
execution-level instruction one of the Execution dataset's instructions. The scene settings
(target object, requested hand, handover, target position) must also agree with the instruction text.

Usage:
    python tools/validate_protocol.py --goal-root /data/HuGEM-Goal --execution-root /data/HuGEM-Execution
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROTOCOL = Path(__file__).resolve().parent.parent / "protocol"


def instructions(root: Path) -> set[str]:
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    return set(tasks.index if "task" not in tasks.columns else tasks["task"])


def check_scene(scene: dict, goal: set[str], execution: set[str]) -> list[str]:
    errors = []
    text_goal, text_exec = scene["instructions"]["goal"], scene["instructions"]["execution"]
    if text_goal not in goal:
        errors.append("goal-level instruction is not in the Goal dataset")
    if text_exec not in execution:
        errors.append("execution-level instruction is not in the Execution dataset")
    target = scene.get("target")
    if target and (target not in text_exec or target not in text_goal):
        errors.append(f"target '{target}' is missing from an instruction")
    if "requested_handover" in scene and scene["requested_handover"] != (f"hand the {target} over" in text_exec):
        errors.append("requested_handover does not match the execution-level instruction")
    if "hand" in scene and f"using the {scene['hand']} hand" not in text_exec:
        errors.append(f"hand '{scene['hand']}' does not match the execution-level instruction")
    if "target_position" in scene and f"on the {scene['target_position']} of the table" not in text_exec:
        errors.append("target_position does not match the execution-level instruction")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--goal-root", type=Path, required=True, help="local folder of the Goal dataset")
    parser.add_argument("--execution-root", type=Path, required=True, help="local folder of the Execution dataset")
    args = parser.parse_args()
    goal, execution = instructions(args.goal_root), instructions(args.execution_root)
    failed = 0
    for name in ("cross_task_suite.json", "matched_pair_suite.json"):
        scenes = json.loads((PROTOCOL / name).read_text(encoding="utf-8"))["scenes"]
        for scene in scenes:
            for error in check_scene(scene, goal, execution):
                failed += 1
                print(f"{scene['scene_id']}: {error}")
        print(f"{name}: {len(scenes)} scenes checked")
    print("all scenes are consistent" if not failed else f"{failed} problems found")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
