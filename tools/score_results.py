#!/usr/bin/env python3
"""Compute task success rate (TSR) and instruction following rate (IFR) from per-attempt records.

TSR: a scene counts as a success if any of its first three attempts completes the task.
IFR: a scene counts if its first successful attempt also follows the requested execution
     (for example, a handover when one was requested). Scenes without a success count as 0.

Usage:
    python tools/score_results.py protocol/results/trials.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

MAX_ATTEMPTS = 3
POLICY_NAMES = {
    "goal_only": "trained on Goal",
    "execution_only": "trained on Execution",
    "mixed_1x": "trained on Mixed-1x",
    "mixed_2x": "trained on Mixed-2x",
}


def load(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Return {(suite, policy, instruction_level): {"scenes", "tsr", "ifr"}}. IFR is None when not recorded."""
    scenes = collections.defaultdict(list)
    for r in rows:
        if int(r["attempt"]) <= MAX_ATTEMPTS:
            scenes[(r["suite"], r["policy"], r["instruction_level"], r["scene_id"])].append(r)
    groups = collections.defaultdict(list)
    for (suite, policy, level, _), attempts in scenes.items():
        attempts.sort(key=lambda r: int(r["attempt"]))
        first_success = next((r for r in attempts if r["success"] == "1"), None)
        recorded = any(r["followed_request"] != "" for r in attempts)
        if first_success is not None and recorded and first_success["followed_request"] == "":
            raise ValueError(f"followed_request missing for the first successful attempt of {attempts[0]['scene_id']}")
        followed = first_success is not None and first_success["followed_request"] == "1"
        groups[(suite, policy, level)].append((first_success is not None, followed, recorded))
    result = {}
    for key, items in sorted(groups.items()):
        n = len(items)
        tsr = sum(s for s, _, _ in items) / n
        has_ifr = any(rec for _, _, rec in items)
        ifr = sum(f for _, f, _ in items) / n if has_ifr else None
        result[key] = {"scenes": n, "tsr": tsr, "ifr": ifr}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    print(f"{'suite':<13}{'policy':<24}{'instruction':<12}{'scenes':>7}{'TSR':>9}{'IFR':>9}")
    for (suite, policy, level), v in score(load(args.trials)).items():
        ifr = f"{100 * v['ifr']:.1f}" if v["ifr"] is not None else "-"
        print(f"{suite:<13}{POLICY_NAMES.get(policy, policy):<24}{level:<12}{v['scenes']:>7}{100 * v['tsr']:>9.1f}{ifr:>9}")


if __name__ == "__main__":
    main()
