"""The per-attempt records must reproduce the results reported in the paper (Tables V and VI)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from score_results import load, score  # noqa: E402

TRIALS = ROOT / "protocol" / "results" / "trials.csv"

# Table V: task success rate (%) on the cross-task suite (40 scenes), goal-level / execution-level instructions.
TABLE_V = {
    "goal_only": (92.5, 70.0),
    "execution_only": (27.5, 80.0),
    "mixed_1x": (85.0, 82.5),
    "mixed_2x": (95.0, 90.0),
}
# Table VI: matched-pair suite (24 scenes), execution-level TSR and IFR (%).
TABLE_VI = {
    "execution_only": (91.7, 91.7),
    "mixed_1x": (95.8, 62.5),
    "mixed_2x": (100.0, 50.0),
}
# Goal-level TSR (%) on the matched-pair suite.
GOAL_LEVEL_PAIR = {"goal_only": 100.0, "mixed_1x": 100.0, "mixed_2x": 100.0}


def pct(x):
    return round(100 * x, 1)


def test_cross_task_suite():
    result = score(load(TRIALS))
    for policy, (goal, execution) in TABLE_V.items():
        assert result[("cross_task", policy, "goal")]["scenes"] == 40
        assert pct(result[("cross_task", policy, "goal")]["tsr"]) == goal
        assert pct(result[("cross_task", policy, "execution")]["tsr"]) == execution


def test_matched_pair_suite():
    result = score(load(TRIALS))
    for policy, (tsr, ifr) in TABLE_VI.items():
        r = result[("matched_pair", policy, "execution")]
        assert r["scenes"] == 24
        assert pct(r["tsr"]) == tsr
        assert pct(r["ifr"]) == ifr
    for policy, tsr in GOAL_LEVEL_PAIR.items():
        assert pct(result[("matched_pair", policy, "goal")]["tsr"]) == tsr


if __name__ == "__main__":
    test_cross_task_suite()
    test_matched_pair_suite()
    print("Tables V and VI reproduced from protocol/results/trials.csv")
