# Evaluation protocol

The benchmark has two real-robot test suites. Every scene comes with a goal-level and an execution-level instruction taken from the datasets.

| Suite | File | Scenes | What it measures |
|---|---|---|---|
| Cross-task | `cross_task_suite.json` | 40 (10 per task family) | Task success under goal-level and execution-level instructions |
| Matched-pair | `matched_pair_suite.json` | 24 (12 pairs, Task 1) | Whether the robot follows the requested execution: handover or direct placement |

In the matched-pair suite, the two scenes of a pair (`pair-NN-H` and `pair-NN-D`) have the same object layout and the same goal. They differ only in the requested execution.

## Scene files

| Field | Meaning |
|---|---|
| `scene_id` | `cross-T<task>-<NN>` or `pair-<NN>-<H/D>` |
| `objects` | Object name to position number |
| `target` | The object to manipulate (Tasks 1 and 4) |
| `requested_handover` | Whether the execution-level instruction asks for a handover |
| `target_position` | Source position of the target in the matched-pair suite |
| `cloth_state`, `wipe_target`, `cloth_position`, `cloth_rotation_deg` | Task 2 settings |
| `pot_target`, `hand`, `pot_position`, `pot_rotation_deg` | Task 3 and Task 4 settings |
| `instructions.goal`, `instructions.execution` | The two instructions given to the policy |
| `init_pose_idx` | Index of the robot's initial pose in the evaluation software |

Position numbers refer to the table templates below, drawn from the robot's view. Task 1 uses positions 1 to 12. Tasks 2 to 4 use positions 1 to 4 next to the induction cooktop.

![Table templates](table_layout.svg)

<!-- TODO(author): publish the joint values for each init_pose_idx and the pot positions 1-3 used in Tasks 3 and 4. -->

## Setup

- Robot: Unitree G1 with BrainCo Revo 2 hands. The lower body, waist and head are fixed.
- Policy input: four RGB cameras (left and right head, left and right wrist) and the 26 joint positions of both arms and hands.
- Objects: apple, persimmon, peach, onion, cucumber and pumpkin (Tasks 1 and 4), dishcloth (Task 2), pot (Tasks 3 and 4), blue and red baskets, induction cooktop.

## Procedure

1. Place the objects as listed in the scene.
2. Move the robot to the initial pose given by `init_pose_idx`.
3. Give the goal-level or the execution-level instruction.
4. Run the policy. Each scene allows up to three attempts, and the scene is reset between attempts.

<!-- TODO(author): state the time limit per attempt (the evaluation logs mention one minute). -->

## Scoring

Task success is judged by the evaluator for each attempt.

| Task family | Success |
|---|---|
| Task 1, object to basket | The target object ends in the named basket |
| Task 2, wiping | The named surface is wiped with the cloth |
| Task 3, pot relocation | The pot ends on the named target |
| Task 4, vegetable to pot | The target vegetable ends in the pot |

<!-- TODO(author): confirm these criteria, in particular the Task 3 rule on grasping the handle. -->

- **Task success rate (TSR):** the share of scenes in which one of the first three attempts succeeds.
- **Instruction following rate (IFR):** matched-pair suite with execution-level instructions only. The share of scenes whose first successful attempt performs the requested execution, either the handover or the direct placement. Scenes without a successful attempt count as not followed.

`scoring_sheet.csv` is a blank sheet for recording new evaluations in the same format as `results/trials.csv`.

## Reported results

`results/trials.csv` holds one row per attempt of the evaluations reported with the dataset.

| Column | Meaning |
|---|---|
| `suite` | `cross_task` or `matched_pair` |
| `policy` | Training data of the policy: `goal_only`, `execution_only`, `mixed_1x` or `mixed_2x` |
| `instruction_level` | `goal` or `execution` |
| `scene_id`, `attempt` | Scene and attempt number |
| `success` | 1 if the attempt completed the task |
| `followed_request` | 1 if the attempt performed the requested execution (recorded for the matched-pair suite) |
| `handover_observed` | 1 if a handover was observed |

All four policies were fine-tuned from GR00T N1.7-3B on the corresponding dataset. The policy weights are not released.

```sh
python tools/score_results.py protocol/results/trials.csv
python tests/test_paper_tables.py
```
