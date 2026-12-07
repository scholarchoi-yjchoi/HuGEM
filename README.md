# HuGEM

A Humanoid Manipulation Dataset with Paired Goal- and Execution-Level Instructions.

HuGEM is a real-world humanoid manipulation dataset recorded on a Unitree G1 with two five-finger BrainCo Revo 2 hands. Every demonstration is described at two levels:

| Level | What it says | Example |
|---|---|---|
| Goal | What to achieve | pick up the apple and place it in the blue basket. |
| Execution | How to achieve it: source position, hand, handover | pick up the apple on the upper right of the table using the right hand, hand the apple over to the left hand, and place the apple in the blue basket at the left using the left hand. |

This repository contains a data loading example and the real-robot evaluation protocol. The data itself is hosted on the K-Humanoid Hub.

- Paper: [arXiv:2612.05026](https://arxiv.org/abs/2612.05026)
- Project page: <https://scholarchoi-yjchoi.github.io/HuGEM/>
- Datasets: [K-Humanoid Hub](https://k-humanoid.ai)

## Datasets

All four datasets contain the same 33,365 demonstrations (76.5 hours of real time\*) and the same camera videos. They differ only in the instructions attached to each demonstration.

| Dataset | Episodes | Instructions | Use |
|---|---:|---:|---|
| HuGEM-Goal | 33,365 | 16 goal-level | Train with goal-level instructions |
| HuGEM-Execution | 33,365 | 88 execution-level | Train with execution-level instructions |
| HuGEM-Mixed-1x | 33,365 | 104 (both levels) | Each demonstration once, with a goal-level or an execution-level instruction |
| HuGEM-Mixed-2x | 66,730 | 104 (both levels) | Each demonstration twice, once with each level |

The same episode number in HuGEM-Goal, HuGEM-Execution and HuGEM-Mixed-1x is the same recording. In HuGEM-Mixed-2x, episodes `i` and `i + 33,365` are the same recording.

| Task family | Goal-level | Execution-level | Demonstrations | Hours\* |
|---|---:|---:|---:|---:|
| Task 1: object to basket | 6 | 48 | 12,037 | 25.4 |
| Task 2: wiping | 2 | 12 | 6,685 | 29.8 |
| Task 3: pot relocation | 2 | 4 | 5,304 | 9.1 |
| Task 4: vegetable to pot | 6 | 24 | 9,339 | 12.2 |

## Quick start

```sh
# Python 3.12 or newer (LeRobot 0.6.1 requires it), for example in a new conda environment
conda create -n hugem python=3.12 -y && conda activate hugem
pip install -r requirements.txt

# Download a dataset from the K-Humanoid Hub (dataset ID from the hub page)
etri-robotai-cli datasets download <DATASET_ID> --dest ./downloads

# Inspect it
python examples/load_dataset.py summary --root ./downloads/<folder>
python examples/load_dataset.py episode --root ./downloads/<folder> --episode 0
python examples/load_dataset.py batch   --root ./downloads/<folder> --horizon 16
```

`examples/load_dataset.py` also shows how to save the four camera views of a frame, how to read the goal-level and execution-level instructions of the same recording, and how the two copies of a recording relate in HuGEM-Mixed-2x.

## Data format

The datasets use the LeRobot v3.0 format.

| Key | Shape | Content |
|---|---|---|
| `observation.state` | 26 | Joint positions: left arm 7, right arm 7, left hand 6, right hand 6 |
| `action` | 26 | Target joint positions in the same order |
| `observation.images.cam_left_high`, `cam_right_high` | 480 x 640 x 3 | Head stereo camera |
| `observation.images.cam_left_wrist`, `cam_right_wrist` | 480 x 640 x 3 | Wrist cameras |
| `task` | text | Goal-level or execution-level instruction |

\* **Timing:** `meta/info.json` declares 30 fps, but one frame is 1/60 s of real time. Dataset timestamps are therefore twice as long as the real motion. Keep using dataset timestamps with LeRobot, and divide by two when you need real time. The hours marked with \* are real time, counted at 60 frames per second.

## Evaluation protocol

`protocol/` describes the two real-robot test suites, the object layouts, the scoring rules and the per-attempt results of the reported evaluations. See [protocol/README.md](protocol/README.md).

```sh
python tools/score_results.py protocol/results/trials.csv   # task success and instruction following rates
python tests/test_paper_tables.py                          # checks the reported tables
python tools/validate_protocol.py --goal-root <HuGEM-Goal folder> --execution-root <HuGEM-Execution folder>
```

## People in the recordings

The recordings show the people who operated and supervised the robot. Do not use the data to identify or track individuals.

<!-- TODO(release): add the consent statement once consent from everyone in the recordings is confirmed. -->

## License

- Code in this repository: Apache License 2.0 ([LICENSE](LICENSE)).
- Datasets: CC BY-NC 4.0. Commercial use requires a separate agreement with ETRI ([DATASET_LICENSE.md](DATASET_LICENSE.md)).
- Any work that uses the datasets, non-commercial or commercial, must cite the paper below. If you use the code, please cite the paper as well.

## Citation

Cite the paper ([arXiv:2612.05026](https://arxiv.org/abs/2612.05026)) whenever you use HuGEM:

```bibtex
@article{choi2026hugem,
  title   = {{HuGEM}: A Humanoid Manipulation Dataset with Paired Goal- and Execution-Level Instructions},
  author  = {Choi, Yeongjae and Yun, Woo-han and Shin, Jaeho and Kim, Jaehong and Han, ByungOk},
  journal = {arXiv preprint arXiv:2612.05026},
  year    = {2026}
}
```
