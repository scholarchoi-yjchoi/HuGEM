#!/usr/bin/env python3
"""Load the HuGEM datasets with LeRobot.

HuGEM is released as four LeRobot v3.0 datasets that share the same 33,365 recordings:

    HuGEM-Goal       one goal-level instruction per recording (16 instructions)
    HuGEM-Execution  one execution-level instruction per recording (88 instructions)
    HuGEM-Mixed-1x   one instruction per recording, drawn from both levels (104 instructions)
    HuGEM-Mixed-2x   every recording twice, once per instruction level (66,730 episodes)

While the datasets are private on the K-Humanoid Hub, download them first and pass the folder with --root:

    etri-robotai-cli datasets download <DATASET_ID> --dest ./downloads

Examples:
    # Summarize a dataset stored in a local folder
    python load_dataset.py summary --root /data/HuGEM-Goal

    # Read one episode, build a training batch, or save the four camera views
    python load_dataset.py episode --root /data/HuGEM-Goal --episode 0
    python load_dataset.py batch   --root /data/HuGEM-Goal --horizon 16
    python load_dataset.py views   --root /data/HuGEM-Goal --episode 0 --out views.png

    # Show the goal-level and execution-level instruction of the same recording
    python load_dataset.py pair --goal-root /data/HuGEM-Goal --execution-root /data/HuGEM-Execution --episode 0

    # Show that the two copies of a recording in HuGEM-Mixed-2x hold the same robot data
    python load_dataset.py mixed2x --root /data/HuGEM-Mixed-2x --episode 0

Timing:
    `meta/info.json` declares 30 fps, but one dataset frame is 1/60 s of real time. LeRobot therefore reports
    timestamps that are twice as long as the real motion. Keep using dataset timestamps with LeRobot, for example in
    `delta_timestamps`, and divide by two (or use `real_seconds`) when you need real time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

HUB_ORG = "etri-humanoidrobotsystems"
DATASET_PREFIX = "HuGEM"
DATASET_NAMES = tuple(f"{DATASET_PREFIX}-{suffix}" for suffix in ("Goal", "Execution", "Mixed-1x", "Mixed-2x"))

CAMERAS = (
    "observation.images.cam_left_high",
    "observation.images.cam_right_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
REAL_HZ = 60  # One dataset frame is 1/60 s of real time.


def repo_id_of(root: str | Path | None, name: str | None) -> str:
    """Return the Hub repository id. A local folder keeps its own folder name."""
    label = name or (Path(root).name if root else None)
    if label is None:
        raise SystemExit("Give --root for a local folder or --name for a dataset on the Hub.")
    return f"{HUB_ORG}/{label}"


def open_dataset(root=None, name=None, episodes=None, delta_timestamps=None) -> LeRobotDataset:
    """Open a dataset from a local folder (`root`) or from the Hugging Face Hub (`name`)."""
    return LeRobotDataset(
        repo_id_of(root, name),
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )


def real_seconds(frames: int) -> float:
    """Convert a number of dataset frames to seconds of real time."""
    return frames / REAL_HZ


def episode_range(meta: LeRobotDatasetMetadata, episode: int) -> tuple[int, int]:
    """Return the [start, end) range of an episode in the whole dataset."""
    row = meta.episodes[episode]
    return int(row["dataset_from_index"]), int(row["dataset_to_index"])


def instruction_of(meta: LeRobotDatasetMetadata, episode: int) -> str:
    """Return the language instruction of an episode."""
    return meta.episodes[episode]["tasks"][0]


def summary(args: argparse.Namespace) -> None:
    meta = LeRobotDatasetMetadata(repo_id_of(args.root, args.name), root=args.root)
    state_names = meta.features["observation.state"]["names"]
    state_names = state_names[0] if isinstance(state_names[0], list) else state_names
    print(f"Dataset        {meta.repo_id}")
    print(f"Episodes       {meta.total_episodes:,}")
    print(f"Frames         {meta.total_frames:,} ({real_seconds(meta.total_frames) / 3600:.1f} h of real time)")
    print(f"Declared fps   {meta.fps} (one frame is 1/{REAL_HZ} s of real time)")
    print(f"Robot          {meta.robot_type}")
    print(f"Instructions   {len(meta.tasks)}")
    print(f"Cameras        {', '.join(key.rsplit('.', 1)[-1] for key in meta.camera_keys)}")
    print(f"State/action   {len(state_names)} joints: {', '.join(state_names)}")


def episode(args: argparse.Namespace) -> None:
    dataset = open_dataset(args.root, args.name, episodes=[args.episode])
    start, end = episode_range(dataset.meta, args.episode)
    print(f"Episode {args.episode}: {end - start} frames, {real_seconds(end - start):.1f} s of real time")
    print(f"Instruction: {instruction_of(dataset.meta, args.episode)}")

    frame = dataset[0]
    for key, value in frame.items():
        shape = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
        print(f"  {key:<36} {shape}")


def batch(args: argparse.Namespace) -> None:
    """Build a training batch with the current observation and the next `horizon` actions."""
    meta = LeRobotDatasetMetadata(repo_id_of(args.root, args.name), root=args.root)
    delta_timestamps = {"action": [step / meta.fps for step in range(args.horizon)]}
    dataset = open_dataset(args.root, args.name, episodes=[args.episode], delta_timestamps=delta_timestamps)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    sample = next(iter(loader))
    print(f"images         {tuple(sample[CAMERAS[0]].shape)}  value range [{sample[CAMERAS[0]].min():.2f}, {sample[CAMERAS[0]].max():.2f}]")
    print(f"state          {tuple(sample['observation.state'].shape)}")
    print(f"action chunk   {tuple(sample['action'].shape)}  ({real_seconds(args.horizon):.3f} s of real motion)")
    print(f"action_is_pad  {tuple(sample['action_is_pad'].shape)}")
    print(f"instruction    {sample['task'][0]}")


def views(args: argparse.Namespace) -> None:
    """Save the four camera views of the middle frame of an episode as one image."""
    from PIL import Image

    dataset = open_dataset(args.root, args.name, episodes=[args.episode])
    frame = dataset[dataset.num_frames // 2]
    tiles = [(frame[key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for key in CAMERAS]
    image = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    Image.fromarray(image).save(args.out)
    print(f"Saved {args.out}: left and right head cameras on top, left and right wrist cameras below")


def pair(args: argparse.Namespace) -> None:
    """The same episode number in the Goal and Execution datasets is the same recording."""
    goal = LeRobotDatasetMetadata(repo_id_of(args.goal_root, f"{DATASET_PREFIX}-Goal"), root=args.goal_root)
    execution = LeRobotDatasetMetadata(repo_id_of(args.execution_root, f"{DATASET_PREFIX}-Execution"), root=args.execution_root)
    print(f"Episode {args.episode}")
    print(f"  goal level:      {instruction_of(goal, args.episode)}")
    print(f"  execution level: {instruction_of(execution, args.episode)}")


def mixed2x(args: argparse.Namespace) -> None:
    """In the Mixed-2x dataset, episodes `i` and `i + 33,365` are the same recording with different instructions."""
    meta = LeRobotDatasetMetadata(repo_id_of(args.root, args.name), root=args.root)
    recordings = meta.total_episodes // 2  # 33,365, or fewer in a part of the dataset
    if not 0 <= args.episode < recordings:
        raise SystemExit(f"--episode must be between 0 and {recordings - 1}.")
    other = args.episode + recordings
    dataset = open_dataset(args.root, args.name, episodes=[args.episode, other])
    first_len = episode_range(dataset.meta, args.episode)
    second_len = episode_range(dataset.meta, other)
    length = first_len[1] - first_len[0]
    same = length == second_len[1] - second_len[0]
    if same:
        a, b = dataset[length // 2], dataset[length + length // 2]
        same = all(torch.equal(a[key], b[key]) for key in ("observation.state", "action", *CAMERAS))
    print(f"Episode {args.episode}:     {instruction_of(dataset.meta, args.episode)}")
    print(f"Episode {other}: {instruction_of(dataset.meta, other)}")
    print(f"Same robot data and camera frames at the middle of the recording: {same}")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Load the {DATASET_PREFIX} datasets with LeRobot")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, function, *options):
        command = commands.add_parser(name, help=function.__doc__)
        command.set_defaults(function=function)
        for option, settings in options:
            command.add_argument(option, **settings)
        return command

    source = [("--root", {"type": Path, "help": "local dataset folder"}),
              ("--name", {"choices": DATASET_NAMES, "help": "dataset name on the Hugging Face Hub"})]
    number = ("--episode", {"type": int, "default": 0})
    add("summary", summary, *source)
    add("episode", episode, *source, number)
    add("batch", batch, *source, number,
        ("--horizon", {"type": int, "default": 16}), ("--batch-size", {"type": int, "default": 4}),
        ("--workers", {"type": int, "default": 0}))
    add("views", views, *source, number, ("--out", {"type": Path, "default": Path("views.png")}))
    add("pair", pair, ("--goal-root", {"type": Path}), ("--execution-root", {"type": Path}), number)
    add("mixed2x", mixed2x, *source, number)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
