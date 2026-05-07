# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to convert collected numpy data to LeRobot Dataset v3.0 format.

This script converts data collected by datacollect.py into the LeRobot Dataset v3.0 format,
which is suitable for training VLA models like SmolVLA.

Usage:
    python convert_to_lerobot.py \
        --input_dir datasets/Isaac-Place-Cube-OpenArm-v0 \
        --output_dir datasets/lerobot/openarm_place \
        --repo_id your_username/openarm_place
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features, FeatureType


ROBOT_TYPE = "openarm_follower"
FPS = 30

STATE_DIM = 8
ACTION_DIM = 8

STATE_NAMES = [
    "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7", "gripper"
]

ACTION_NAMES = [
    "arm_joint_1", "arm_joint_2", "arm_joint_3", "arm_joint_4", "arm_joint_5", "arm_joint_6", "arm_joint_7", "gripper"
]

TASK_DESCRIPTION = "Place the cube into the plate."
CAMERA_NAME = "camera1"


def create_dataset_features():
    action_features = {
        f"action.{name}": {"dtype": "float32", "shape": (1,), "names": None, "type": FeatureType.ACTION}
        for name in ACTION_NAMES
    }

    obs_features = {
        f"observation.state.{name}": {"dtype": "float32", "shape": (1,), "names": None, "type": FeatureType.STATE}
        for name in STATE_NAMES
    }
    
    obs_flat_features = {
        "observation.state": {"dtype": "float32", "shape": (8,), "names": None, "type": FeatureType.STATE}
    }
    
    action_flat_features = {
        "action": {"dtype": "float32", "shape": (8,), "names": None, "type": FeatureType.ACTION}
    }

    camera_features = {
        f"observation.images.{CAMERA_NAME}": {
            "dtype": "image",
            "shape": (3, 512, 512),
            "names": ["channel", "height", "width"],
            "type": FeatureType.VISUAL,
        }
    }

    combined_features = {
        "is_first": {"dtype": "bool", "shape": (1,), "names": None},
        "is_last": {"dtype": "bool", "shape": (1,), "names": None},
        "is_terminal": {"dtype": "bool", "shape": (1,), "names": None},
        "language_instruction": {"dtype": "string", "shape": (1,), "names": None, "type": FeatureType.LANGUAGE},
    }

    combined_features.update(action_features)
    combined_features.update(obs_features)
    combined_features.update(obs_flat_features)
    combined_features.update(action_flat_features)
    combined_features.update(camera_features)

    return combined_features


def load_raw_data(input_dir):
    observations = np.load(os.path.join(input_dir, "observations.npy"))
    actions = np.load(os.path.join(input_dir, "actions.npy"))
    episode_starts = np.load(os.path.join(input_dir, "episode_starts.npy"))
    episode_ends = np.load(os.path.join(input_dir, "episode_ends.npy"))
    
    rewards_path = os.path.join(input_dir, "episode_rewards.npy")
    if os.path.exists(rewards_path):
        episode_rewards = np.load(rewards_path)
    else:
        episode_rewards = None

    metadata_path = os.path.join(input_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    images_path = os.path.join(input_dir, "images.npy")
    images = np.load(images_path) if os.path.exists(images_path) else None

    return {
        "observations": observations,
        "actions": actions,
        "episode_starts": episode_starts,
        "episode_ends": episode_ends,
        "episode_rewards": episode_rewards,
        "metadata": metadata,
        "images": images,
    }


def extract_state_and_action(data):
    obs = data["observations"]
    act = data["actions"]

    state = obs[:, :STATE_DIM]

    action = act[:, :ACTION_DIM]

    return state, action


def convert_to_lerobot_format(input_dir, output_dir, repo_id, include_images=True):
    print(f"[INFO] Loading data from: {input_dir}")
    raw_data = load_raw_data(input_dir)

    observations = raw_data["observations"]
    actions = raw_data["actions"]
    episode_starts = raw_data["episode_starts"]
    episode_ends = raw_data["episode_ends"]
    images = raw_data["images"]

    num_episodes = len(episode_starts)
    print(f"[INFO] Found {num_episodes} episodes")

    state, action = extract_state_and_action(raw_data)
    print(f"[INFO] State shape: {state.shape}, Action shape: {action.shape}")
    print(f"[INFO] Images available: {images is not None}")

    features = create_dataset_features()

    print(f"[INFO] Creating LeRobot dataset at: {output_dir}")
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        features=features,
        robot_type=ROBOT_TYPE,
        use_videos=False,
        image_writer_threads=4,
    )

    global_frame_index = 0

    for ep_idx in range(num_episodes):
        ep_start = episode_starts[ep_idx]
        ep_end = episode_ends[ep_idx]

        ep_length = ep_end - ep_start
        print(f"[INFO] Processing episode {ep_idx}: frames {ep_start} to {ep_end} (length={ep_length})")

        for frame_offset in range(ep_length):
            frame_idx = ep_start + frame_offset

            frame_data = {}

            frame_data["is_first"] = np.array([frame_offset == 0], dtype=bool)
            frame_data["is_last"] = np.array([frame_offset == ep_length - 1], dtype=bool)
            frame_data["is_terminal"] = np.array([frame_offset == ep_length - 1], dtype=bool)
            frame_data["task"] = TASK_DESCRIPTION
            frame_data["language_instruction"] = TASK_DESCRIPTION

            for i, name in enumerate(STATE_NAMES):
                frame_data[f"observation.state.{name}"] = np.array([state[frame_idx, i]], dtype=np.float32)
            
            frame_data["observation.state"] = state[frame_idx].astype(np.float32)

            for i, name in enumerate(ACTION_NAMES):
                frame_data[f"action.{name}"] = np.array([action[frame_idx, i]], dtype=np.float32)
            
            frame_data["action"] = action[frame_idx].astype(np.float32)

            if include_images and images is not None:
                img = images[frame_idx]
                if img.ndim == 3 and img.shape[-1] == 3:
                    img_array = img.transpose(2, 0, 1)
                    frame_data[f"observation.images.{CAMERA_NAME}"] = img_array

            dataset.add_frame(frame_data)
            global_frame_index += 1

        dataset.save_episode()

    dataset.finalize()

    stats = {}
    for key in features.keys():
        if key not in ["timestamp", "frame_index", "episode_index", "task_index",
                       "is_first", "is_last", "is_terminal", "language_instruction"]:
            if "observation.images." in key:
                continue
            data_for_key = []
            for ep_idx in range(num_episodes):
                ep_start = episode_starts[ep_idx]
                ep_end = episode_ends[ep_idx]
                if "observation.state" == key:
                    data_for_key.append(state[ep_start:ep_end])
                elif "observation.state." in key:
                    data_for_key.append(state[ep_start:ep_end, STATE_NAMES.index(key.replace("observation.state.", ""))])
                elif key == "action":
                    data_for_key.append(action[ep_start:ep_end])
                elif "action." in key:
                    data_for_key.append(action[ep_start:ep_end, ACTION_NAMES.index(key.replace("action.", ""))])

            if data_for_key:
                combined = np.concatenate(data_for_key)
                stats[key] = {
                    "mean": float(np.mean(combined)),
                    "std": float(np.std(combined)) + 1e-8,
                    "min": float(np.min(combined)),
                    "max": float(np.max(combined)),
                }
    
    for key in features.keys():
        if "observation.images." in key and key not in stats:
            stats[key] = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
            }

    if stats:
        stats_path = os.path.join(dataset.root, "meta", "stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

    print(f"\n[INFO] Conversion complete!")
    print(f"[INFO] Dataset saved to: {output_dir}")
    print(f"[INFO] Total frames: {global_frame_index}")
    print(f"[INFO] Total episodes: {num_episodes}")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Convert collected data to LeRobot Dataset v3.0 format.")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing observations.npy, actions.npy, etc.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for the LeRobot dataset.",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Hugging Face repository ID (e.g., username/dataset_name).",
    )
    parser.add_argument(
        "--no_images",
        action="store_true",
        help="Skip image conversion.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    convert_to_lerobot_format(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        include_images=not args.no_images,
    )


if __name__ == "__main__":
    main()