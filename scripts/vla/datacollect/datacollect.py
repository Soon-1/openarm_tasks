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

"""Script to collect expert demonstration data from a trained RL agent for VLA training.

This script replays a trained RL model and collects:
- observation.state: robot joint positions and gripper state (8D)
- observation.images: camera images from the environment
- action: actions output by the RL model (8D)

The data is saved in numpy format for later conversion to LeRobot Dataset v3.0 format.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Collect demonstration data from a trained RL agent for VLA training."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rl_games_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help="Output directory for collected data. Defaults to datasets/<task_name>.",
)
parser.add_argument(
    "--num_episodes",
    type=int,
    default=50,
    help="Number of episodes to collect.",
)
parser.add_argument(
    "--max_steps_per_episode",
    type=int,
    default=500,
    help="Maximum number of steps per episode.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--record_images", action="store_true", default=True, help="Whether to record camera images.")
parser.add_argument("--camera_name", type=str, default="camera_top", help="Name of the camera to record.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import math
from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import openarm.tasks


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.seed == -1:
        args_cli.seed = np.random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    env_cfg.seed = agent_cfg["params"]["seed"]

    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rl_games", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    env_cfg.log_dir = log_dir

    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    env = gym.make(args_cli.task, cfg=env_cfg)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")

    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    runner = Runner()
    runner.load(agent_cfg)
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    output_dir = args_cli.output_dir
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "datasets", train_task_name)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    env.unwrapped.reset()

    num_episodes = args_cli.num_episodes
    max_steps = args_cli.max_steps_per_episode
    num_envs = env.unwrapped.num_envs

    total_steps = 0
    episode_count = 0

    observations_list = []
    actions_list = []
    images_list = []
    episode_starts = []
    episode_ends = []

    print(f"[INFO] Starting data collection: {num_episodes} episodes, {max_steps} max steps per episode")
    print(f"[INFO] Number of parallel environments: {num_envs}")
    print(f"[INFO] Recording images: {args_cli.record_images}")

    episode_buffer_obs = [[] for _ in range(num_envs)]
    episode_buffer_actions = [[] for _ in range(num_envs)]
    episode_buffer_images = [[] for _ in range(num_envs)]
    episode_buffer_dones = [[] for _ in range(num_envs)]

    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    timestep = 0
    episode_step = 0

    _ = agent.get_batch_size(obs, 1)
    if agent.is_rnn:
        agent.init_rnn()

    scene = env.unwrapped.scene if hasattr(env.unwrapped, "scene") else None
    has_camera = scene is not None and args_cli.camera_name in scene.keys()
    print(f"[INFO] Camera '{args_cli.camera_name}' available: {has_camera}")

    while simulation_app.is_running() and episode_count < num_episodes:
        start_time = time.time()

        with torch.inference_mode():
            obs = agent.obs_to_torch(obs)
            actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)
            obs, _, dones, _ = env.step(actions)

            if isinstance(obs, dict):
                obs_dict = obs
                obs = obs["obs"]
            else:
                obs_dict = {"obs": obs}

            if args_cli.record_images and has_camera:
                camera_data = scene[args_cli.camera_name].data
                rgb_images = camera_data.output["rgb"]

            for env_id in range(num_envs):
                episode_buffer_obs[env_id].append(obs[env_id].cpu().numpy() if hasattr(obs, 'cpu') else obs[env_id])
                episode_buffer_actions[env_id].append(actions[env_id].cpu().numpy())
                if args_cli.record_images and has_camera:
                    episode_buffer_images[env_id].append(rgb_images[env_id].cpu().numpy())
                episode_buffer_dones[env_id].append(dones[env_id])

            timestep += 1
            episode_step += 1

            done_indices = torch.where(dones)[0]
            for env_id in done_indices.tolist():
                obs_list = episode_buffer_obs[env_id]
                act_list = episode_buffer_actions[env_id]
                img_list = episode_buffer_images[env_id]

                if len(obs_list) > 0:
                    observations_list.append(np.array(obs_list, dtype=np.float32))
                    actions_list.append(np.array(act_list, dtype=np.float32))
                    if args_cli.record_images and len(img_list) > 0:
                        images_list.append(np.array(img_list, dtype=np.uint8))
                    episode_starts.append(total_steps)
                    episode_ends.append(total_steps + len(obs_list))
                    total_steps += len(obs_list)

                    print(f"[Episode {episode_count}] Length: {len(obs_list)}")
                    episode_count += 1

                episode_buffer_obs[env_id] = []
                episode_buffer_actions[env_id] = []
                episode_buffer_images[env_id] = []
                episode_buffer_dones[env_id] = []

                if episode_count >= num_episodes:
                    break

            if episode_step >= max_steps:
                for env_id in range(num_envs):
                    if len(episode_buffer_obs[env_id]) > 0:
                        obs_list = episode_buffer_obs[env_id]
                        act_list = episode_buffer_actions[env_id]
                        img_list = episode_buffer_images[env_id]

                        observations_list.append(np.array(obs_list, dtype=np.float32))
                        actions_list.append(np.array(act_list, dtype=np.float32))
                        if args_cli.record_images and len(img_list) > 0:
                            images_list.append(np.array(img_list, dtype=np.uint8))
                        episode_starts.append(total_steps)
                        episode_ends.append(total_steps + len(obs_list))
                        total_steps += len(obs_list)

                        print(f"[Episode {episode_count}] Length: {len(obs_list)} (max steps reached)")
                        episode_count += 1

                episode_buffer_obs = [[] for _ in range(num_envs)]
                episode_buffer_actions = [[] for _ in range(num_envs)]
                episode_buffer_images = [[] for _ in range(num_envs)]
                episode_buffer_dones = [[] for _ in range(num_envs)]
                obs = env.reset()
                if isinstance(obs, dict):
                    obs = obs["obs"]
                episode_step = 0

                if agent.is_rnn:
                    agent.init_rnn()

        sleep_time = env.unwrapped.step_dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    print(f"\n[INFO] Data collection complete!")
    print(f"[INFO] Total episodes collected: {len(observations_list)}")
    print(f"[INFO] Total steps: {total_steps}")

    observations_arr = np.concatenate(observations_list, axis=0) if observations_list else np.array([])
    actions_arr = np.concatenate(actions_list, axis=0) if actions_list else np.array([])

    np.save(os.path.join(output_dir, "observations.npy"), observations_arr)
    np.save(os.path.join(output_dir, "actions.npy"), actions_arr)
    np.save(os.path.join(output_dir, "episode_starts.npy"), np.array(episode_starts, dtype=np.int64))
    np.save(os.path.join(output_dir, "episode_ends.npy"), np.array(episode_ends, dtype=np.int64))

    if args_cli.record_images and len(images_list) > 0:
        images_arr = np.concatenate(images_list, axis=0) if images_list else np.array([])
        np.save(os.path.join(output_dir, "images.npy"), images_arr)
        print(f"[INFO] Saved images.npy: {images_arr.shape}")

    metadata = {
        "num_episodes": len(observations_list),
        "total_steps": total_steps,
        "num_envs": num_envs,
        "observation_dim": observations_arr.shape[1] if len(observations_arr) > 0 else 0,
        "action_dim": actions_arr.shape[1] if len(actions_arr) > 0 else 0,
        "record_images": args_cli.record_images,
        "camera_name": args_cli.camera_name if args_cli.record_images else None,
        "task_name": train_task_name,
        "checkpoint": resume_path,
    }
    import json
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[INFO] Data saved to: {output_dir}")
    print(f"  - observations.npy: {observations_arr.shape}")
    print(f"  - actions.npy: {actions_arr.shape}")
    print(f"  - episode_starts.npy: {len(episode_starts)} episodes")
    print(f"  - episode_ends.npy: {len(episode_ends)} episodes")
    if args_cli.record_images:
        print(f"  - images.npy: {images_arr.shape if 'images_arr' in dir() else 'not saved'}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()