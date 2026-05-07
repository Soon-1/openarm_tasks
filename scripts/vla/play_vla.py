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

"""Script to play a trained VLA (Vision-Language-Action) model in Isaac Sim.

This script loads a trained SmolVLA model and deploys it in the Isaac Sim
simulation environment to control a robotic arm. It captures camera images
and robot state, feeds them to the VLA model, and executes the predicted actions.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Play a trained VLA model in Isaac Sim."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Place-Cube-OpenArm-Play-v0", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to VLA model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--video", action="store_true", default=False, help="Record video during playback.")
parser.add_argument("--video_length", type=int, default=500, help="Length of the recorded video (in steps).")
parser.add_argument("--instruction", type=str, default="place the block on the table", help="Language instruction for VLA model.")
parser.add_argument("--camera_name", type=str, default="camera_top", help="Name of the camera to use for observations.")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils.hydra import hydra_task_config

import openarm.tasks  


def load_vla_policy(checkpoint_path, device="cuda"):
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    
    print(f"[INFO] Loading VLA policy from: {checkpoint_path}")
    
    policy_class = get_policy_class("smolvla")
    policy = policy_class.from_pretrained(checkpoint_path)
    policy.to(device)
    policy.eval()
    policy.reset()
    
    preprocess, postprocess = make_pre_post_processors(policy.config, checkpoint_path)
    
    return policy, preprocess, postprocess


@hydra_task_config(args_cli.task, "rl_games_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed

    if args_cli.checkpoint is None:
        args_cli.checkpoint = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "outputs", "train", "smolvla_from_vlm_v7", "checkpoints", "last", "pretrained_model"
        )
        args_cli.checkpoint = os.path.abspath(args_cli.checkpoint)
    
    if not os.path.exists(args_cli.checkpoint):
        print(f"[ERROR] Checkpoint path does not exist: {args_cli.checkpoint}")
        print("[INFO] Looking for model in lerobot outputs...")
        alt_checkpoint = os.path.join("/home/admin/outputs", "train", "smolvla_from_vlm_v7", "checkpoints", "last", "pretrained_model")
        if os.path.exists(alt_checkpoint):
            args_cli.checkpoint = alt_checkpoint
            print(f"[INFO] Found model at: {args_cli.checkpoint}")
        else:
            print(f"[ERROR] Alternative path also does not exist: {alt_checkpoint}")
            return
    
    print(f"[INFO] Loading model from: {args_cli.checkpoint}")
    policy, preprocess, postprocess = load_vla_policy(args_cli.checkpoint, args_cli.device)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(os.path.dirname(args_cli.checkpoint), "videos"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording video during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    scene = env.unwrapped.scene if hasattr(env.unwrapped, "scene") else None
    has_camera = scene is not None and args_cli.camera_name in scene.keys()
    print(f"[INFO] Camera '{args_cli.camera_name}' available: {has_camera}")

    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    if isinstance(obs, dict):
        if "obs" in obs:
            obs = obs["obs"]
        elif "observation" in obs:
            obs = obs["observation"]

    timestep = 0
    episode_step = 0
    total_reward = 0.0

    print(f"[INFO] Starting VLA model playback with instruction: '{args_cli.instruction}'")
    print(f"[INFO] Running in real-time mode: {args_cli.real_time}")
    print(f"[INFO] Observation type: {type(obs)}")
    if isinstance(obs, dict):
        print(f"[INFO] Observation keys: {list(obs.keys())}")
        for k, v in obs.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={getattr(v, 'dtype', type(v))}")
            else:
                print(f"  {k}: type={type(v)}")

    while simulation_app.is_running():
        start_time = time.time()

        with torch.inference_mode():
            camera_data = None
            if has_camera:
                camera_data = scene[args_cli.camera_name].data
                rgb_images = camera_data.output["rgb"]

            if isinstance(obs, dict):
                if "policy" in obs:
                    obs_tensor = obs["policy"].float().to(args_cli.device)
                    if obs_tensor.shape[-1] > 32:
                        obs_tensor = obs_tensor[..., :32]
                elif "observation" in obs:
                    obs_tensor = torch.from_numpy(obs["observation"]).float().unsqueeze(0).to(args_cli.device)
                    if obs_tensor.shape[-1] > 32:
                        obs_tensor = obs_tensor[..., :32]
                else:
                    obs_np = np.concatenate([v.cpu().numpy() if hasattr(v, 'cpu') else v for v in obs.values()])
                    if obs_np.shape[-1] > 32:
                        obs_np = obs_np[..., :32]
                    obs_tensor = torch.from_numpy(obs_np).float().unsqueeze(0).to(args_cli.device)
            else:
                obs_np = obs if isinstance(obs, np.ndarray) else obs.cpu().numpy()
                if obs_np.shape[-1] > 32:
                    obs_np = obs_np[..., :32]
                obs_tensor = torch.from_numpy(obs_np).float().unsqueeze(0).to(args_cli.device)
            if has_camera:
                rgb_tensor = rgb_images[0].permute(2, 0, 1).float().unsqueeze(0) / 255.0
                rgb_tensor = rgb_tensor.to(args_cli.device)

            observation = {
                "observation.state": obs_tensor,
                "observation.instruction": args_cli.instruction,
                "task": args_cli.instruction,
            }
            
            if has_camera:
                observation["observation.images.camera1"] = rgb_tensor

            observation = preprocess(observation)
            action = policy.select_action(observation)
            action = postprocess(action)
            
            if isinstance(action, dict):
                action = action.get("action", action)
            if isinstance(action, torch.Tensor):
                action = action.cpu().numpy()
            if action.ndim == 2 and action.shape[0] == 1:
                action = action[0]
            if action.ndim == 1:
                action = action[np.newaxis, :]

            action = torch.from_numpy(action).float().to(args_cli.device)
            
            obs, reward, done, truncated, info = env.step(action)
            
            if isinstance(obs, tuple):
                obs = obs[0]
            if isinstance(obs, dict):
                if "obs" in obs:
                    obs = obs["obs"]
                elif "observation" in obs:
                    obs = obs["observation"]

            total_reward += float(reward)
            timestep += 1
            episode_step += 1

            if args_cli.video and timestep >= args_cli.video_length:
                break

            if done or truncated:
                print(f"[Episode Complete] Steps: {episode_step}, Reward: {total_reward:.2f}")
                obs = env.reset()
                if isinstance(obs, tuple):
                    obs = obs[0]
                if isinstance(obs, dict):
                    if "obs" in obs:
                        obs = obs["obs"]
                    elif "observation" in obs:
                        obs = obs["observation"]
                episode_step = 0
                total_reward = 0.0
                policy.reset()

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()