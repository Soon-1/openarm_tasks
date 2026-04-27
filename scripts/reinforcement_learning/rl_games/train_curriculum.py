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

"""Script to train RL agent with RL-Games with Curriculum Learning Phase Tracking."""

import argparse
import sys
import os
import time
from datetime import datetime
from distutils.util import strtobool

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train an RL agent with RL-Games with Curriculum Learning.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent", type=str, default="rl_games_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--sigma", type=str, default=None, help="The policy's initial standard deviation.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--wandb-project-name", type=str, default=None, help="the wandb's project name")
parser.add_argument("--wandb-entity", type=str, default=None, help="the entity (team) of wandb's project")
parser.add_argument("--wandb-name", type=str, default=None, help="the name of wandb's run")
parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True, help="if toggled, this experiment will be tracked with Weights and Biases")
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument("--save_frequency", type=int, default=50, help="Frequency of saving checkpoints (in epochs).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import math
import random
import torch
import omni
from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import IsaacAlgoObserver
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
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rl_games import MultiObserver, PbtAlgoObserver, RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import openarm.tasks  # noqa: F401

# Curriculum Learning Phase Configuration
CURRICULUM_PHASES = [
    {"name": "Phase 1: Reaching (末端定位)", "start_step": 0, "end_step": 10000, "key_reward": "reaching_object"},
    {"name": "Phase 2: Gripping (抓取)", "start_step": 10001, "end_step": 25000, "key_reward": "object_gripped"},
    {"name": "Phase 3: Lifting (提升)", "start_step": 25001, "end_step": 40000, "key_reward": "lifting_object"},
    {"name": "Phase 4: Moving to Plate (移动到盘子)", "start_step": 40001, "end_step": 60000, "key_reward": "object_plate_horizontal_distance"},
    {"name": "Phase 5: Placing (放置)", "start_step": 60001, "end_step": 85000, "key_reward": "object_goal_tracking"},
    {"name": "Phase 6: Full Task (完整任务)", "start_step": 85001, "end_step": 150000, "key_reward": "object_in_plate"},
]


class CurriculumPhaseTracker:
    """Track curriculum learning phases and save checkpoints at phase transitions."""

    def __init__(self, env, runner, log_dir):
        self.env = env
        self.runner = runner
        self.log_dir = log_dir
        self.current_phase = 0
        self.phase_rewards = []
        self.phase_start_step = 0
        self.phase_saved = {i: False for i in range(len(CURRICULUM_PHASES))}
        self.last_print_step = 0
        self.print_interval = 500  # Print every 500 steps

        print(f"\n{'='*80}")
        print(f"课程学习阶段跟踪器已初始化")
        print(f"{'='*80}")
        for i, phase in enumerate(CURRICULUM_PHASES):
            print(f"  阶段 {i+1}: {phase['name']}")
            print(f"           步数范围: {phase['start_step']} - {phase['end_step']}")
            print(f"           关键奖励: {phase['key_reward']}")
        print(f"{'='*80}\n")

    def get_current_phase(self, step_counter):
        """Determine current phase based on step counter."""
        for i, phase in enumerate(CURRICULUM_PHASES):
            if phase["start_step"] <= step_counter <= phase["end_step"]:
                return i
        return len(CURRICULUM_PHASES) - 1

    def get_phase_info(self, step_counter):
        """Get detailed phase information."""
        current_phase = self.get_current_phase(step_counter)
        phase = CURRICULUM_PHASES[current_phase]
        progress = (step_counter - phase["start_step"]) / max(1, phase["end_step"] - phase["start_step"])
        return {
            "phase_num": current_phase,
            "phase_name": phase["name"],
            "progress": min(progress, 1.0),
            "step_counter": step_counter,
            "start_step": phase["start_step"],
            "end_step": phase["end_step"],
            "key_reward": phase["key_reward"]
        }

    def save_phase_checkpoint(self, phase_num, step_counter, reward):
        """Save a checkpoint for the current phase."""
        if self.phase_saved.get(phase_num, False):
            return

        checkpoint_dir = os.path.join(self.log_dir, "phase_checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, f"phase_{phase_num+1}_step_{step_counter}_reward_{reward:.2f}.pth")

        try:
            agent = self.runner.algorithms.get("default")
            if agent and hasattr(agent, 'model'):
                torch.save({
                    'state_dict': agent.model.state_dict(),
                    'step_counter': step_counter,
                    'phase': phase_num,
                    'reward': reward,
                }, checkpoint_path)
                self.phase_saved[phase_num] = True
                print(f"\n{'#'*80}")
                print(f"# [阶段保存] 已保存阶段 {phase_num+1} 检查点")
                print(f"# 路径: {checkpoint_path}")
                print(f"# 步数: {step_counter}, 奖励: {reward:.4f}")
                print(f"{'#'*80}\n")
        except Exception as e:
            print(f"[警告] 保存阶段检查点失败: {e}")

    def update(self, step_counter, mean_reward, std_reward):
        """Update tracker and check for phase transitions."""
        info = self.get_phase_info(step_counter)
        current_phase = info["phase_num"]

        # Print periodic updates
        if step_counter - self.last_print_step >= self.print_interval:
            self.last_print_step = step_counter
            print(f"\n[课程学习] 步数: {step_counter} | 阶段: {current_phase+1}/6 | "
                  f"进度: {info['progress']*100:.1f}% | 平均奖励: {mean_reward:.4f} ± {std_reward:.4f}")

        # Check if we should save a phase checkpoint
        if current_phase < len(CURRICULUM_PHASES) - 1:
            phase = CURRICULUM_PHASES[current_phase]
            # Save if we're near the end of the phase and reward is good
            if info['progress'] > 0.8 and mean_reward > 15.0:
                self.save_phase_checkpoint(current_phase, step_counter, mean_reward)
        elif info['progress'] > 0.8 and mean_reward > 20.0:
            # Save final phase checkpoint
            self.save_phase_checkpoint(current_phase, step_counter, mean_reward)

        return info


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Train with RL-Games agent with Curriculum Learning phase tracking."""
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    agent_cfg["params"]["config"]["max_epochs"] = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg["params"]["config"]["max_epochs"]
    )
    if args_cli.checkpoint is not None:
        resume_path = retrieve_file_path(args_cli.checkpoint)
        agent_cfg["params"]["load_checkpoint"] = True
        agent_cfg["params"]["load_path"] = resume_path
        print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")
    train_sigma = float(args_cli.sigma) if args_cli.sigma is not None else None

    if args_cli.distributed:
        agent_cfg["params"]["seed"] += app_launcher.global_rank
        agent_cfg["params"]["config"]["device"] = f"cuda:{app_launcher.local_rank}"
        agent_cfg["params"]["config"]["device_name"] = f"cuda:{app_launcher.local_rank}"
        agent_cfg["params"]["config"]["multi_gpu"] = True
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"

    env_cfg.seed = agent_cfg["params"]["seed"]

    config_name = agent_cfg["params"]["config"]["name"]
    log_root_path = os.path.join("logs", "rl_games", config_name)
    if "pbt" in agent_cfg:
        if agent_cfg["pbt"]["directory"] == ".":
            log_root_path = os.path.abspath(log_root_path)
        else:
            log_root_path = os.path.join(agent_cfg["pbt"]["directory"], log_root_path)

    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    log_dir = agent_cfg["params"]["config"].get("full_experiment_name", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    agent_cfg["params"]["config"]["train_dir"] = log_root_path
    agent_cfg["params"]["config"]["full_experiment_name"] = log_dir
    wandb_project = config_name if args_cli.wandb_project_name is None else args_cli.wandb_project_name
    experiment_name = log_dir if args_cli.wandb_name is None else args_cli.wandb_name

    full_log_dir = os.path.join(log_root_path, log_dir)
    dump_yaml(os.path.join(full_log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(full_log_dir, "params", "agent.yaml"), agent_cfg)

    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        omni.log.warn("IO descriptors are only supported for manager based RL environments.")

    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_root_path, log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs

    if "pbt" in agent_cfg and agent_cfg["pbt"]["enabled"]:
        observers = MultiObserver([IsaacAlgoObserver(), PbtAlgoObserver(agent_cfg, args_cli)])
        runner = Runner(observers)
    else:
        runner = Runner(IsaacAlgoObserver())

    runner.load(agent_cfg)

    # Initialize Curriculum Learning Phase Tracker
    step_counter = 0
    phase_tracker = CurriculumPhaseTracker(env, runner, full_log_dir)

    runner.reset()

    global_rank = int(os.getenv("RANK", "0"))
    if args_cli.track and global_rank == 0:
        if args_cli.wandb_entity is None:
            raise ValueError("Weights and Biases entity must be specified for tracking.")
        import wandb
        wandb.init(
            project=wandb_project,
            entity=args_cli.wandb_entity,
            name=experiment_name,
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )
        if not wandb.run.resumed:
            wandb.config.update({"env_cfg": env_cfg.to_dict()})
            wandb.config.update({"agent_cfg": agent_cfg})

    if args_cli.checkpoint is not None:
        runner.run({"train": True, "play": False, "sigma": train_sigma, "checkpoint": resume_path})
    else:
        runner.run({"train": True, "play": False, "sigma": train_sigma})

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
