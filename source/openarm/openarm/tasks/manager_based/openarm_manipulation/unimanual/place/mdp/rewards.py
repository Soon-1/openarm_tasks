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

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for lifting the object above the minimal height."""
    object: RigidObject = env.scene[object_cfg.name]
    return torch.where(object.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # Target object position: (num_envs, 3)
    cube_pos_w = object.data.root_pos_w
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w[..., 0, :]
    # Distance of the end-effector to the object: (num_envs,)
    object_ee_distance = torch.norm(cube_pos_w - ee_w, dim=1)

    return 1 - torch.tanh(object_ee_distance / std)


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for tracking the goal pose using tanh-kernel."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    # compute the desired position in the world frame
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b
    )
    # distance of the end-effector to the object: (num_envs,)
    distance = torch.norm(des_pos_w - object.data.root_pos_w, dim=1)
    # rewarded if the object is lifted above the threshold
    return (object.data.root_pos_w[:, 2] > minimal_height) * (
        1 - torch.tanh(distance / std)
    )


def object_in_plate(
    env: ManagerBasedRLEnv,
    threshold: float,
    plate_cfg: SceneEntityCfg = SceneEntityCfg("plate"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for placing the object inside the plate."""
    plate: RigidObject = env.scene[plate_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    
    plate_pos = plate.data.root_pos_w
    object_pos = object.data.root_pos_w
    
    distance = torch.norm(object_pos - plate_pos, dim=1)
    
    in_plate = (distance < threshold) & (object_pos[:, 2] > plate_pos[:, 2]) & (object_pos[:, 2] < plate_pos[:, 2] + 0.05)
    
    return in_plate


def object_gripped(
    env: ManagerBasedRLEnv,
    threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent when the end effector is close to the object (simulating grip)."""
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    
    object_pos = object.data.root_pos_w
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]
    
    distance = torch.norm(object_pos - ee_pos, dim=1)
    
    return torch.where(distance < threshold, 1.0, 0.0)


def object_ee_horizontal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for horizontal alignment between ee and object using tanh-kernel."""
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    
    object_pos = object.data.root_pos_w
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]
    
    horizontal_distance = torch.norm(object_pos[:, :2] - ee_pos[:, :2], dim=1)
    
    return 1 - torch.tanh(horizontal_distance / std)


def object_plate_horizontal_distance(
    env: ManagerBasedRLEnv,
    threshold: float,
    plate_name: str = "plate",
    object_name: str = "object",
) -> torch.Tensor:
    """Reward the agent when the object is horizontally close to the plate."""
    plate: RigidObject = env.scene[plate_name]
    object: RigidObject = env.scene[object_name]
    
    plate_pos = plate.data.root_pos_w
    object_pos = object.data.root_pos_w
    
    # Only calculate horizontal distance
    horizontal_distance = torch.norm(object_pos[:, :2] - plate_pos[:, :2], dim=1)
    
    # Reward when horizontal distance is below threshold
    return torch.where(horizontal_distance < threshold, 1.0, 0.0)


def object_lift_height(
    env: ManagerBasedRLEnv,
    min_height: float,
    max_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """阶段3：密集奖励 - 抬起方块到一定高度，高度越高奖励越高"""
    object: RigidObject = env.scene[object_cfg.name]
    object_height = object.data.root_pos_w[:, 2]
    
    # 计算高度奖励：在min_height到max_height之间线性递增
    normalized_height = torch.clamp((object_height - min_height) / (max_height - min_height), 0.0, 1.0)
    
    return normalized_height
