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


"""Common functions that can be used to activate certain events for the place task.

The functions can be passed to the :class:`isaaclab.managers.EventTermCfg` object to enable
 the event introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def release_object_and_reset_arm(
    env: ManagerBasedRLEnv,
    plate_name: str = "plate",
    object_name: str = "object",
    robot_name: str = "robot",
    threshold: float = 0.1,
) -> torch.Tensor:
    """Event function to release object and reset arm when object is in plate.

    Args:
        env: The environment.
        plate_name: The name of the plate object. Defaults to "plate".
        object_name: The name of the object to release. Defaults to "object".
        robot_name: The name of the robot. Defaults to "robot".
        threshold: The threshold for object to be considered in plate. Defaults to 0.1.

    Returns:
        A tensor indicating which environments have triggered the event.
    """
    try:
        # Get entities
        plate: RigidObject = env.scene[plate_name]
        object: RigidObject = env.scene[object_name]
        robot: Articulation = env.scene[robot_name]
        
        # Check if object is in plate
        plate_pos = plate.data.root_pos_w
        object_pos = object.data.root_pos_w
        
        in_plate_distance = torch.norm(object_pos - plate_pos, dim=1)
        in_plate_height = (object_pos[:, 2] > plate_pos[:, 2]) & (object_pos[:, 2] < plate_pos[:, 2] + 0.1)
        object_in_plate = (in_plate_distance < threshold) & in_plate_height
        
        # If object is in plate, release gripper and reset arm
        if object_in_plate.any():
            # Release gripper (open fingers)
            # Assuming gripper joints are named "openarm_finger_joint.*"
            gripper_joints = [name for name in robot.joint_names if "finger" in name]
            if gripper_joints:
                # Set finger joints to open position
                for joint_name in gripper_joints:
                    try:
                        joint_idx = robot.joint_names.index(joint_name)
                        # Set to open position (adjust based on your robot's joint limits)
                        robot.set_joint_position_target(torch.tensor([0.044], device=robot.device), joint_ids=[joint_idx])
                    except Exception as e:
                        pass
            
            # Reset arm to initial position
            # Assuming arm joints are named "openarm_joint.*"
            arm_joints = [name for name in robot.joint_names if "joint" in name and "finger" not in name]
            if arm_joints:
                try:
                    # Set arm to initial position (adjust based on your robot's initial pose)
                    initial_positions = torch.zeros(len(arm_joints), device=robot.device)
                    joint_ids = [robot.joint_names.index(joint_name) for joint_name in arm_joints]
                    robot.set_joint_position_target(initial_positions, joint_ids=joint_ids)
                except Exception as e:
                    pass
        
        return object_in_plate
    except Exception as e:
        # Return empty tensor if any error occurs
        return torch.tensor([False], device=env.device)
