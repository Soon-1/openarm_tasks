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


from dataclasses import MISSING

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
    DeformableObjectCfg,
    RigidObjectCfg,
)
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from . import mdp

import math


##
# Scene definition
##


@configclass
class ObjectTableSceneCfg(InteractiveSceneCfg):
    """Configuration for the place scene with a robot, object and plate.
    This is the abstract base implementation, the exact scene is defined in the derived classes
    which need to set the target object, robot and end-effector frames
    """

    robot: ArticulationCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING
    object: RigidObjectCfg | DeformableObjectCfg = MISSING
    plate: RigidObjectCfg = MISSING

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[0.5, 0, 0], rot=[0.707, 0, 0, 0.707]
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        ),
    )

    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

    camera_top: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/camera_top",
        update_period=0.0,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        width=512,
        height=512,
        offset=CameraCfg.OffsetCfg(
            pos=(0.5, 0.0, 1.5),
            rot=(0.707, 0, 0.707, 0),
            convention="world",
        ),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.35),  # 盘子X范围
            pos_y=(-0.2, -0.1),    # 盘子Y范围
            pos_z=(0.15, 0.2),     # 盘子正上方Z位置
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    arm_action: (
        mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg
    ) = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=["openarm_joint.*", "openarm_finger_joint.*"]
                )
            },
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=["openarm_joint.*", "openarm_finger_joint.*"]
                )
            },
        )
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        target_object_position = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "object_pose"}
        )
        plate_position = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            params={"object_cfg": SceneEntityCfg("plate")}
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # 阶段一：移动到盘子正上方
    reaching_object = RewTerm(
        func=mdp.object_ee_distance, params={"std": 0.1}, weight=1.1
    )

    lifting_object = RewTerm(
        func=mdp.object_is_lifted, params={"minimal_height": 0.04}, weight=15.0
    )

    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.3, "minimal_height": 0.04, "command_name": "object_pose"},
        weight=16.0,
    )

    # 阶段二：放置到盘子
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.05, "minimal_height": 0.04, "command_name": "object_pose"},
        weight=5.0,
    )
    
    object_in_plate = RewTerm(
        func=mdp.object_in_plate, params={"threshold": 0.1}, weight=30.0
    )

    # 动作惩罚
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)

    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["openarm_joint.*", "openarm_finger_joint.*"]
            )
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    
    object_placed = DoneTerm(
        func=mdp.object_in_plate,
        params={"threshold": 0.1},
    )


# Curriculum Learning Phase Tracker with Performance-based Transition
_CURRICULUM_PHASES = [
    {"Name": "Phase 1: Move to Plate (移动到盘子)", "key_reward": "object_goal_tracking", "threshold": 0.8},
    {"Name": "Phase 2: Place in Plate (放置到盘子)", "key_reward": "object_in_plate", "threshold": 0.6},
]


class curriculum_phase_tracker(ManagerTermBase):
    """Curriculum that tracks and prints detailed phase information during training with step-based transitions."""

    def __init__(self, cfg: CurrTerm, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._env = env
        self._current_phase = 0
        self._phase_rewards = []
        self._phase_successes = {i: [] for i in range(len(_CURRICULUM_PHASES))}
        self._last_print_step = -1
        self._print_interval = 1000  # Print every 1000 steps
        self._phase_transition_steps = [10000, 1000000]  # Phase 1: 0-10000, Phase 2: 10001+        
        self._initialized = False
        self._phase_saved = {i: False for i in range(len(_CURRICULUM_PHASES))}

    def _check_phase_success(self) -> dict:
        """Check success status for each phase."""
        from isaaclab.assets import RigidObject
        
        try:
            object: RigidObject = self._env.scene["object"]
            plate: RigidObject = self._env.scene["plate"]
            ee_frame = self._env.scene["ee_frame"]
            
            object_pos = object.data.root_pos_w
            plate_pos = plate.data.root_pos_w
            ee_pos = ee_frame.data.target_pos_w[..., 0, :]
            
            # Phase 1: Move to plate above
            target_pos = self._env.command_manager.get_command("object_pose")
            goal_distance = torch.norm(object_pos - target_pos, dim=1)
            phase1_success = goal_distance < 0.1
            
            # Phase 2: Object in plate
            in_plate_distance = torch.norm(object_pos - plate_pos, dim=1)
            in_plate_height = (object_pos[:, 2] > plate_pos[:, 2]) & (object_pos[:, 2] < plate_pos[:, 2] + 0.1)
            phase2_success = (in_plate_distance < 0.1) & in_plate_height
            
            return {
                "phase1_success": phase1_success,
                "phase2_success": phase2_success,
            }
        except Exception as e:
            return {}

    def __call__(self, env: ManagerBasedRLEnv, env_ids: list = None) -> dict:
        step_counter = self._env.common_step_counter

        # Check for phase transition based on steps
        if step_counter >= self._phase_transition_steps[0] and self._current_phase == 0:
            self._current_phase = 1
            print(f"\n{'#'*80}")
            print(f"# 步数达标！进入阶段 {self._current_phase+1}")
            print(f"# 阶段名称: {_CURRICULUM_PHASES[self._current_phase]['Name']}")
            print(f"# 当前步数: {step_counter}")
            print(f"{'#'*80}\n")

        # Print phase header when phase changes
        if not self._initialized:
            self._initialized = True
            print(f"\n{'#'*80}")
            print(f"# 开始阶段 {self._current_phase+1}: {_CURRICULUM_PHASES[self._current_phase]['Name']}")
            print(f"# 步数范围: {0 if self._current_phase == 0 else self._phase_transition_steps[0]+1} - {self._phase_transition_steps[1] if self._current_phase == 0 else 'end'}")
            print(f"# 开始步数: {step_counter}")
            print(f"{'#'*80}\n")

        # Print periodic updates
        if step_counter - self._last_print_step >= self._print_interval:
            self._last_print_step = step_counter

            # Get phase info
            if self._current_phase < len(_CURRICULUM_PHASES):
                phase_info_inner = _CURRICULUM_PHASES[self._current_phase]
                phase_info_str = f"阶段 {self._current_phase+1}/2 | 关键奖励: {phase_info_inner['key_reward']}"
            else:
                phase_info_str = "阶段 2/2 (完整任务)"

            print(f"[课程学习] {phase_info_str} | 步数: {step_counter}")

        return {"phase": self._current_phase, "step": step_counter}


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # 阶段跟踪器
    phase_tracker = CurrTerm(
        func=curriculum_phase_tracker,
        params={},
    )

    # 阶段1：移动到盘子正上方 - 惩罚调整（与lift任务一致）
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000},
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1e-1, "num_steps": 10000},
    )
    
    phase1_goal_tracking = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "object_goal_tracking", "weight": 16.0, "num_steps": 1000000},
    )
    phase1_lifting = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "lifting_object", "weight": 15.0, "num_steps": 1000000},
    )
    phase1_reaching = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "reaching_object", "weight": 1.1, "num_steps": 1000000},
    )

    # 阶段2：放置到盘子 - 固定惩罚
    phase2_in_plate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "object_in_plate", "weight": 30.0, "num_steps": 1000000},
    )
    phase2_fine_grained = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "object_goal_tracking_fine_grained", "weight": 5.0, "num_steps": 1000000},
    )


##
# Environment configuration
##


@configclass
class PlaceEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the placing environment."""

    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 2
        self.episode_length_s = 5.0
        self.sim.dt = 0.01  # 100Hz
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 300000
        self.sim.physx.friction_correlation_distance = 0.00625
