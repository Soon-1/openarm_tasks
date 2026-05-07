#!/usr/bin/env python3
"""IsaacLab Environment ROS2 Node.

This node wraps IsaacLab/OpenArm simulation environment and exposes
observations and actions via ROS2 topics.

Published Topics:
    - /vla/camera/image_raw (sensor_msgs/Image): Camera image
    - /vla/joint_states (sensor_msgs/JointState): Joint positions and velocities
    - /vla/observation (vla_interfaces/Observation): Complete observation
    - /vla/env_info (std_msgs/String): Environment status info

Subscribed Topics:
    - /vla/action (vla_interfaces/Action): Action to execute

Services:
    - /vla/reset (std_srvs/Trigger): Reset environment
    - /vla/set_language_instruction (vla_interfaces/SetLanguage): Set task instruction

Parameters:
    - task (str): Task name, e.g., "OpenArm-Place-v0"
    - camera_name (str): Camera sensor name in IsaacLab
    - num_envs (int): Number of parallel environments
    - publish_rate (float): Observation publish rate in Hz
    - headless (bool): Run in headless mode
"""

import argparse
import sys
import threading
from typing import Optional

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String, Float32MultiArray, MultiArrayDimension
from std_srvs.srv import Trigger
from cv_bridge import CvBridge

# IsaacLab imports
from isaaclab.app import AppLauncher
import gymnasium as gym

from vla_ros.interfaces import Observation, Action


class IsaacLabEnvNode(Node):
    """IsaacLab Environment ROS2 Node."""

    def __init__(self, env=None, env_cfg=None):
        super().__init__('isaaclab_env_node')

        # Parameters
        self.declare_parameter('task', 'OpenArm-Place-v0')
        self.declare_parameter('camera_name', 'camera_top')
        self.declare_parameter('num_envs', 1)
        self.declare_parameter('publish_rate', 30.0)
        self.declare_parameter('headless', False)
        self.declare_parameter('use_sim_time', True)

        self.task = self.get_parameter('task').value
        self.camera_name = self.get_parameter('camera_name').value
        self.num_envs = self.get_parameter('num_envs').value
        self.publish_rate = self.get_parameter('publish_rate').value
        self.headless = self.get_parameter('headless').value

        # CV Bridge
        self.bridge = CvBridge()

        # QoS profile for real-time data
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        # Publishers
        self.image_pub = self.create_publisher(Image, '/vla/camera/image_raw', qos_profile)
        self.joint_state_pub = self.create_publisher(JointState, '/vla/joint_states', 10)
        self.obs_pub = self.create_publisher(Float32MultiArray, '/vla/observation/state', qos_profile)
        self.info_pub = self.create_publisher(String, '/vla/env_info', 10)

        # Subscribers
        self.action_sub = self.create_subscription(
            Float32MultiArray,
            '/vla/action',
            self.action_callback,
            qos_profile
        )

        # Services
        self.reset_srv = self.create_service(Trigger, '/vla/reset', self.reset_callback)

        # Timer for publishing observations
        self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_observation)

        # Environment (can be passed from outside or created here)
        self.env = env
        self.env_cfg = env_cfg
        self.current_obs = None
        self.pending_action = None
        self.action_lock = threading.Lock()
        self.language_instruction = "将方块放到盘子上"

        # Initialize environment if not provided
        if self.env is None:
            self._init_environment()
        else:
            self.current_obs = self.env.reset()

        self.get_logger().info(f'IsaacLabEnvNode initialized: task={self.task}, '
                              f'camera={self.camera_name}, rate={self.publish_rate}Hz')

    def _init_environment(self):
        """Initialize IsaacLab environment."""
        self.get_logger().info(f'Initializing environment: {self.task}')

        # Import here to avoid early IsaacLab initialization
        from isaaclab_tasks.utils.hydra import hydra_task_config
        from isaaclab.envs import ManagerBasedRLEnvCfg, DirectRLEnvCfg
        from isaaclab_tasks import isaaclab_tasks  # noqa: F401
        import openarm.tasks  # noqa: F401

        # Parse config
        from isaaclab_tasks.utils import parse_env_cfg
        self.env_cfg = parse_env_cfg(self.task, device='cuda:0', num_envs=self.num_envs)

        # Create environment
        self.env = gym.make(self.task, cfg=self.env_cfg).unwrapped
        self.current_obs = self.env.reset()

        self.get_logger().info('Environment initialized successfully')

    def publish_observation(self):
        """Publish current observation to ROS topics."""
        if self.current_obs is None or self.env is None:
            return

        try:
            # Get camera image
            if hasattr(self.env.scene, self.camera_name):
                camera = getattr(self.env.scene, self.camera_name)
                rgb = camera.data.output.get("rgb", None)

                if rgb is not None:
                    # Convert to ROS Image (take first env)
                    image_np = rgb[0].cpu().numpy().astype(np.uint8)
                    ros_image = self.bridge.cv2_to_imgmsg(image_np, encoding="rgb8")
                    ros_image.header.stamp = self.get_clock().now().to_msg()
                    ros_image.header.frame_id = self.camera_name
                    self.image_pub.publish(ros_image)

            # Get joint states
            if hasattr(self.env.scene, 'robot'):
                robot = self.env.scene.robot
                joint_pos = robot.data.joint_pos[0].cpu().numpy()
                joint_vel = robot.data.joint_vel[0].cpu().numpy()

                joint_state = JointState()
                joint_state.header.stamp = self.get_clock().now().to_msg()
                joint_state.name = [f'joint_{i}' for i in range(len(joint_pos))]
                joint_state.position = joint_pos.tolist()
                joint_state.velocity = joint_vel.tolist()
                self.joint_state_pub.publish(joint_state)

            # Publish observation state vector
            if isinstance(self.current_obs, dict):
                obs_state = self.current_obs.get('policy', None)
                if obs_state is None:
                    obs_state = self.current_obs.get('obs', None)
                if obs_state is not None:
                    if torch.is_tensor(obs_state):
                        obs_state = obs_state.cpu().numpy()
                    if obs_state.ndim > 1:
                        obs_state = obs_state[0]  # Take first env

                    obs_msg = Float32MultiArray()
                    obs_msg.data = obs_state.flatten().tolist()
                    obs_msg.layout.dim = [
                        MultiArrayDimension(label='state', size=len(obs_msg.data), stride=1)
                    ]
                    self.obs_pub.publish(obs_msg)

        except Exception as e:
            self.get_logger().error(f'Error publishing observation: {e}')

    def action_callback(self, msg: Float32MultiArray):
        """Receive action and execute in environment."""
        with self.action_lock:
            self.pending_action = np.array(msg.data, dtype=np.float32)

        # Execute action in separate thread to avoid blocking
        threading.Thread(target=self._execute_action, daemon=True).start()

    def _execute_action(self):
        """Execute pending action."""
        with self.action_lock:
            if self.pending_action is None or self.env is None:
                return
            action = self.pending_action
            self.pending_action = None

        try:
            # Convert to batch if needed
            if self.num_envs > 1:
                action = np.tile(action, (self.num_envs, 1))

            action_tensor = torch.from_numpy(action).float().to(self.env.device)

            # Step environment
            self.current_obs, reward, terminated, truncated, info = self.env.step(action_tensor)

            # Publish info
            info_msg = String()
            info_msg.data = f'reward: {reward:.4f}, terminated: {terminated}, truncated: {truncated}'
            self.info_pub.publish(info_msg)

            # Check if episode ended
            if terminated or truncated:
                self.get_logger().info('Episode ended, resetting...')
                self.current_obs = self.env.reset()

        except Exception as e:
            self.get_logger().error(f'Error executing action: {e}')

    def reset_callback(self, request, response):
        """Reset environment service."""
        try:
            if self.env is not None:
                self.current_obs = self.env.reset()
                self.get_logger().info('Environment reset')
                response.success = True
                response.message = 'Environment reset successfully'
            else:
                response.success = False
                response.message = 'Environment not initialized'
        except Exception as e:
            self.get_logger().error(f'Error resetting environment: {e}')
            response.success = False
            response.message = str(e)
        return response

    def destroy_node(self):
        """Cleanup."""
        if self.env is not None:
            self.env.close()
        super().destroy_node()


def main(args=None):
    """Main entry point."""
    # Parse arguments for IsaacLab AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='OpenArm-Place-v0')
    parser.add_argument('--headless', action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args_cli, remaining = parser.parse_known_args()

    # Initialize IsaacLab
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    # Initialize ROS2
    rclpy.init(args=remaining)

    node = IsaacLabEnvNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        simulation_app.close()


if __name__ == '__main__':
    main()
