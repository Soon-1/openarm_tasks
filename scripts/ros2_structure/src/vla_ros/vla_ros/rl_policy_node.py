#!/usr/bin/env python3
"""RL-Games Policy ROS2 Node.

This node loads and runs RL-Games trained models for action prediction.
Alternative to SmolVLA node - can be swapped without changing environment.

Subscribed Topics:
    - /vla/observation/state (std_msgs/Float32MultiArray): State vector

Published Topics:
    - /vla/action (std_msgs/Float32MultiArray): Predicted action
    - /vla/policy/info (std_msgs/String): Policy inference info

Parameters:
    - config_path (str): Path to RL-Games config YAML
    - checkpoint_path (str): Path to model checkpoint
    - device (str): Device for inference
    - inference_rate (float): Maximum inference rate in Hz
"""

import threading
from typing import Optional
import os

import numpy as np
import torch
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String, Float32MultiArray, MultiArrayDimension

from vla_ros.interfaces import Observation, Action, PolicyInterface


class RLPolicyNode(Node, PolicyInterface):
    """RL-Games Policy ROS2 Node."""

    def __init__(self):
        super().__init__('rl_policy_node')

        # Parameters
        self.declare_parameter('config_path', '')
        self.declare_parameter('checkpoint_path', '')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('inference_rate', 30.0)
        self.declare_parameter('deterministic', True)

        self.config_path = self.get_parameter('config_path').value
        self.checkpoint_path = self.get_parameter('checkpoint_path').value
        self.device = self.get_parameter('device').value
        self.inference_rate = self.get_parameter('inference_rate').value
        self.deterministic = self.get_parameter('deterministic').value

        # QoS
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        # Subscribers
        self.state_sub = self.create_subscription(
            Float32MultiArray, '/vla/observation/state', self.state_callback, qos_profile
        )

        # Publishers
        self.action_pub = self.create_publisher(Float32MultiArray, '/vla/action', qos_profile)
        self.info_pub = self.create_publisher(String, '/vla/policy/info', 10)

        # Model
        self.agent = None
        self.model_loaded = False

        # Current state
        self.current_state: Optional[np.ndarray] = None
        self.state_lock = threading.Lock()

        # Load model
        if self.config_path and self.checkpoint_path:
            self.load_model(self.checkpoint_path, config_path=self.config_path)

        # Inference timer
        self.timer = self.create_timer(1.0 / self.inference_rate, self.inference_loop)

        self.get_logger().info(f'RLPolicyNode initialized: config={self.config_path}, '
                              f'checkpoint={self.checkpoint_path}')

    def load_model(self, checkpoint_path: str, **kwargs) -> bool:
        """Load RL-Games model."""
        config_path = kwargs.get('config_path', self.config_path)

        self.get_logger().info(f'Loading RL model: {checkpoint_path}')

        try:
            from rl_games.torch_runner import Runner

            # Load config
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)

            # Update config
            config['params']['load_checkpoint'] = True
            config['params']['load_path'] = checkpoint_path

            # Create runner and agent
            runner = Runner()
            runner.load(config)
            self.agent = runner.create_player()
            self.agent.restore(checkpoint_path)
            self.agent.reset()

            self.model_loaded = True

            self.get_logger().info('RL model loaded successfully')
            return True

        except Exception as e:
            self.get_logger().error(f'Failed to load RL model: {e}')
            self.model_loaded = False
            return False

    def state_callback(self, msg: Float32MultiArray):
        """Receive state vector."""
        with self.state_lock:
            self.current_state = np.array(msg.data, dtype=np.float32)

    def inference_loop(self):
        """Main inference loop."""
        if not self.model_loaded:
            return

        with self.state_lock:
            state = self.current_state

        if state is None:
            return

        try:
            # Convert to torch
            obs_torch = torch.from_numpy(state).unsqueeze(0).float()

            if hasattr(self.agent, 'obs_to_torch'):
                obs_torch = self.agent.obs_to_torch(obs_torch)

            # Inference
            import time
            start_time = time.time()

            with torch.no_grad():
                action = self.agent.get_action(obs_torch, is_deterministic=self.deterministic)

            inference_time = (time.time() - start_time) * 1000

            # Convert to numpy
            if torch.is_tensor(action):
                action_np = action.cpu().numpy().flatten()
            else:
                action_np = np.array(action).flatten()

            # Publish action
            action_msg = Float32MultiArray()
            action_msg.data = action_np.tolist()
            action_msg.layout.dim = [
                MultiArrayDimension(label='action', size=len(action_np), stride=1)
            ]
            self.action_pub.publish(action_msg)

            # Publish info
            info_msg = String()
            info_msg.data = f'inference_time_ms: {inference_time:.2f}, action_mean: {np.mean(action_np):.4f}'
            self.info_pub.publish(info_msg)

        except Exception as e:
            self.get_logger().error(f'Inference error: {e}')

    def predict(self, observation: Observation) -> Action:
        """Predict action from observation (PolicyInterface implementation)."""
        if not self.model_loaded:
            raise RuntimeError('Model not loaded')

        state = observation.state
        if state is None:
            raise ValueError('State is required for RL policy')

        obs_torch = torch.from_numpy(state).unsqueeze(0).float()
        if hasattr(self.agent, 'obs_to_torch'):
            obs_torch = self.agent.obs_to_torch(obs_torch)

        import time
        start_time = time.time()

        with torch.no_grad():
            action = self.agent.get_action(obs_torch, is_deterministic=self.deterministic)

        inference_time = (time.time() - start_time) * 1000

        if torch.is_tensor(action):
            action_np = action.cpu().numpy().flatten()
        else:
            action_np = np.array(action).flatten()

        return Action(
            action=action_np,
            policy_type='rl_games',
            inference_time_ms=inference_time
        )

    def get_policy_info(self) -> dict:
        """Get policy information."""
        return {
            'type': 'rl_games',
            'config_path': self.config_path,
            'checkpoint_path': self.checkpoint_path,
            'device': self.device,
            'loaded': self.model_loaded,
        }


def main(args=None):
    rclpy.init(args=args)
    node = RLPolicyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
