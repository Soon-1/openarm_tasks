#!/usr/bin/env python3
"""SmolVLA Policy ROS2 Node.

This node loads and runs SmolVLA models for action prediction.
It subscribes to observations and publishes predicted actions.

Subscribed Topics:
    - /vla/camera/image_raw (sensor_msgs/Image): Camera image
    - /vla/observation/state (std_msgs/Float32MultiArray): State vector
    - /vla/language_instruction (std_msgs/String): Task instruction

Published Topics:
    - /vla/action (std_msgs/Float32MultiArray): Predicted action
    - /vla/policy/info (std_msgs/String): Policy inference info

Parameters:
    - model_path (str): Path to SmolVLA model checkpoint
    - device (str): Device for inference (cuda/cpu)
    - inference_rate (float): Maximum inference rate in Hz
"""

import threading
from typing import Optional

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32MultiArray, MultiArrayDimension
from cv_bridge import CvBridge

from vla_ros.interfaces import Observation, Action, PolicyInterface


class SmolVLAPolicyNode(Node, PolicyInterface):
    """SmolVLA Policy ROS2 Node."""

    def __init__(self):
        super().__init__('smolvla_policy_node')

        # Parameters
        self.declare_parameter('model_path', '')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('inference_rate', 10.0)
        self.declare_parameter('warmup_steps', 5)

        self.model_path = self.get_parameter('model_path').value
        self.device = self.get_parameter('device').value
        self.inference_rate = self.get_parameter('inference_rate').value
        self.warmup_steps = self.get_parameter('warmup_steps').value

        # CV Bridge
        self.bridge = CvBridge()

        # QoS
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )

        # Subscribers
        self.image_sub = self.create_subscription(
            Image, '/vla/camera/image_raw', self.image_callback, qos_profile
        )
        self.state_sub = self.create_subscription(
            Float32MultiArray, '/vla/observation/state', self.state_callback, qos_profile
        )
        self.language_sub = self.create_subscription(
            String, '/vla/language_instruction', self.language_callback, 10
        )

        # Publishers
        self.action_pub = self.create_publisher(Float32MultiArray, '/vla/action', qos_profile)
        self.info_pub = self.create_publisher(String, '/vla/policy/info', 10)

        # Model
        self.policy = None
        self.preprocess = None
        self.postprocess = None
        self.model_loaded = False

        # Current observation buffer
        self.current_image: Optional[np.ndarray] = None
        self.current_state: Optional[np.ndarray] = None
        self.language_instruction: str = "将方块放到盘子上"

        # Threading
        self.obs_lock = threading.Lock()
        self.inference_thread: Optional[threading.Thread] = None

        # Load model
        if self.model_path:
            self.load_model(self.model_path)

        # Inference timer
        self.timer = self.create_timer(1.0 / self.inference_rate, self.inference_loop)

        self.get_logger().info(f'SmolVLAPolicyNode initialized: model_path={self.model_path}, '
                              f'device={self.device}, rate={self.inference_rate}Hz')

    def load_model(self, model_path: str, **kwargs) -> bool:
        """Load SmolVLA model."""
        self.get_logger().info(f'Loading SmolVLA model from: {model_path}')

        try:
            # Import here to avoid early dependency
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            from lerobot.policies.factory import make_pre_post_processors

            # Load model
            self.policy = SmolVLAPolicy.from_pretrained(model_path)
            self.policy.to(self.device)
            self.policy.eval()

            # Create preprocessors
            self.preprocess, self.postprocess = make_pre_post_processors(
                self.policy.config,
                model_path,
            )

            self.model_loaded = True

            # Warmup
            self._warmup()

            self.get_logger().info('SmolVLA model loaded successfully')
            return True

        except Exception as e:
            self.get_logger().error(f'Failed to load model: {e}')
            self.model_loaded = False
            return False

    def _warmup(self):
        """Warmup model with dummy inputs."""
        self.get_logger().info(f'Warming up model with {self.warmup_steps} steps...')

        dummy_image = torch.zeros(1, 3, 224, 224).to(self.device)
        dummy_state = torch.zeros(1, 8).to(self.device)

        for _ in range(self.warmup_steps):
            with torch.no_grad():
                obs = {
                    'observation.images.camera_top': dummy_image,
                    'observation.state': dummy_state,
                    'task': self.language_instruction,
                }
                obs = self.preprocess(obs)
                _ = self.policy.select_action(obs)

        self.get_logger().info('Warmup complete')

    def image_callback(self, msg: Image):
        """Receive camera image."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            with self.obs_lock:
                self.current_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def state_callback(self, msg: Float32MultiArray):
        """Receive state vector."""
        with self.obs_lock:
            self.current_state = np.array(msg.data, dtype=np.float32)

    def language_callback(self, msg: String):
        """Receive language instruction."""
        self.language_instruction = msg.data
        self.get_logger().info(f'Language instruction updated: {msg.data}')

    def inference_loop(self):
        """Main inference loop."""
        if not self.model_loaded:
            return

        with self.obs_lock:
            image = self.current_image
            state = self.current_state

        if image is None or state is None:
            return

        try:
            # Build observation
            obs = self._build_observation(image, state)

            # Preprocess
            obs = self.preprocess(obs)

            # Inference
            import time
            start_time = time.time()

            with torch.no_grad():
                action = self.policy.select_action(obs)

            inference_time = (time.time() - start_time) * 1000  # ms

            # Postprocess
            action = self.postprocess(action)
            action_np = action.cpu().numpy().flatten()

            # Publish action
            action_msg = Float32MultiArray()
            action_msg.data = action_np.tolist()
            action_msg.layout.dim = [
                MultiArrayDimension(label='action', size=len(action_np), stride=1)
            ]
            self.action_pub.publish(action_msg)

            # Publish info
            info_msg = String()
            info_msg.data = f'inference_time_ms: {inference_time:.2f}, action_norm: {np.linalg.norm(action_np):.4f}'
            self.info_pub.publish(info_msg)

        except Exception as e:
            self.get_logger().error(f'Inference error: {e}')

    def _build_observation(self, image: np.ndarray, state: np.ndarray) -> dict:
        """Build observation dictionary for SmolVLA."""
        # Process image: (H, W, 3) -> (1, 3, H, W) float32 [0, 1]
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        img_tensor = img_tensor.to(self.device)

        # Process state: (N,) -> (1, N) float32
        state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)

        return {
            'observation.images.camera_top': img_tensor,
            'observation.state': state_tensor,
            'task': self.language_instruction,
        }

    def predict(self, observation: Observation) -> Action:
        """Predict action from observation (PolicyInterface implementation)."""
        if not self.model_loaded:
            raise RuntimeError('Model not loaded')

        # Build observation
        obs = {}
        if observation.images:
            for cam_name, img in observation.images.items():
                img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                obs[f'observation.images.{cam_name}'] = img_tensor.to(self.device)

        if observation.state is not None:
            state_tensor = torch.from_numpy(observation.state).unsqueeze(0).float().to(self.device)
            obs['observation.state'] = state_tensor

        obs['task'] = observation.language_instruction or self.language_instruction

        # Preprocess and inference
        obs = self.preprocess(obs)

        import time
        start_time = time.time()

        with torch.no_grad():
            action = self.policy.select_action(obs)

        inference_time = (time.time() - start_time) * 1000

        # Postprocess
        action = self.postprocess(action)
        action_np = action.cpu().numpy().flatten()

        return Action(
            action=action_np,
            policy_type='smolvla',
            inference_time_ms=inference_time
        )

    def get_policy_info(self) -> dict:
        """Get policy information."""
        return {
            'type': 'smolvla',
            'model_path': self.model_path,
            'device': self.device,
            'loaded': self.model_loaded,
        }


def main(args=None):
    rclpy.init(args=args)
    node = SmolVLAPolicyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
