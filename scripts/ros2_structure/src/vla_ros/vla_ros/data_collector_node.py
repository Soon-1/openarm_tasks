#!/usr/bin/env python3
"""Data Collector ROS2 Node.

Collects observation-action pairs from ROS topics and saves to HDF5 format
for VLA training.

Subscribed Topics:
    - /vla/camera/image_raw (sensor_msgs/Image): Camera images
    - /vla/observation/state (std_msgs/Float32MultiArray): State vectors
    - /vla/action (std_msgs/Float32MultiArray): Actions
    - /vla/language_instruction (std_msgs/String): Task instruction

Published Topics:
    - /vla/data_collection/status (std_msgs/String): Collection status

Parameters:
    - output_dir (str): Output directory for datasets
    - max_episodes (int): Maximum number of episodes to collect
    - max_steps_per_episode (int): Maximum steps per episode
    - save_frequency (int): Save buffer every N steps
"""

import os
import threading
from collections import deque
from datetime import datetime
from typing import Optional, List, Dict
from dataclasses import dataclass, field

import numpy as np
import h5py
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32MultiArray
from cv_bridge import CvBridge


@dataclass
class DataPoint:
    """Single timestep data point."""
    image: Optional[np.ndarray] = None
    state: Optional[np.ndarray] = None
    action: Optional[np.ndarray] = None
    language_instruction: str = ""
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


class DataCollectorNode(Node):
    """Data Collector ROS2 Node."""

    def __init__(self):
        super().__init__('data_collector_node')

        # Parameters
        self.declare_parameter('output_dir', './datasets')
        self.declare_parameter('max_episodes', 100)
        self.declare_parameter('max_steps_per_episode', 500)
        self.declare_parameter('save_frequency', 100)
        self.declare_parameter('episode_prefix', 'episode')

        self.output_dir = self.get_parameter('output_dir').value
        self.max_episodes = self.get_parameter('max_episodes').value
        self.max_steps_per_episode = self.get_parameter('max_steps_per_episode').value
        self.save_frequency = self.get_parameter('save_frequency').value
        self.episode_prefix = self.get_parameter('episode_prefix').value

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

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
        self.action_sub = self.create_subscription(
            Float32MultiArray, '/vla/action', self.action_callback, qos_profile
        )
        self.language_sub = self.create_subscription(
            String, '/vla/language_instruction', self.language_callback, 10
        )
        self.info_sub = self.create_subscription(
            String, '/vla/env_info', self.info_callback, 10
        )

        # Publisher
        self.status_pub = self.create_publisher(String, '/vla/data_collection/status', 10)

        # Data buffers
        self.current_image: Optional[np.ndarray] = None
        self.current_state: Optional[np.ndarray] = None
        self.current_action: Optional[np.ndarray] = None
        self.language_instruction: str = "将方块放到盘子上"

        self.episode_buffer: List[DataPoint] = []
        self.episode_count = 0
        self.step_count = 0
        self.total_steps = 0

        # Threading
        self.buffer_lock = threading.Lock()
        self.saving = False

        # Timer for status publishing
        self.status_timer = self.create_timer(5.0, self.publish_status)

        self.get_logger().info(f'DataCollectorNode initialized: output_dir={self.output_dir}, '
                              f'max_episodes={self.max_episodes}')

    def image_callback(self, msg: Image):
        """Receive camera image."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            with self.buffer_lock:
                self.current_image = cv_image.copy()
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def state_callback(self, msg: Float32MultiArray):
        """Receive state vector."""
        with self.buffer_lock:
            self.current_state = np.array(msg.data, dtype=np.float32)

    def action_callback(self, msg: Float32MultiArray):
        """Receive action and save data point."""
        action = np.array(msg.data, dtype=np.float32)

        with self.buffer_lock:
            self.current_action = action

            # Save data point if we have all required data
            if self.current_image is not None and self.current_state is not None:
                data_point = DataPoint(
                    image=self.current_image.copy(),
                    state=self.current_state.copy(),
                    action=action,
                    language_instruction=self.language_instruction
                )
                self.episode_buffer.append(data_point)
                self.step_count += 1
                self.total_steps += 1

                self.get_logger().debug(f'Saved data point: episode={self.episode_count}, '
                                       f'step={self.step_count}')

                # Check episode length
                if self.step_count >= self.max_steps_per_episode:
                    self.save_episode()

    def language_callback(self, msg: String):
        """Receive language instruction."""
        self.language_instruction = msg.data
        self.get_logger().info(f'Language instruction: {msg.data}')

    def info_callback(self, msg: String):
        """Receive environment info - check for episode end."""
        info = msg.data
        self.get_logger().debug(f'Env info: {info}')

        # Check if episode ended (terminated or truncated)
        if 'terminated: True' in info or 'truncated: True' in info:
            if len(self.episode_buffer) > 0:
                self.save_episode()

    def save_episode(self):
        """Save current episode to HDF5."""
        if len(self.episode_buffer) == 0:
            return

        self.saving = True

        try:
            filename = f'{self.episode_prefix}_{self.episode_count:04d}.hdf5'
            filepath = os.path.join(self.output_dir, filename)

            with h5py.File(filepath, 'w') as f:
                # Extract data
                images = np.array([dp.image for dp in self.episode_buffer])
                states = np.array([dp.state for dp in self.episode_buffer])
                actions = np.array([dp.action for dp in self.episode_buffer])
                timestamps = np.array([dp.timestamp for dp in self.episode_buffer])

                # Create datasets
                f.create_dataset('images', data=images, compression='gzip', compression_opts=4)
                f.create_dataset('states', data=states, compression='gzip')
                f.create_dataset('actions', data=actions, compression='gzip')
                f.create_dataset('timestamps', data=timestamps)

                # Metadata
                f.attrs['language_instruction'] = self.language_instruction
                f.attrs['episode_length'] = len(self.episode_buffer)
                f.attrs['image_shape'] = images.shape[1:]
                f.attrs['state_dim'] = states.shape[1]
                f.attrs['action_dim'] = actions.shape[1]
                f.attrs['timestamp'] = datetime.now().isoformat()

            self.get_logger().info(f'Saved episode {self.episode_count}: '
                                  f'{len(self.episode_buffer)} steps to {filename}')

            self.episode_count += 1
            self.episode_buffer = []
            self.step_count = 0

            # Check if done
            if self.episode_count >= self.max_episodes:
                self.get_logger().info('Max episodes reached, shutting down...')
                self.shutdown()

        except Exception as e:
            self.get_logger().error(f'Error saving episode: {e}')

        finally:
            self.saving = False

    def publish_status(self):
        """Publish collection status."""
        status = (f'Episodes: {self.episode_count}/{self.max_episodes}, '
                  f'Current steps: {self.step_count}, '
                  f'Total steps: {self.total_steps}')
        msg = String()
        msg.data = status
        self.status_pub.publish(msg)
        self.get_logger().info(status)

    def shutdown(self):
        """Shutdown node."""
        # Save any remaining data
        if len(self.episode_buffer) > 0:
            self.save_episode()

        self.get_logger().info('Data collection complete!')
        rclpy.shutdown()

    def destroy_node(self):
        """Cleanup."""
        if len(self.episode_buffer) > 0:
            self.save_episode()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DataCollectorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
