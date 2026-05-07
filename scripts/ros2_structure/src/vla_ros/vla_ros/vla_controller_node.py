#!/usr/bin/env python3
"""VLA Controller ROS2 Node.

High-level controller that orchestrates environment and policy nodes.
Provides a unified interface for running VLA experiments.

Services:
    - /vla/controller/start (std_srvs/Trigger): Start experiment
    - /vla/controller/stop (std_srvs/Trigger): Stop experiment
    - /vla/controller/reset (std_srvs/Trigger): Reset environment
    - /vla/controller/set_instruction (std_msgs/String): Set language instruction

Published Topics:
    - /vla/controller/status (std_msgs/String): Controller status

Parameters:
    - auto_start (bool): Auto-start on initialization
    - max_episodes (int): Maximum episodes to run
    - max_steps_per_episode (int): Maximum steps per episode
"""

import threading
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger, SetBool
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray


class VLAControllerNode(Node):
    """VLA Controller ROS2 Node."""

    def __init__(self):
        super().__init__('vla_controller_node')

        # Parameters
        self.declare_parameter('auto_start', False)
        self.declare_parameter('max_episodes', 10)
        self.declare_parameter('max_steps_per_episode', 500)
        self.declare_parameter('language_instruction', '将方块放到盘子上')

        self.auto_start = self.get_parameter('auto_start').value
        self.max_episodes = self.get_parameter('max_episodes').value
        self.max_steps_per_episode = self.get_parameter('max_steps_per_episode').value
        self.language_instruction = self.get_parameter('language_instruction').value

        # Publishers
        self.status_pub = self.create_publisher(String, '/vla/controller/status', 10)
        self.language_pub = self.create_publisher(String, '/vla/language_instruction', 10)

        # Subscribers
        self.image_sub = self.create_subscription(
            Image, '/vla/camera/image_raw', self.image_callback, 10
        )
        self.action_sub = self.create_subscription(
            Float32MultiArray, '/vla/action', self.action_callback, 10
        )
        self.env_info_sub = self.create_subscription(
            String, '/vla/env_info', self.env_info_callback, 10
        )

        # Services
        self.start_srv = self.create_service(Trigger, '/vla/controller/start', self.start_callback)
        self.stop_srv = self.create_service(Trigger, '/vla/controller/stop', self.stop_callback)
        self.reset_srv = self.create_service(Trigger, '/vla/controller/reset', self.reset_callback)
        self.instruction_srv = self.create_service(SetBool, '/vla/controller/set_instruction', self.instruction_callback)

        # State
        self.running = False
        self.current_episode = 0
        self.current_step = 0
        self.current_image: Optional[Image] = None
        self.current_action: Optional[Float32MultiArray] = None

        # Status timer
        self.status_timer = self.create_timer(1.0, self.publish_status)

        self.get_logger().info('VLAControllerNode initialized')

        if self.auto_start:
            self.start_experiment()

    def image_callback(self, msg: Image):
        """Receive camera image."""
        self.current_image = msg

    def action_callback(self, msg: Float32MultiArray):
        """Receive action."""
        self.current_action = msg
        self.current_step += 1

    def env_info_callback(self, msg: String):
        """Receive environment info."""
        info = msg.data
        self.get_logger().debug(f'Env info: {info}')

        # Check for episode end
        if 'terminated: True' in info or 'truncated: True' in info:
            self.current_episode += 1
            self.current_step = 0
            self.get_logger().info(f'Episode {self.current_episode} completed')

            if self.current_episode >= self.max_episodes:
                self.stop_experiment()

    def start_callback(self, request, response):
        """Start experiment service."""
        success = self.start_experiment()
        response.success = success
        response.message = 'Experiment started' if success else 'Failed to start'
        return response

    def stop_callback(self, request, response):
        """Stop experiment service."""
        self.stop_experiment()
        response.success = True
        response.message = 'Experiment stopped'
        return response

    def reset_callback(self, request, response):
        """Reset environment service."""
        # Publish reset command
        # Note: Actual reset is handled by environment node
        self.current_step = 0
        response.success = True
        response.message = 'Reset command sent'
        return response

    def instruction_callback(self, request, response):
        """Set language instruction service."""
        msg = String()
        msg.data = request.data
        self.language_pub.publish(msg)
        self.language_instruction = request.data
        response.success = True
        response.message = f'Instruction set: {request.data}'
        return response

    def start_experiment(self) -> bool:
        """Start experiment."""
        if self.running:
            self.get_logger().warn('Experiment already running')
            return False

        self.running = True
        self.current_episode = 0
        self.current_step = 0

        # Publish initial language instruction
        msg = String()
        msg.data = self.language_instruction
        self.language_pub.publish(msg)

        self.get_logger().info(f'Starting experiment: {self.max_episodes} episodes, '
                              f'{self.max_steps_per_episode} steps per episode')
        return True

    def stop_experiment(self):
        """Stop experiment."""
        if not self.running:
            return

        self.running = False
        self.get_logger().info('Experiment stopped')

    def publish_status(self):
        """Publish controller status."""
        status = (f'Running: {self.running}, Episode: {self.current_episode}/{self.max_episodes}, '
                  f'Step: {self.current_step}/{self.max_steps_per_episode}, '
                  f'Instruction: {self.language_instruction}')
        msg = String()
        msg.data = status
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VLAControllerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
