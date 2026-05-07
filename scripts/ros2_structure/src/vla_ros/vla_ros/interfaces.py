"""Common interfaces and utilities for VLA ROS nodes."""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import numpy as np
from sensor_msgs.msg import Image as ROSImage
from cv_bridge import CvBridge
import cv2


@dataclass
class Observation:
    """统一观测接口 - 用于环境节点和策略节点之间的数据交换."""

    images: Optional[Dict[str, np.ndarray]] = None  # {"camera_top": (H, W, 3) uint8}
    state: Optional[np.ndarray] = None               # 状态向量
    language_instruction: Optional[str] = None       # 语言指令
    timestamp: Optional[float] = None              # 时间戳

    @classmethod
    def from_ros_image(cls, ros_image: ROSImage, bridge: CvBridge) -> np.ndarray:
        """将ROS Image消息转换为numpy数组."""
        cv_image = bridge.imgmsg_to_cv2(ros_image, desired_encoding="rgb8")
        return cv_image

    @classmethod
    def to_ros_image(cls, np_image: np.ndarray, bridge: CvBridge,
                     encoding: str = "rgb8") -> ROSImage:
        """将numpy数组转换为ROS Image消息."""
        return bridge.cv2_to_imgmsg(np_image, encoding=encoding)


@dataclass
class Action:
    """统一动作接口."""

    action: np.ndarray              # 动作向量
    policy_type: str = "unknown"  # 策略类型
    inference_time_ms: float = 0.0  # 推理耗时
    timestamp: Optional[float] = None


class PolicyInterface:
    """策略接口基类 - 所有策略节点应实现此接口."""

    def load_model(self, model_path: str, **kwargs) -> bool:
        """加载模型."""
        raise NotImplementedError

    def predict(self, observation: Observation) -> Action:
        """推理动作."""
        raise NotImplementedError

    def get_policy_info(self) -> Dict[str, Any]:
        """获取策略信息."""
        raise NotImplementedError


class EnvInterface:
    """环境接口基类 - 所有环境节点应实现此接口."""

    def reset(self) -> Observation:
        """重置环境."""
        raise NotImplementedError

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:
        """执行动作并返回观测."""
        raise NotImplementedError

    def get_observation(self) -> Observation:
        """获取当前观测."""
        raise NotImplementedError
