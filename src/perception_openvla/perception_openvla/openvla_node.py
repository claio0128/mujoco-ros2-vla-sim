"""ROS2 node: OpenVLA perception and planning."""
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge

from vla_sim_msgs.msg import EEDelta

from .interfaces import PerceptionBase


class OpenVLANode(Node):
    def __init__(self):
        super().__init__('openvla_node')

        self.declare_parameter('model_id',          'openvla/openvla-7b')
        self.declare_parameter('model_cache_dir',   '~/.cache/huggingface/hub')
        self.declare_parameter('task_description',  'pick up the object on the table')
        self.declare_parameter('inference_rate_hz', 5.0)
        self.declare_parameter('image_resize_width',  224)
        self.declare_parameter('image_resize_height', 224)
        self.declare_parameter('device', 'auto')

        self._pub_delta = self.create_publisher(EEDelta, '/openvla/ee_delta', 10)

        self._sub_img = self.create_subscription(
            Image, '/camera/left/image_raw', self._on_image, 10)
        self._sub_ee = self.create_subscription(
            PoseStamped, '/ee_pose', self._on_ee_pose, 10)

        rate = self.get_parameter('inference_rate_hz').value
        self._timer = self.create_timer(1.0 / rate, self._infer)

        self._bridge    = CvBridge()
        self._model: PerceptionBase | None = None
        self._latest_image: np.ndarray | None = None
        self._latest_ee:    np.ndarray | None = None  # 4x4

        self.get_logger().info('openvla_node ready (stub — awaiting implementation)')

    def _on_image(self, msg: Image) -> None:
        raise NotImplementedError

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        raise NotImplementedError

    def _infer(self) -> None:
        raise NotImplementedError


def main(args=None):
    rclpy.init(args=args)
    node = OpenVLANode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
