"""ROS2 node: OpenVLA perception and planning."""
from __future__ import annotations

import rclpy
from rclpy.node import Node

import numpy as np
from scipy.spatial.transform import Rotation

from sensor_msgs.msg import Image


def _imgmsg_to_numpy(msg: Image) -> np.ndarray:
    """Convert sensor_msgs/Image (rgb8) to HxWx3 uint8 numpy array (no cv_bridge)."""
    return np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
from geometry_msgs.msg import PoseStamped

from vla_sim_msgs.msg import EEDelta

from .interfaces import PerceptionBase
from .openvla_model import OpenVLAModel


def _pose_to_matrix(msg: PoseStamped) -> np.ndarray:
    p  = msg.pose.position
    q  = msg.pose.orientation
    T  = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3,  3] = [p.x, p.y, p.z]
    return T


class OpenVLANode(Node):
    def __init__(self) -> None:
        super().__init__('openvla_node')

        self.declare_parameter('model_id',           'openvla/openvla-7b')
        self.declare_parameter('model_cache_dir',    '~/.cache/huggingface/hub')
        self.declare_parameter('task_description',   'pick up the object on the table')
        self.declare_parameter('inference_rate_hz',  5.0)
        self.declare_parameter('image_resize_width',  224)
        self.declare_parameter('image_resize_height', 224)
        self.declare_parameter('device',             'auto')

        self._pub_delta = self.create_publisher(EEDelta, '/openvla/ee_delta', 10)

        self._sub_img = self.create_subscription(
            Image,       '/camera/left/image_raw', self._on_image,   10)
        self._sub_ee  = self.create_subscription(
            PoseStamped, '/ee_pose',                self._on_ee_pose, 10)

        rate = self.get_parameter('inference_rate_hz').value
        self._timer = self.create_timer(1.0 / rate, self._infer)

        self._latest_image:  np.ndarray | None = None
        self._latest_ee:     np.ndarray | None = None   # 4×4
        self._model_loaded:  bool = False
        self._model: PerceptionBase = OpenVLAModel()

        # Lazy model load (weights may be large — do not block __init__)
        self._load_model()
        self.get_logger().info('openvla_node ready')

    def _load_model(self) -> None:
        model_id   = self.get_parameter('model_id').value
        cache_dir  = self.get_parameter('model_cache_dir').value
        device     = self.get_parameter('device').value
        try:
            self._model.load_model(model_id, cache_dir, device)
            self._model_loaded = True
            self.get_logger().info(
                f"OpenVLA loaded: model={model_id} device={self._model.select_device()}"
            )
        except Exception as exc:
            self.get_logger().warn(
                f"OpenVLA model not loaded: {exc}. "
                "Inference will be skipped until model is available."
            )

    # ── Subscribers ────────────────────────────────────────────────────────

    def _on_image(self, msg: Image) -> None:
        self._latest_image = _imgmsg_to_numpy(msg)

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        self._latest_ee = _pose_to_matrix(msg)

    # ── Inference timer ────────────────────────────────────────────────────

    def _infer(self) -> None:
        if self._latest_image is None:
            return
        if not self._model_loaded:
            return

        ee_pose = self._latest_ee if self._latest_ee is not None else np.eye(4)
        task    = self.get_parameter('task_description').value

        try:
            delta_vec, gripper_cmd = self._model.infer(
                self._latest_image, ee_pose, task
            )
        except Exception as exc:
            self.get_logger().error(f'OpenVLA inference failed: {exc}')
            return

        msg = EEDelta()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.dx      = float(delta_vec[0])
        msg.dy      = float(delta_vec[1])
        msg.dz      = float(delta_vec[2])
        msg.droll   = float(delta_vec[3])
        msg.dpitch  = float(delta_vec[4])
        msg.dyaw    = float(delta_vec[5])
        msg.gripper_cmd = float(gripper_cmd)
        self._pub_delta.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = OpenVLANode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
