"""ROS2 node: V-JEPA 2 visual servoing."""
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge

from vla_sim_msgs.msg import JointCorrection
from vla_sim_msgs.srv import SetServoMode

from .interfaces import VisualServoingBase, ServoMode


class VJEPANode(Node):
    def __init__(self):
        super().__init__('vjepa_node')

        self.declare_parameter('weights_path',      '~/.cache/vjepa2/vjepa2_vitl.pt')
        self.declare_parameter('latent_threshold',  0.05)
        self.declare_parameter('rollout_horizon',   5)
        self.declare_parameter('pd_kp',             1.0)
        self.declare_parameter('pd_kd',             0.1)
        self.declare_parameter('inference_rate_hz', 5.0)
        self.declare_parameter('device',            'auto')

        self._pub_correction = self.create_publisher(
            JointCorrection, '/vjepa/joint_correction', 10)

        self._sub_img = self.create_subscription(
            Image,      '/camera/left/image_raw', self._on_image, 10)
        self._sub_js  = self.create_subscription(
            JointState, '/joint_states',          self._on_js,    10)

        self._srv_mode = self.create_service(
            SetServoMode, '/set_servo_mode', self._handle_set_mode)

        rate = self.get_parameter('inference_rate_hz').value
        self._timer = self.create_timer(1.0 / rate, self._servo_step)

        self._bridge         = CvBridge()
        self._model:         VisualServoingBase | None = None
        self._latest_image:  np.ndarray         | None = None
        self._latest_q:      np.ndarray         | None = None  # (7,)
        self._manual_mode:   ServoMode | None          = None  # None = auto

        self.get_logger().info('vjepa_node ready (stub — awaiting implementation)')

    def _on_image(self, msg: Image) -> None:
        raise NotImplementedError

    def _on_js(self, msg: JointState) -> None:
        raise NotImplementedError

    def _handle_set_mode(
        self, request: SetServoMode.Request, response: SetServoMode.Response
    ) -> SetServoMode.Response:
        raise NotImplementedError

    def _servo_step(self) -> None:
        """Timer callback: compute and publish joint velocity corrections."""
        raise NotImplementedError


def main(args=None):
    rclpy.init(args=args)
    node = VJEPANode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
