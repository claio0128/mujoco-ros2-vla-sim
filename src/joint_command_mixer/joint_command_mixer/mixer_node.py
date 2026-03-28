"""ROS2 node: blends IK target + V-JEPA correction → /joint_position_cmd."""
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import JointState

from vla_sim_msgs.msg import JointCorrection

from .interfaces import CommandMixerBase

# Franka Panda joint limits (radians) — duplicated here to keep node self-contained
PANDA_JOINT_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])


class MixerNode(Node):
    def __init__(self):
        super().__init__('mixer_node')

        self.declare_parameter('correction_weight', 0.3)
        self.declare_parameter('dt',                0.1)   # 1 / inference_rate_hz

        self._pub_cmd = self.create_publisher(JointState, '/joint_position_cmd', 10)

        self._sub_ik_target  = self.create_subscription(
            JointState,      '/ik/joint_target',         self._on_ik_target,  10)
        self._sub_correction = self.create_subscription(
            JointCorrection, '/vjepa/joint_correction',  self._on_correction, 10)
        self._sub_js         = self.create_subscription(
            JointState,      '/joint_states',            self._on_js,         10)

        self._mixer:       CommandMixerBase | None = None
        self._ik_target:   np.ndarray       | None = None  # (7,)
        self._correction:  np.ndarray       | None = None  # (7,)
        self._q_current:   np.ndarray       | None = None  # (7,)

        self.get_logger().info('mixer_node ready (stub — awaiting implementation)')

    def _on_ik_target(self, msg: JointState) -> None:
        raise NotImplementedError

    def _on_correction(self, msg: JointCorrection) -> None:
        raise NotImplementedError

    def _on_js(self, msg: JointState) -> None:
        raise NotImplementedError

    def _mix_and_publish(self) -> None:
        """Called when a new IK target arrives: blend and publish command."""
        raise NotImplementedError


def main(args=None):
    rclpy.init(args=args)
    node = MixerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
