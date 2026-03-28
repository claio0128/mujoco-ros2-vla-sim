"""ROS2 node: blends IK target + V-JEPA correction → /joint_position_cmd."""
import rclpy
from rclpy.node import Node

import numpy as np
from builtin_interfaces.msg import Time
from sensor_msgs.msg import JointState

from vla_sim_msgs.msg import JointCorrection

from .interfaces import CommandMixerBase
from .mixer import CommandMixer

JOINT_NAMES = [
    'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
    'panda_joint5', 'panda_joint6', 'panda_joint7',
]


class MixerNode(Node):
    def __init__(self):
        super().__init__('mixer_node')

        self.declare_parameter('correction_weight', 0.3)
        self.declare_parameter('dt',                0.2)

        self._pub_cmd = self.create_publisher(JointState, '/joint_position_cmd', 10)

        self._sub_ik_target  = self.create_subscription(
            JointState,      '/ik/joint_target',        self._on_ik_target,  10)
        self._sub_correction = self.create_subscription(
            JointCorrection, '/vjepa/joint_correction', self._on_correction, 10)
        self._sub_js         = self.create_subscription(
            JointState,      '/joint_states',           self._on_js,         10)

        self._mixer: CommandMixerBase = CommandMixer()
        self._ik_target:  np.ndarray | None = None   # (7,)
        self._correction: np.ndarray | None = None   # (7,)
        self._q_current:  np.ndarray | None = None   # (7,)

        self.get_logger().info('mixer_node started')

    # ── Subscribers ────────────────────────────────────────────────────────

    def _on_ik_target(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        self._ik_target = np.array(msg.position[:7], dtype=np.float64)
        self._mix_and_publish()

    def _on_correction(self, msg: JointCorrection) -> None:
        self._correction = np.array(msg.velocity_correction, dtype=np.float64)

    def _on_js(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            self._q_current = np.array(msg.position[:7], dtype=np.float64)

    # ── Core logic ─────────────────────────────────────────────────────────

    def _mix_and_publish(self) -> None:
        if self._ik_target is None:
            return

        correction_weight = self.get_parameter('correction_weight').value
        dt                = self.get_parameter('dt').value

        # Fall back to zeros if V-JEPA correction not yet received
        correction = self._correction if self._correction is not None else np.zeros(7)
        q_current  = self._q_current  if self._q_current  is not None else np.zeros(7)

        cmd = self._mixer.mix(
            ik_target=self._ik_target,
            velocity_correction=correction,
            q_current=q_current,
            dt=dt,
            correction_weight=correction_weight,
        )

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name     = JOINT_NAMES
        msg.position = cmd.tolist()
        self._pub_cmd.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MixerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
