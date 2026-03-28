"""ROS2 node: Cartesian EE target → Panda joint targets via numerical IK."""
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped

from vla_sim_msgs.msg import EEDelta

from .interfaces import IKSolverBase, IKNoSolutionError

# Franka Panda joint limits (radians)
PANDA_JOINT_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])


class IKNode(Node):
    def __init__(self):
        super().__init__('ik_node')

        self.declare_parameter('urdf_path',      'assets/mujoco_menagerie/franka_fr3/panda.urdf')
        self.declare_parameter('solver_backend', 'pink')   # "pink" | "ikpy"
        self.declare_parameter('max_iterations', 100)
        self.declare_parameter('tolerance',      1e-4)

        self._pub_target = self.create_publisher(JointState, '/ik/joint_target', 10)

        self._sub_ee    = self.create_subscription(PoseStamped, '/ee_pose',            self._on_ee_pose, 10)
        self._sub_delta = self.create_subscription(EEDelta,     '/openvla/ee_delta',   self._on_delta,   10)
        self._sub_js    = self.create_subscription(JointState,  '/joint_states',       self._on_js,      10)

        self._solver:       IKSolverBase | None = None
        self._latest_ee:    np.ndarray   | None = None  # 4x4
        self._latest_delta: EEDelta      | None = None
        self._latest_q:     np.ndarray   | None = None  # (7,)

        self.get_logger().info('ik_node ready (stub — awaiting implementation)')

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        raise NotImplementedError

    def _on_delta(self, msg: EEDelta) -> None:
        raise NotImplementedError

    def _on_js(self, msg: JointState) -> None:
        raise NotImplementedError

    def _compute_and_publish(self) -> None:
        """Called when a new EEDelta arrives: compute IK and publish joint target."""
        raise NotImplementedError


def main(args=None):
    rclpy.init(args=args)
    node = IKNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
