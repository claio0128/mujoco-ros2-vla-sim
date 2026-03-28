"""ROS2 node: Cartesian EE target → Panda joint targets via numerical IK."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped

from vla_sim_msgs.msg import EEDelta

from .interfaces import IKSolverBase, IKNoSolutionError
from .solvers import make_solver
from .utils import pose_msg_to_matrix, delta_to_target

JOINT_NAMES = [
    'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
    'panda_joint5', 'panda_joint6', 'panda_joint7',
]

PANDA_JOINT_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
], dtype=np.float64)




class IKNode(Node):
    def __init__(self) -> None:
        super().__init__('ik_node')

        self.declare_parameter('urdf_path',      'assets/mujoco_menagerie/franka_fr3/panda.urdf')
        self.declare_parameter('solver_backend', 'pink')
        self.declare_parameter('max_iterations', 200)
        self.declare_parameter('tolerance',      1e-4)

        self._pub_target = self.create_publisher(JointState, '/ik/joint_target', 10)

        self._sub_ee    = self.create_subscription(PoseStamped, '/ee_pose',           self._on_ee_pose, 10)
        self._sub_delta = self.create_subscription(EEDelta,     '/openvla/ee_delta',  self._on_delta,   10)
        self._sub_js    = self.create_subscription(JointState,  '/joint_states',      self._on_js,      10)

        self._solver:       IKSolverBase | None = None
        self._latest_ee:    np.ndarray   | None = None   # 4×4
        self._latest_q:     np.ndarray   | None = None   # (7,)

        self._init_solver()
        self.get_logger().info(
            f"ik_node started (backend={self.get_parameter('solver_backend').value})"
        )

    def _init_solver(self) -> None:
        backend   = self.get_parameter('solver_backend').value
        max_iter  = self.get_parameter('max_iterations').value
        tol       = self.get_parameter('tolerance').value
        urdf_path = self.get_parameter('urdf_path').value

        self._solver = make_solver(backend, max_iterations=max_iter, tolerance=tol)
        try:
            self._solver.load_robot(urdf_path)
            self.get_logger().info(f"IK solver loaded robot from '{urdf_path}'")
        except Exception as exc:
            self.get_logger().warn(
                f"Could not load robot model from '{urdf_path}': {exc}. "
                "IK will fail until a valid URDF is available."
            )

    # ── Subscribers ────────────────────────────────────────────────────────

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        self._latest_ee = pose_msg_to_matrix(msg)

    def _on_js(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            self._q_current = np.array(msg.position[:7], dtype=np.float64)

    def _on_delta(self, msg: EEDelta) -> None:
        """A new OpenVLA delta arrived: compute IK and publish joint target."""
        self._compute_and_publish(msg)

    # ── Core IK logic ──────────────────────────────────────────────────────

    def _compute_and_publish(self, delta: EEDelta) -> None:
        if self._latest_ee is None:
            self.get_logger().warn('IK: no EE pose yet, skipping.')
            return
        if self._solver is None:
            self.get_logger().warn('IK: solver not initialised, skipping.')
            return

        q_init = getattr(self, '_q_current', None) or np.zeros(7)
        target_T = delta_to_target(self._latest_ee, delta)

        try:
            q_target = self._solver.solve(
                target_pose=target_T,
                q_init=q_init,
                joint_limits=PANDA_JOINT_LIMITS,
            )
        except IKNoSolutionError as exc:
            self.get_logger().warn(f'IK failed: {exc}')
            return
        except Exception as exc:
            self.get_logger().error(f'IK unexpected error: {exc}')
            return

        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name         = JOINT_NAMES
        out.position     = q_target.tolist()
        self._pub_target.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = IKNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
