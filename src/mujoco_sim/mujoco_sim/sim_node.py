"""ROS2 node: MuJoCo physics simulation."""
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

import numpy as np

from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge

from vla_sim_msgs.msg import EpisodeStatus
from vla_sim_msgs.srv import ResetEpisode

from .interfaces import SimulatorBase


class SimNode(Node):
    def __init__(self):
        super().__init__('sim_node')

        # Parameters
        self.declare_parameter('mjcf_path', 'assets/mujoco_menagerie/franka_fr3/scene.xml')
        self.declare_parameter('image_rate_hz', 30.0)
        self.declare_parameter('state_rate_hz', 100.0)
        self.declare_parameter('camera_left_name', 'left_camera')
        self.declare_parameter('camera_right_name', 'right_camera')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('grasp_height_threshold', 0.1)
        self.declare_parameter('episode_seed', 42)

        # Publishers
        self._pub_left  = self.create_publisher(Image,        '/camera/left/image_raw',  10)
        self._pub_right = self.create_publisher(Image,        '/camera/right/image_raw', 10)
        self._pub_js    = self.create_publisher(JointState,   '/joint_states',            10)
        self._pub_ee    = self.create_publisher(PoseStamped,  '/ee_pose',                 10)
        self._pub_ep    = self.create_publisher(EpisodeStatus,'/episode_status',          10)

        # Subscriber
        self._sub_cmd = self.create_subscription(
            JointState, '/joint_position_cmd', self._on_joint_cmd, 10)

        # Service
        self._srv_reset = self.create_service(
            ResetEpisode, '/reset_episode', self._handle_reset)

        # Timers
        img_period   = 1.0 / self.get_parameter('image_rate_hz').value
        state_period = 1.0 / self.get_parameter('state_rate_hz').value
        self._timer_img   = self.create_timer(img_period,   self._publish_images)
        self._timer_state = self.create_timer(state_period, self._publish_states)
        self._timer_ep    = self.create_timer(1.0,          self._publish_episode)

        self._bridge = CvBridge()
        self._sim: SimulatorBase | None = None
        self._episode_start = self.get_clock().now()

        self.get_logger().info('sim_node ready (stub — awaiting implementation)')

    # ── Callbacks ──────────────────────────────────────────────────────────

    def _on_joint_cmd(self, msg: JointState) -> None:
        raise NotImplementedError

    def _handle_reset(
        self, request: ResetEpisode.Request, response: ResetEpisode.Response
    ) -> ResetEpisode.Response:
        raise NotImplementedError

    def _publish_images(self) -> None:
        raise NotImplementedError

    def _publish_states(self) -> None:
        raise NotImplementedError

    def _publish_episode(self) -> None:
        raise NotImplementedError


def main(args=None):
    rclpy.init(args=args)
    node = SimNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
