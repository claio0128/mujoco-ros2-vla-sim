"""ROS2 node: MuJoCo physics simulation."""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import PoseStamped


def _numpy_to_imgmsg(data: np.ndarray, encoding: str = 'rgb8') -> Image:
    """Convert HxWx3 uint8 numpy array to sensor_msgs/Image (no cv_bridge)."""
    msg = Image()
    msg.height   = data.shape[0]
    msg.width    = data.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step     = data.shape[1] * data.shape[2]
    msg.data     = data.tobytes()
    return msg

from vla_sim_msgs.msg import EpisodeStatus
from vla_sim_msgs.srv import ResetEpisode

from .mujoco_simulator import MuJoCoSimulator

JOINT_NAMES = [
    'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
    'panda_joint5', 'panda_joint6', 'panda_joint7',
]


class SimNode(Node):
    def __init__(self):
        super().__init__('sim_node')

        self.declare_parameter('mjcf_path',              'assets/mujoco_menagerie/franka_fr3/scene.xml')
        self.declare_parameter('image_rate_hz',          30.0)
        self.declare_parameter('state_rate_hz',         100.0)
        self.declare_parameter('camera_left_name',      'left_camera')
        self.declare_parameter('camera_right_name',     'right_camera')
        self.declare_parameter('image_width',            640)
        self.declare_parameter('image_height',           480)
        self.declare_parameter('grasp_height_threshold', 0.10)
        self.declare_parameter('episode_seed',           42)

        cam_left    = self.get_parameter('camera_left_name').value
        cam_right   = self.get_parameter('camera_right_name').value
        img_w       = self.get_parameter('image_width').value
        img_h       = self.get_parameter('image_height').value
        mjcf_path   = self.get_parameter('mjcf_path').value
        seed        = self.get_parameter('episode_seed').value

        self._sim = MuJoCoSimulator(
            cam_left=cam_left, cam_right=cam_right,
            img_width=img_w,   img_height=img_h,
        )
        self._sim.load_scene(mjcf_path, seed=seed)
        self.get_logger().info(
            f'Scene loaded (fallback={self._sim._use_fallback})'
        )

        # Publishers
        self._pub_left  = self.create_publisher(Image,         '/camera/left/image_raw',  10)
        self._pub_right = self.create_publisher(Image,         '/camera/right/image_raw', 10)
        self._pub_js    = self.create_publisher(JointState,    '/joint_states',            10)
        self._pub_ee    = self.create_publisher(PoseStamped,   '/ee_pose',                 10)
        self._pub_ep    = self.create_publisher(EpisodeStatus, '/episode_status',          10)

        # Subscriber
        self._sub_cmd = self.create_subscription(
            JointState, '/joint_position_cmd', self._on_joint_cmd, 10)

        # Service
        self._srv_reset = self.create_service(
            ResetEpisode, '/reset_episode', self._handle_reset)

        # Timers
        state_dt = 1.0 / self.get_parameter('state_rate_hz').value
        img_dt   = 1.0 / self.get_parameter('image_rate_hz').value
        self._timer_phys  = self.create_timer(state_dt, self._physics_step)
        self._timer_state = self.create_timer(state_dt, self._publish_states)
        self._timer_img   = self.create_timer(img_dt,   self._publish_images)
        self._timer_ep    = self.create_timer(1.0,      self._publish_episode)

        self._episode_start  = self.get_clock().now()
        self.get_logger().info('sim_node ready')

    # ── Physics step (100 Hz) ─────────────────────────────────────────────────

    def _physics_step(self) -> None:
        self._sim.step()

    # ── Subscriber ────────────────────────────────────────────────────────────

    def _on_joint_cmd(self, msg: JointState) -> None:
        if len(msg.position) == 0:
            return
        if len(msg.name) == 0:
            cmd = np.array(msg.position, dtype=np.float64)
        else:
            cmd = np.zeros(7, dtype=np.float64)
            for i, name in enumerate(msg.name):
                if name in JOINT_NAMES and i < len(msg.position):
                    cmd[JOINT_NAMES.index(name)] = msg.position[i]
        self._sim.apply_joint_command(cmd)

    # ── Service ───────────────────────────────────────────────────────────────

    def _handle_reset(
        self,
        request:  ResetEpisode.Request,
        response: ResetEpisode.Response,
    ) -> ResetEpisode.Response:
        seed = int(request.seed) if hasattr(request, 'seed') else 0
        try:
            meta = self._sim.reset(seed)
            self._episode_start = self.get_clock().now()
            response.success     = True
            response.object_type = meta['object_type']
            response.actual_seed = meta['actual_seed']

            T  = meta['object_pose']
            ps = PoseStamped()
            ps.header.stamp    = self.get_clock().now().to_msg()
            ps.header.frame_id = 'world'
            ps.pose.position.x = float(T[0, 3])
            ps.pose.position.y = float(T[1, 3])
            ps.pose.position.z = float(T[2, 3])
            quat = Rotation.from_matrix(T[:3, :3]).as_quat()
            ps.pose.orientation.x = float(quat[0])
            ps.pose.orientation.y = float(quat[1])
            ps.pose.orientation.z = float(quat[2])
            ps.pose.orientation.w = float(quat[3])
            response.object_pose = ps

            self.get_logger().info(
                f"Episode reset: seed={seed} obj={meta['object_type']}"
            )
        except Exception as exc:
            self.get_logger().error(f'Reset failed: {exc}')
            response.success = False
        return response

    # ── Timer callbacks ───────────────────────────────────────────────────────

    def _publish_images(self) -> None:
        try:
            left_rgb, right_rgb = self._sim.get_stereo_images()
        except Exception as exc:
            self.get_logger().error(f'Render failed: {exc}')
            return
        stamp = self.get_clock().now().to_msg()
        left_msg                  = _numpy_to_imgmsg(left_rgb,  'rgb8')
        left_msg.header.stamp     = stamp
        left_msg.header.frame_id  = 'left_camera'
        right_msg                 = _numpy_to_imgmsg(right_rgb, 'rgb8')
        right_msg.header.stamp    = stamp
        right_msg.header.frame_id = 'right_camera'
        self._pub_left.publish(left_msg)
        self._pub_right.publish(right_msg)

    def _publish_states(self) -> None:
        qpos, qvel = self._sim.get_joint_states()
        stamp = self.get_clock().now().to_msg()

        js              = JointState()
        js.header.stamp = stamp
        js.name         = JOINT_NAMES
        js.position     = qpos.tolist()
        js.velocity     = qvel.tolist()
        js.effort       = [0.0] * 7
        self._pub_js.publish(js)

        T  = self._sim.get_ee_pose()
        ps = PoseStamped()
        ps.header.stamp    = stamp
        ps.header.frame_id = 'world'
        ps.pose.position.x = float(T[0, 3])
        ps.pose.position.y = float(T[1, 3])
        ps.pose.position.z = float(T[2, 3])
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()
        ps.pose.orientation.x = float(quat[0])
        ps.pose.orientation.y = float(quat[1])
        ps.pose.orientation.z = float(quat[2])
        ps.pose.orientation.w = float(quat[3])
        self._pub_ee.publish(ps)

    def _publish_episode(self) -> None:
        threshold = float(self.get_parameter('grasp_height_threshold').value)
        elapsed_s = (self.get_clock().now() - self._episode_start).nanoseconds * 1e-9
        ep = EpisodeStatus()
        ep.success          = self._sim.check_grasp_success(threshold)
        ep.elapsed_time_sec = float(elapsed_s)
        ep.episode_seed     = int(self.get_parameter('episode_seed').value)
        if self._sim._cur_obj:
            ep.object_type  = self._sim._cur_obj['type']
        self._pub_ep.publish(ep)

    def destroy_node(self) -> None:
        self._sim.close()
        super().destroy_node()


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
