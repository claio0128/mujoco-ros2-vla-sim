"""ROS2 node: V-JEPA 2 visual servoing."""
from __future__ import annotations

import rclpy
from rclpy.node import Node

import numpy as np

from sensor_msgs.msg import Image, JointState


def _imgmsg_to_numpy(msg: Image) -> np.ndarray:
    """Convert sensor_msgs/Image (rgb8) to HxWx3 uint8 numpy array (no cv_bridge)."""
    return np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)

from vla_sim_msgs.msg import JointCorrection
from vla_sim_msgs.srv import SetServoMode

from .interfaces import VisualServoingBase, ServoMode
from .vjepa_model import VJEPAModel


class VJEPANode(Node):
    def __init__(self) -> None:
        super().__init__('vjepa_node')

        self.declare_parameter('weights_path',      '~/.cache/vjepa2/vjepa2_vitl.pt')
        self.declare_parameter('latent_threshold',   0.05)
        self.declare_parameter('rollout_horizon',    5)
        self.declare_parameter('pd_kp',              1.0)
        self.declare_parameter('pd_kd',              0.1)
        self.declare_parameter('inference_rate_hz',  5.0)
        self.declare_parameter('device',            'auto')

        self._pub_correction = self.create_publisher(
            JointCorrection, '/vjepa/joint_correction', 10)

        self._sub_img = self.create_subscription(
            Image,      '/camera/left/image_raw', self._on_image, 10)
        self._sub_js  = self.create_subscription(
            JointState, '/joint_states',           self._on_js,   10)

        self._srv_mode = self.create_service(
            SetServoMode, '/set_servo_mode', self._handle_set_mode)

        rate = self.get_parameter('inference_rate_hz').value
        self._timer = self.create_timer(1.0 / rate, self._servo_step)

        self._model: VisualServoingBase = VJEPAModel()
        self._latest_image: np.ndarray | None = None
        self._latest_q:     np.ndarray | None = None   # (7,)
        self._manual_mode:  ServoMode | None  = None   # None = auto

        self._load_model()
        self.get_logger().info('vjepa_node ready')

    def _load_model(self) -> None:
        weights_path = self.get_parameter('weights_path').value
        device       = self.get_parameter('device').value
        try:
            self._model.load_model(weights_path, device)
            self.get_logger().info(
                f"V-JEPA model loaded (device={self._model.select_device()})"
            )
        except Exception as exc:
            self.get_logger().warn(f"V-JEPA model load issue: {exc}")

    # ── Subscribers ────────────────────────────────────────────────────────

    def _on_image(self, msg: Image) -> None:
        self._latest_image = _imgmsg_to_numpy(msg)

    def _on_js(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            self._latest_q = np.array(msg.position[:7], dtype=np.float64)

    # ── Service ───────────────────────────────────────────────────────────

    def _handle_set_mode(
        self,
        request:  SetServoMode.Request,
        response: SetServoMode.Response,
    ) -> SetServoMode.Response:
        mode_str = request.mode.strip().lower()
        mapping  = {
            "closed_loop": ServoMode.CLOSED_LOOP,
            "open_loop":   ServoMode.OPEN_LOOP,
            "auto":        None,
        }
        if mode_str not in mapping:
            response.accepted    = False
            response.active_mode = self._active_mode_str()
            return response

        self._manual_mode = mapping[mode_str]
        if isinstance(self._manual_mode, ServoMode):
            self._model.set_mode(self._manual_mode)

        response.accepted    = True
        response.active_mode = self._active_mode_str()
        self.get_logger().info(f"Servo mode set to: {response.active_mode}")
        return response

    def _active_mode_str(self) -> str:
        if self._manual_mode is None:
            return "auto"
        return self._manual_mode.value

    # ── Servo step timer ───────────────────────────────────────────────────

    def _servo_step(self) -> None:
        if self._latest_image is None:
            return

        q_current = self._latest_q if self._latest_q is not None else np.zeros(7)
        threshold = float(self.get_parameter('latent_threshold').value)
        kp        = float(self.get_parameter('pd_kp').value)
        kd        = float(self.get_parameter('pd_kd').value)
        horizon   = int(self.get_parameter('rollout_horizon').value)

        # Determine mode
        if self._manual_mode is not None:
            mode = self._manual_mode
        else:
            err  = self._model.compute_latent_error(self._latest_image)
            mode = ServoMode.OPEN_LOOP if err < threshold else ServoMode.CLOSED_LOOP

        latent_err = self._model.compute_latent_error(self._latest_image)

        if mode == ServoMode.CLOSED_LOOP:
            correction = self._model.compute_pd_correction(
                self._latest_image, q_current, kp, kd
            )
        else:
            rollout = self._model.rollout(self._latest_image, q_current, horizon)
            correction = rollout[0] if rollout else np.zeros(7)

        # Check for mode transition and log it
        prev_mode = getattr(self, '_prev_mode', None)
        if prev_mode != mode:
            self.get_logger().info(
                f"[vjepa] mode switch: {prev_mode} → {mode.value} "
                f"(latent_err={latent_err:.4f})"
            )
            self._prev_mode = mode

        # Publish correction
        msg = JointCorrection()
        msg.header.stamp         = self.get_clock().now().to_msg()
        msg.velocity_correction  = correction.astype(np.float64).tolist()
        msg.mode                 = mode.value
        msg.latent_error         = float(latent_err)
        self._pub_correction.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VJEPANode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
