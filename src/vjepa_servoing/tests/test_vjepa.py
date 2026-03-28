"""Unit tests for vjepa_servoing — mock VisualServoingBase, no V-JEPA weights required."""
import numpy as np
import pytest
from vjepa_servoing.interfaces import VisualServoingBase, ServoMode


class MockServoModel(VisualServoingBase):
    def __init__(self):
        self._mode = ServoMode.CLOSED_LOOP
        self._goal_latent = np.zeros(256)

    def load_model(self, weights_path, device): pass
    def encode_frame(self, image): return np.zeros(256, dtype=np.float32)
    def set_goal_frame(self, image): self._goal_latent = self.encode_frame(image)
    def compute_latent_error(self, current_image):
        return float(np.linalg.norm(self.encode_frame(current_image) - self._goal_latent))
    def compute_pd_correction(self, current_image, q_current, kp, kd):
        return np.zeros(7)
    def rollout(self, current_image, q_current, horizon):
        return [np.zeros(7) for _ in range(horizon)]
    def get_mode(self): return self._mode
    def select_device(self): return "cpu"


def test_encode_frame_shape():
    m = MockServoModel()
    z = m.encode_frame(np.zeros((480,640,3), dtype=np.uint8))
    assert z.shape == (256,)

def test_latent_error_zero_for_same_frame():
    m = MockServoModel()
    img = np.zeros((480,640,3), dtype=np.uint8)
    m.set_goal_frame(img)
    assert m.compute_latent_error(img) == pytest.approx(0.0)

def test_rollout_returns_correct_horizon():
    m = MockServoModel()
    actions = m.rollout(np.zeros((480,640,3),dtype=np.uint8), np.zeros(7), horizon=5)
    assert len(actions) == 5
    assert actions[0].shape == (7,)

def test_pd_correction_shape():
    m = MockServoModel()
    corr = m.compute_pd_correction(np.zeros((480,640,3),dtype=np.uint8), np.zeros(7), kp=1.0, kd=0.1)
    assert corr.shape == (7,)

def test_get_mode_returns_servo_mode():
    m = MockServoModel()
    assert isinstance(m.get_mode(), ServoMode)
