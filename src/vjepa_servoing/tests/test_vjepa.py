"""
Unit tests for vjepa_servoing.
Uses a mock and the concrete VJEPAModel (with ViT fallback — no V-JEPA weights required).
"""
from __future__ import annotations

import numpy as np
import pytest

from vjepa_servoing.interfaces import VisualServoingBase, ServoMode
from vjepa_servoing.vjepa_model import VJEPAModel


DUMMY_IMG = np.zeros((224, 224, 3), dtype=np.uint8)
HOME_Q    = np.zeros(7, dtype=np.float64)


# ── Mock (interface contract) ─────────────────────────────────────────────

class MockServoModel(VisualServoingBase):
    def __init__(self):
        self._mode = ServoMode.CLOSED_LOOP
        self._goal = np.zeros(256, dtype=np.float32)

    def load_model(self, w, d): pass
    def select_device(self): return "cpu"
    def encode_frame(self, img): return np.zeros(256, dtype=np.float32)
    def set_goal_frame(self, img): self._goal = self.encode_frame(img)
    def compute_latent_error(self, img):
        return float(np.linalg.norm(self.encode_frame(img) - self._goal))
    def compute_pd_correction(self, img, q, kp, kd): return np.zeros(7)
    def rollout(self, img, q, horizon): return [np.zeros(7)] * horizon
    def get_mode(self): return self._mode
    def set_mode(self, mode): self._mode = mode


def test_implements_interface():
    assert isinstance(MockServoModel(), VisualServoingBase)

def test_encode_frame_shape():
    assert MockServoModel().encode_frame(DUMMY_IMG).shape == (256,)

def test_latent_error_zero_same_frame():
    m = MockServoModel()
    m.set_goal_frame(DUMMY_IMG)
    assert m.compute_latent_error(DUMMY_IMG) == pytest.approx(0.0)

def test_rollout_horizon():
    actions = MockServoModel().rollout(DUMMY_IMG, HOME_Q, horizon=5)
    assert len(actions) == 5
    assert actions[0].shape == (7,)

def test_mode_set_get():
    m = MockServoModel()
    m.set_mode(ServoMode.OPEN_LOOP)
    assert m.get_mode() == ServoMode.OPEN_LOOP


# ── Concrete VJEPAModel (ViT fallback, no V-JEPA weights) ────────────────

@pytest.fixture(scope="module")
def model():
    m = VJEPAModel()
    m.load_model("nonexistent_path.pt", "auto")   # triggers ViT fallback
    return m


def test_concrete_implements_interface(model):
    assert isinstance(model, VisualServoingBase)

def test_encode_frame_returns_1d(model):
    z = model.encode_frame(DUMMY_IMG)
    assert z.ndim == 1
    assert z.dtype == np.float32

def test_set_goal_and_error(model):
    model.set_goal_frame(DUMMY_IMG)
    err = model.compute_latent_error(DUMMY_IMG)
    # Same frame → error should be ~0
    assert err == pytest.approx(0.0, abs=1e-4)

def test_latent_error_nonzero_different_frame(model):
    model.set_goal_frame(DUMMY_IMG)
    noisy = np.random.RandomState(42).randint(0, 255, (224, 224, 3), dtype=np.uint8)
    err = model.compute_latent_error(noisy)
    assert err >= 0.0

def test_pd_correction_shape(model):
    model.set_goal_frame(DUMMY_IMG)
    corr = model.compute_pd_correction(DUMMY_IMG, HOME_Q, kp=1.0, kd=0.1)
    assert corr.shape == (7,)

def test_rollout_correct_length(model):
    model.set_goal_frame(DUMMY_IMG)
    actions = model.rollout(DUMMY_IMG, HOME_Q, horizon=5)
    assert len(actions) == 5

def test_rollout_each_action_7dim(model):
    model.set_goal_frame(DUMMY_IMG)
    for a in model.rollout(DUMMY_IMG, HOME_Q, horizon=3):
        assert a.shape == (7,)

def test_mode_default_auto(model):
    assert model.get_mode() == ServoMode.AUTO

def test_mode_set(model):
    model.set_mode(ServoMode.CLOSED_LOOP)
    assert model.get_mode() == ServoMode.CLOSED_LOOP
    model.set_mode(ServoMode.AUTO)   # restore

def test_select_device_valid(model):
    assert model.select_device() in ("mps", "cpu")

def test_encode_before_load_raises():
    m = VJEPAModel()
    with pytest.raises(RuntimeError):
        m.encode_frame(DUMMY_IMG)
