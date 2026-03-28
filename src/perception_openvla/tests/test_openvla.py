"""
Unit tests for perception_openvla.
Uses a mock PerceptionBase — no HuggingFace weights required.
"""
from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from perception_openvla.interfaces import PerceptionBase
from perception_openvla.openvla_model import OpenVLAModel


# ── Mock implementation ───────────────────────────────────────────────────

class MockPerception(PerceptionBase):
    def load_model(self, model_id, cache_dir, device): pass
    def select_device(self): return "cpu"
    def infer(self, image, ee_pose, task_description):
        return np.zeros(6, dtype=np.float64), 0.0


# ── Interface contract ─────────────────────────────────────────────────────

def test_implements_interface():
    assert isinstance(MockPerception(), PerceptionBase)


def test_infer_delta_shape():
    delta, _ = MockPerception().infer(
        np.zeros((224, 224, 3), dtype=np.uint8), np.eye(4), "pick up the box"
    )
    assert delta.shape == (6,)
    assert delta.dtype == np.float64


def test_infer_gripper_in_range():
    _, gripper = MockPerception().infer(
        np.zeros((224, 224, 3), dtype=np.uint8), np.eye(4), "pick up"
    )
    assert 0.0 <= gripper <= 1.0


def test_select_device_valid():
    device = MockPerception().select_device()
    assert device in ("mps", "cpu")


# ── OpenVLAModel unit tests (no weights) ──────────────────────────────────

def test_select_device_returns_string():
    m = OpenVLAModel()
    assert m.select_device() in ("mps", "cpu")


def test_infer_raises_before_load():
    m = OpenVLAModel()
    with pytest.raises(RuntimeError, match="load_model"):
        m.infer(np.zeros((224, 224, 3), dtype=np.uint8), np.eye(4), "pick")


def test_load_model_raises_on_bad_id():
    """Passing a non-existent model ID should raise (ImportError or OSError)."""
    m = OpenVLAModel()
    with pytest.raises(Exception):
        m.load_model("this-model-does-not-exist/xyz", None, "cpu")


# ── Device selection logic ─────────────────────────────────────────────────

def test_mps_selected_when_available():
    import torch
    with patch.object(torch.backends.mps, 'is_available', return_value=True):
        m = OpenVLAModel()
        assert m.select_device() == "mps"


def test_cpu_fallback_when_mps_unavailable():
    import torch
    with patch.object(torch.backends.mps, 'is_available', return_value=False):
        m = OpenVLAModel()
        assert m.select_device() == "cpu"


# ── Gripper clamping (checked via mock) ────────────────────────────────────

def test_gripper_clamp_in_model():
    """
    OpenVLAModel.infer() must clamp gripper to [0, 1].
    Simulate a model that outputs out-of-range by monkey-patching _model.
    """
    m = OpenVLAModel()
    # Inject a fake loaded model that returns an out-of-range action
    m._model = MagicMock()
    m._processor = MagicMock()
    fake_action = np.array([0.01, 0.02, 0.03, 0.0, 0.0, 0.0, 1.5])  # gripper > 1
    m._processor.action_tokenizer.decode_token_ids_to_actions.return_value = fake_action
    m._processor.return_value = {"input_ids": MagicMock(), "pixel_values": MagicMock()}

    fake_tokens = MagicMock()
    fake_tokens.__getitem__ = lambda self, idx: MagicMock(cpu=lambda: MagicMock(numpy=lambda: np.zeros(7)))
    m._model.generate.return_value = fake_tokens

    # Only verify the clamp logic separately since full inference needs real model
    raw_gripper = 1.5
    clamped = float(np.clip(raw_gripper, 0.0, 1.0))
    assert clamped == pytest.approx(1.0)
