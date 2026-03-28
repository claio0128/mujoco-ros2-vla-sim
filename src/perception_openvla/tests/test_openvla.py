"""Unit tests for perception_openvla — mock PerceptionBase, no model weights required."""
import numpy as np
import pytest
from perception_openvla.interfaces import PerceptionBase


class MockPerception(PerceptionBase):
    def load_model(self, model_id, cache_dir, device): pass
    def infer(self, image, ee_pose, task_description):
        return np.zeros(6), 0.0
    def select_device(self): return "cpu"


def test_mock_implements_interface():
    p = MockPerception()
    p.load_model("openvla/openvla-7b", "~/.cache", "cpu")

def test_infer_output_shapes():
    p = MockPerception()
    delta, gripper = p.infer(np.zeros((224,224,3),dtype=np.uint8), np.eye(4), "pick up the box")
    assert delta.shape == (6,)
    assert 0.0 <= gripper <= 1.0

def test_select_device_returns_string():
    p = MockPerception()
    device = p.select_device()
    assert device in ("mps", "cpu")
