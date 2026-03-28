"""Unit tests for mujoco_sim — uses mock SimulatorBase, no MuJoCo required."""
import numpy as np
import pytest
from mujoco_sim.interfaces import SimulatorBase


class MockSimulator(SimulatorBase):
    def load_scene(self, mjcf_path, seed): pass
    def step(self): pass
    def apply_joint_command(self, positions): pass
    def get_stereo_images(self): return np.zeros((480,640,3),dtype=np.uint8), np.zeros((480,640,3),dtype=np.uint8)
    def get_joint_states(self): return np.zeros(7), np.zeros(7)
    def get_ee_pose(self): return np.eye(4)
    def check_grasp_success(self, threshold): return False
    def reset(self, seed): return {"object_type": "box", "object_pose": np.eye(4), "actual_seed": seed}


def test_mock_implements_interface():
    sim = MockSimulator()
    sim.load_scene("dummy.xml", seed=0)

def test_reset_returns_metadata():
    sim = MockSimulator()
    meta = sim.reset(seed=7)
    assert meta["object_type"] in ("box", "sphere", "cylinder")
    assert meta["actual_seed"] == 7

def test_get_stereo_images_shape():
    sim = MockSimulator()
    left, right = sim.get_stereo_images()
    assert left.shape == (480, 640, 3)
    assert right.shape == (480, 640, 3)

def test_get_ee_pose_is_4x4():
    sim = MockSimulator()
    assert sim.get_ee_pose().shape == (4, 4)

def test_get_joint_states_length():
    sim = MockSimulator()
    q, dq = sim.get_joint_states()
    assert len(q) == 7
    assert len(dq) == 7
