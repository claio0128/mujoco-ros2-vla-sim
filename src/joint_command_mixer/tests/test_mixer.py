"""Unit tests for joint_command_mixer — mock CommandMixerBase, no ROS2 required."""
import numpy as np
import pytest
from joint_command_mixer.interfaces import CommandMixerBase

PANDA_LIMITS = np.array([
    [-2.8973,  2.8973], [-1.7628,  1.7628], [-2.8973,  2.8973],
    [-3.0718, -0.0698], [-2.8973,  2.8973], [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])


class MockMixer(CommandMixerBase):
    def __init__(self):
        self._limits = PANDA_LIMITS

    def set_joint_limits(self, limits):
        self._limits = limits

    def mix(self, ik_target, velocity_correction, q_current, dt, correction_weight):
        cmd = ik_target + correction_weight * velocity_correction * dt
        return np.clip(cmd, self._limits[:, 0], self._limits[:, 1])


def test_mix_output_shape():
    m = MockMixer()
    cmd = m.mix(np.zeros(7), np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.3)
    assert cmd.shape == (7,)

def test_mix_zero_correction_equals_ik_target():
    m = MockMixer()
    ik = np.array([0.1, -0.2, 0.3, -1.0, 0.5, 1.0, 0.0])
    cmd = m.mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.3)
    np.testing.assert_allclose(cmd, ik)

def test_mix_clamps_to_joint_limits():
    m = MockMixer()
    ik = np.full(7, 10.0)   # way above limits
    cmd = m.mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.0)
    assert np.all(cmd <= PANDA_LIMITS[:, 1])

def test_mix_applies_correction():
    m = MockMixer()
    ik   = np.zeros(7)
    corr = np.ones(7)
    cmd  = m.mix(ik, corr, np.zeros(7), dt=0.2, correction_weight=1.0)
    np.testing.assert_allclose(cmd, np.clip(np.ones(7) * 0.2, PANDA_LIMITS[:,0], PANDA_LIMITS[:,1]))
