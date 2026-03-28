"""Unit tests for joint_command_mixer — no ROS2 required."""
import numpy as np
import pytest
from joint_command_mixer.interfaces import CommandMixerBase
from joint_command_mixer.mixer import CommandMixer, PANDA_JOINT_LIMITS


def make_mixer() -> CommandMixer:
    return CommandMixer()


# ── Interface contract ─────────────────────────────────────────────────────

def test_implements_interface():
    assert isinstance(make_mixer(), CommandMixerBase)


# ── mix() shape and dtype ──────────────────────────────────────────────────

def test_mix_output_shape():
    cmd = make_mixer().mix(np.zeros(7), np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.3)
    assert cmd.shape == (7,)
    assert cmd.dtype == np.float64


# ── mix() correctness ─────────────────────────────────────────────────────

def test_mix_zero_correction_equals_ik_target():
    ik = np.array([0.1, -0.2, 0.3, -1.0, 0.5, 1.0, 0.0])
    cmd = make_mixer().mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.3)
    np.testing.assert_allclose(cmd, ik)


def test_mix_applies_correction():
    ik   = np.zeros(7)
    corr = np.ones(7)
    cmd  = make_mixer().mix(ik, corr, np.zeros(7), dt=0.2, correction_weight=1.0)
    expected = np.clip(np.ones(7) * 0.2, PANDA_JOINT_LIMITS[:,0], PANDA_JOINT_LIMITS[:,1])
    np.testing.assert_allclose(cmd, expected)


def test_mix_weight_scales_correction():
    # Use a safe ik_target already within limits to avoid clamping distorting the ratio
    ik   = np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.0, 0.0])  # joint4 well within [-3.07, -0.07]
    corr = np.ones(7) * 0.1
    cmd_full = make_mixer().mix(ik, corr, np.zeros(7), dt=0.1, correction_weight=1.0)
    cmd_half = make_mixer().mix(ik, corr, np.zeros(7), dt=0.1, correction_weight=0.5)
    # Only compare joints not at a limit boundary
    np.testing.assert_allclose(cmd_half[0], cmd_full[0] * 0.5 + ik[0] * 0.5, atol=1e-9)


def test_mix_dt_scales_correction():
    ik   = np.zeros(7)
    corr = np.array([0.1, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0])
    cmd_1  = make_mixer().mix(ik, corr, np.zeros(7), dt=1.0, correction_weight=1.0)
    cmd_05 = make_mixer().mix(ik, corr, np.zeros(7), dt=0.5, correction_weight=1.0)
    np.testing.assert_allclose(cmd_05, cmd_1 * 0.5, atol=1e-9)


# ── Clamping to joint limits ───────────────────────────────────────────────

def test_mix_clamps_above_max():
    ik  = np.full(7, 10.0)
    cmd = make_mixer().mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.0)
    assert np.all(cmd <= PANDA_JOINT_LIMITS[:, 1])


def test_mix_clamps_below_min():
    ik  = np.full(7, -10.0)
    cmd = make_mixer().mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.0)
    assert np.all(cmd >= PANDA_JOINT_LIMITS[:, 0])


def test_mix_within_limits_unchanged():
    # joint4 min is -0.0698 — use a target that is already within all limits
    ik = np.array([0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0])
    cmd = make_mixer().mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.0)
    np.testing.assert_allclose(cmd, ik)


# ── set_joint_limits ───────────────────────────────────────────────────────

def test_set_joint_limits_respected():
    m = make_mixer()
    tight = np.array([[-0.1, 0.1]] * 7, dtype=np.float64)
    m.set_joint_limits(tight)
    ik  = np.full(7, 1.0)
    cmd = m.mix(ik, np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.0)
    assert np.all(cmd <= 0.1)
    assert np.all(cmd >= -0.1)


def test_set_joint_limits_wrong_shape_raises():
    m = make_mixer()
    with pytest.raises(ValueError):
        m.set_joint_limits(np.zeros((6, 2)))


# ── Input validation ───────────────────────────────────────────────────────

def test_mix_wrong_ik_shape_raises():
    with pytest.raises(ValueError):
        make_mixer().mix(np.zeros(6), np.zeros(7), np.zeros(7), dt=0.2, correction_weight=0.3)


def test_mix_wrong_correction_shape_raises():
    with pytest.raises(ValueError):
        make_mixer().mix(np.zeros(7), np.zeros(6), np.zeros(7), dt=0.2, correction_weight=0.3)


def test_mix_invalid_weight_raises():
    with pytest.raises(ValueError):
        make_mixer().mix(np.zeros(7), np.zeros(7), np.zeros(7), dt=0.2, correction_weight=1.5)
