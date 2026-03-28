"""Unit tests for mujoco_sim — uses fallback XML, no mujoco_menagerie required."""
import numpy as np
import pytest
from mujoco_sim.interfaces import SimulatorBase
from mujoco_sim.mujoco_simulator import MuJoCoSimulator, _random_obj_params, _OBJ_TYPES


@pytest.fixture(scope="module")
def sim():
    """One simulator shared across tests in this module (faster than per-test)."""
    s = MuJoCoSimulator(img_width=128, img_height=128)
    s.load_scene("nonexistent_path.xml", seed=0)   # triggers fallback XML
    yield s
    s.close()


# ── Interface contract ─────────────────────────────────────────────────────

def test_implements_interface(sim):
    assert isinstance(sim, SimulatorBase)


def test_uses_fallback_when_path_missing(sim):
    assert sim._use_fallback is True


# ── load_scene / model initialisation ─────────────────────────────────────

def test_model_loaded(sim):
    assert sim.model is not None
    assert sim.data  is not None


def test_renderers_initialised(sim):
    assert sim._renderer_l is not None
    assert sim._renderer_r is not None


def test_ee_site_found(sim):
    # The fallback XML defines an ee_site
    assert sim._ee_site_id >= 0


def test_obj_body_found(sim):
    assert sim._obj_body_id >= 0


# ── step ───────────────────────────────────────────────────────────────────

def test_step_advances_time(sim):
    t0 = float(sim.data.time)
    sim.step()
    assert sim.data.time > t0


# ── apply_joint_command ────────────────────────────────────────────────────

def test_apply_joint_command_writes_ctrl(sim):
    cmd = np.array([0.1, -0.2, 0.3, -1.0, 0.5, 1.0, 0.5])
    sim.apply_joint_command(cmd)
    np.testing.assert_allclose(sim.data.ctrl[:7], cmd, atol=1e-9)


def test_apply_joint_command_accepts_any_length(sim):
    sim.apply_joint_command(np.zeros(7))   # should not raise


# ── get_stereo_images ──────────────────────────────────────────────────────

def test_stereo_images_shape(sim):
    left, right = sim.get_stereo_images()
    assert left.shape  == (128, 128, 3)
    assert right.shape == (128, 128, 3)


def test_stereo_images_dtype(sim):
    left, right = sim.get_stereo_images()
    assert left.dtype  == np.uint8
    assert right.dtype == np.uint8


def test_stereo_images_are_copies(sim):
    """Consecutive renders should not alias the same buffer."""
    left1, _ = sim.get_stereo_images()
    left2, _ = sim.get_stereo_images()
    assert left1 is not left2


# ── get_joint_states ───────────────────────────────────────────────────────

def test_joint_states_shape(sim):
    q, dq = sim.get_joint_states()
    assert q.shape  == (7,)
    assert dq.shape == (7,)


def test_joint_states_dtype(sim):
    q, dq = sim.get_joint_states()
    assert q.dtype  == np.float64
    assert dq.dtype == np.float64


# ── get_ee_pose ────────────────────────────────────────────────────────────

def test_ee_pose_shape(sim):
    T = sim.get_ee_pose()
    assert T.shape == (4, 4)


def test_ee_pose_bottom_row(sim):
    T = sim.get_ee_pose()
    np.testing.assert_allclose(T[3, :], [0, 0, 0, 1], atol=1e-9)


def test_ee_pose_rotation_orthogonal(sim):
    R = sim.get_ee_pose()[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-6)


# ── check_grasp_success ────────────────────────────────────────────────────

def test_grasp_not_successful_at_rest(sim):
    assert sim.check_grasp_success(0.10) is False


def test_grasp_returns_bool(sim):
    result = sim.check_grasp_success(0.0)
    assert isinstance(result, bool)


# ── reset ──────────────────────────────────────────────────────────────────

def test_reset_returns_metadata():
    s = MuJoCoSimulator(img_width=64, img_height=64)
    s.load_scene("nonexistent.xml", seed=1)
    meta = s.reset(seed=7)
    assert meta["object_type"] in _OBJ_TYPES + ["unknown"]
    assert meta["actual_seed"] == 7
    assert meta["object_pose"].shape == (4, 4)
    s.close()


def test_reset_deterministic():
    """Same seed → same object type."""
    s = MuJoCoSimulator(img_width=64, img_height=64)
    s.load_scene("nonexistent.xml", seed=0)
    m1 = s.reset(seed=42)
    m2 = s.reset(seed=42)
    assert m1["object_type"] == m2["object_type"]
    s.close()


def test_reset_different_seeds_can_differ():
    """Different seeds should occasionally yield different objects."""
    s = MuJoCoSimulator(img_width=64, img_height=64)
    s.load_scene("nonexistent.xml", seed=0)
    types = {s.reset(seed=i)["object_type"] for i in range(20)}
    assert len(types) > 1, "Expected at least 2 different object types across 20 seeds"
    s.close()


# ── object randomisation helper ────────────────────────────────────────────

def test_random_obj_params_types():
    rng = np.random.default_rng(0)
    for _ in range(30):
        p = _random_obj_params(rng)
        assert p["type"] in _OBJ_TYPES
        assert len(p["pos"]) == 3
        assert p["pos"][2] > 0.04   # on top of table


# ── context manager ────────────────────────────────────────────────────────

def test_context_manager():
    with MuJoCoSimulator(img_width=64, img_height=64) as s:
        s.load_scene("nonexistent.xml", seed=0)
        s.step()
    assert s.model is None   # closed on exit
