"""Unit tests for ik_solver — mock and concrete backends (no URDF required for mock)."""
from __future__ import annotations

import numpy as np
import pytest
from ik_solver.interfaces import IKSolverBase, IKNoSolutionError
from ik_solver.solvers import make_solver, IKPyIKSolver, PinkIKSolver

PANDA_LIMITS = np.array([
    [-2.8973,  2.8973], [-1.7628,  1.7628], [-2.8973,  2.8973],
    [-3.0718, -0.0698], [-2.8973,  2.8973], [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])

HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


# ══════════════════════════════════════════════════════════════════════════════
# Mock solver (no URDF)
# ══════════════════════════════════════════════════════════════════════════════

class MockIKSolver(IKSolverBase):
    def load_robot(self, urdf_path): pass
    def solve(self, target_pose, q_init, joint_limits):
        return np.clip(q_init, joint_limits[:, 0], joint_limits[:, 1])
    def forward_kinematics(self, q):
        return np.eye(4)


class FailingIKSolver(IKSolverBase):
    def load_robot(self, urdf_path): pass
    def solve(self, target_pose, q_init, joint_limits):
        raise IKNoSolutionError("unreachable pose")
    def forward_kinematics(self, q):
        return np.eye(4)


# ── Interface contract ─────────────────────────────────────────────────────

def test_implements_interface():
    assert isinstance(MockIKSolver(), IKSolverBase)


def test_solve_returns_7_joints():
    q = MockIKSolver().solve(np.eye(4), HOME_Q, PANDA_LIMITS)
    assert q.shape == (7,)
    assert q.dtype == np.float64


def test_fk_returns_4x4():
    T = MockIKSolver().forward_kinematics(HOME_Q)
    assert T.shape == (4, 4)


def test_ik_no_solution_raises():
    with pytest.raises(IKNoSolutionError):
        FailingIKSolver().solve(np.eye(4), HOME_Q, PANDA_LIMITS)


# ── factory ────────────────────────────────────────────────────────────────

def test_factory_pink_returns_pink_solver():
    s = make_solver("pink")
    assert isinstance(s, PinkIKSolver)


def test_factory_ikpy_returns_ikpy_solver():
    s = make_solver("ikpy")
    assert isinstance(s, IKPyIKSolver)


def test_factory_unknown_raises():
    with pytest.raises(ValueError):
        make_solver("unknown_backend")


# ── delta_to_target helper (tested via ik_node import) ────────────────────

def test_delta_to_target_translation():
    """Pure translation delta shifts the translation column."""
    from ik_solver.utils import delta_to_target
    from unittest.mock import MagicMock
    # Fake EEDelta without ROS2
    delta = MagicMock()
    delta.dx = 0.1; delta.dy = 0.0; delta.dz = 0.05
    delta.droll = delta.dpitch = delta.dyaw = 0.0

    T = np.eye(4)
    T_target = delta_to_target(T, delta)
    assert float(T_target[0, 3]) == pytest.approx(0.1)
    assert float(T_target[2, 3]) == pytest.approx(0.05)


# ── IKPy FK self-consistency (no URDF needed for the class-level test) ──────

def test_ikpy_fk_requires_load():
    s = IKPyIKSolver()
    with pytest.raises(RuntimeError):
        s.forward_kinematics(np.zeros(7))


def test_pink_fk_requires_load():
    s = PinkIKSolver()
    with pytest.raises(RuntimeError):
        s.forward_kinematics(np.zeros(7))
