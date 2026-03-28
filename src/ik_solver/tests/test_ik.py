"""Unit tests for ik_solver — mock IKSolverBase, no robot model required."""
import numpy as np
import pytest
from ik_solver.interfaces import IKSolverBase, IKNoSolutionError

PANDA_LIMITS = np.array([
    [-2.8973,  2.8973], [-1.7628,  1.7628], [-2.8973,  2.8973],
    [-3.0718, -0.0698], [-2.8973,  2.8973], [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])


class MockIKSolver(IKSolverBase):
    def load_robot(self, urdf_path): pass
    def solve(self, target_pose, q_init, joint_limits):
        return np.zeros(7)
    def forward_kinematics(self, q):
        return np.eye(4)


class FailingIKSolver(IKSolverBase):
    def load_robot(self, urdf_path): pass
    def solve(self, target_pose, q_init, joint_limits):
        raise IKNoSolutionError("unreachable pose")
    def forward_kinematics(self, q):
        return np.eye(4)


def test_solve_returns_7_joints():
    solver = MockIKSolver()
    q = solver.solve(np.eye(4), np.zeros(7), PANDA_LIMITS)
    assert q.shape == (7,)

def test_fk_returns_4x4():
    solver = MockIKSolver()
    T = solver.forward_kinematics(np.zeros(7))
    assert T.shape == (4, 4)

def test_ik_no_solution_raises():
    solver = FailingIKSolver()
    with pytest.raises(IKNoSolutionError):
        solver.solve(np.eye(4), np.zeros(7), PANDA_LIMITS)
