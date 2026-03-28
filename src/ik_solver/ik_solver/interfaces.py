"""Abstract interface for the IK solver node."""
from abc import ABC, abstractmethod
import numpy as np


class IKNoSolutionError(Exception):
    """Raised when the IK solver fails to converge."""


class IKSolverBase(ABC):
    """
    Numerical IK: converts a Cartesian EE target (4x4 pose) to
    Franka Panda joint positions.
    """

    @abstractmethod
    def load_robot(self, urdf_path: str) -> None:
        """Initialize kinematic chain from URDF file."""
        ...

    @abstractmethod
    def solve(
        self,
        target_pose: np.ndarray,    # (4, 4) float64 target EE transform in world frame
        q_init: np.ndarray,         # (7,)   current joint positions for warm start
        joint_limits: np.ndarray,   # (7, 2) [[min_rad, max_rad], ...]
    ) -> np.ndarray:
        """
        Solve IK and return (7,) joint positions in radians.
        Raises IKNoSolutionError if the solver fails to converge.
        """
        ...

    @abstractmethod
    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Return (4, 4) EE transform for joint configuration q (7,)."""
        ...
