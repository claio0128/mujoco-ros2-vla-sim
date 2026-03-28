"""Abstract interface for the joint command mixer node."""
from abc import ABC, abstractmethod
import numpy as np


class CommandMixerBase(ABC):
    """
    Blends an IK joint position target with V-JEPA 2 velocity corrections
    to produce the final joint position command for the simulator.

    Formula:
        cmd = clamp(ik_target + correction_weight * velocity_correction * dt,
                    joint_min, joint_max)
    """

    @abstractmethod
    def mix(
        self,
        ik_target:           np.ndarray,  # (7,) float64 joint positions (rad)
        velocity_correction: np.ndarray,  # (7,) float64 joint velocities (rad/s)
        q_current:           np.ndarray,  # (7,) float64 current joint positions (rad)
        dt:                  float,       # integration timestep (seconds)
        correction_weight:   float,       # blend weight in [0.0, 1.0]
    ) -> np.ndarray:
        """
        Compute and return the final (7,) float64 joint position command,
        clamped to joint limits.
        """
        ...

    @abstractmethod
    def set_joint_limits(self, limits: np.ndarray) -> None:
        """
        Configure clamping bounds.
        limits: (7, 2) float64 [[min_rad, max_rad], ...]
        """
        ...
