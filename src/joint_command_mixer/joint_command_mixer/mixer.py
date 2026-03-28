"""Concrete implementation of CommandMixerBase."""
import numpy as np
from .interfaces import CommandMixerBase

# Franka Panda default joint limits (radians)
PANDA_JOINT_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
], dtype=np.float64)


class CommandMixer(CommandMixerBase):
    """
    Blends an IK joint position target with V-JEPA 2 velocity corrections.

    cmd = clamp(ik_target + correction_weight * velocity_correction * dt,
                joint_min, joint_max)
    """

    def __init__(self) -> None:
        self._limits: np.ndarray = PANDA_JOINT_LIMITS.copy()

    def set_joint_limits(self, limits: np.ndarray) -> None:
        limits = np.asarray(limits, dtype=np.float64)
        if limits.shape != (7, 2):
            raise ValueError(f"joint limits must be (7, 2), got {limits.shape}")
        self._limits = limits.copy()

    def mix(
        self,
        ik_target: np.ndarray,
        velocity_correction: np.ndarray,
        q_current: np.ndarray,
        dt: float,
        correction_weight: float,
    ) -> np.ndarray:
        ik_target          = np.asarray(ik_target,          dtype=np.float64)
        velocity_correction = np.asarray(velocity_correction, dtype=np.float64)

        if ik_target.shape != (7,):
            raise ValueError(f"ik_target must be (7,), got {ik_target.shape}")
        if velocity_correction.shape != (7,):
            raise ValueError(f"velocity_correction must be (7,), got {velocity_correction.shape}")
        if not (0.0 <= correction_weight <= 1.0):
            raise ValueError(f"correction_weight must be in [0,1], got {correction_weight}")

        cmd = ik_target + correction_weight * velocity_correction * dt
        return np.clip(cmd, self._limits[:, 0], self._limits[:, 1])
