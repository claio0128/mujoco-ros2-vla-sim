"""Abstract interface for the MuJoCo simulation node."""
from abc import ABC, abstractmethod
import numpy as np


class SimulatorBase(ABC):
    """
    Owns the MuJoCo model/data lifecycle, scene construction,
    physics stepping, and ROS2 I/O for the simulation.
    """

    @abstractmethod
    def load_scene(self, mjcf_path: str, seed: int) -> None:
        """Load MJCF, place tabletop, randomize object type/pose/color."""
        ...

    @abstractmethod
    def step(self) -> None:
        """Advance physics by one timestep (mj_step)."""
        ...

    @abstractmethod
    def apply_joint_command(self, positions: np.ndarray) -> None:
        """
        Write position targets into MuJoCo ctrl array.
        positions: (7,) float64 joint positions in radians.
        """
        ...

    @abstractmethod
    def get_stereo_images(self) -> tuple[np.ndarray, np.ndarray]:
        """Render and return (left_rgb, right_rgb) as HxWx3 uint8."""
        ...

    @abstractmethod
    def get_joint_states(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (qpos, qvel) for the 7 Panda arm joints."""
        ...

    @abstractmethod
    def get_ee_pose(self) -> np.ndarray:
        """Return 4x4 homogeneous EE transform in world frame (float64)."""
        ...

    @abstractmethod
    def check_grasp_success(self, height_threshold: float) -> bool:
        """Return True if grasped object centroid > height_threshold (metres)."""
        ...

    @abstractmethod
    def reset(self, seed: int) -> dict:
        """
        Re-randomize scene. Returns metadata:
            {"object_type": str, "object_pose": np.ndarray (4x4), "actual_seed": int}
        """
        ...
