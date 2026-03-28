"""Abstract interface for the OpenVLA perception node."""
from abc import ABC, abstractmethod
import numpy as np


class PerceptionBase(ABC):
    """
    Wraps the OpenVLA model: device selection, weight loading,
    and inference from a camera image + EE context.
    """

    @abstractmethod
    def load_model(self, model_id: str, cache_dir: str, device: str) -> None:
        """
        Load OpenVLA weights from HuggingFace Hub or local cache.
        device: 'mps' | 'cpu'
        """
        ...

    @abstractmethod
    def infer(
        self,
        image: np.ndarray,       # HxWx3 uint8 RGB, will be resized to 224x224
        ee_pose: np.ndarray,     # 4x4 float64 homogeneous transform
        task_description: str,   # natural-language prompt
    ) -> tuple[np.ndarray, float]:
        """
        Run one inference step.
        Returns:
            delta_pose: (6,) float64 [dx, dy, dz, droll, dpitch, dyaw]
            gripper_cmd: float64 in [0.0, 1.0]  (0=open, 1=close)
        """
        ...

    @abstractmethod
    def select_device(self) -> str:
        """Return 'mps' if torch.backends.mps.is_available(), else 'cpu'."""
        ...
