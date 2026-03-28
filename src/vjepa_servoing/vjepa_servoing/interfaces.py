"""Abstract interface for the V-JEPA 2 visual servoing node."""
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np


class ServoMode(Enum):
    CLOSED_LOOP = "closed_loop"
    OPEN_LOOP   = "open_loop"
    AUTO        = "auto"


class VisualServoingBase(ABC):
    """
    V-JEPA 2 visual servoing: encodes frames into latent space,
    computes latent error, and drives a PD controller (closed-loop)
    or world-model rollout (open-loop) to produce joint velocity corrections.
    """

    @abstractmethod
    def load_model(self, weights_path: str, device: str) -> None:
        """
        Load V-JEPA 2 encoder and predictor weights.
        device: 'mps' | 'cpu'
        """
        ...

    @abstractmethod
    def encode_frame(self, image: np.ndarray) -> np.ndarray:
        """
        Encode a single HxWx3 uint8 frame into a latent vector.
        Returns: (D,) float32 latent representation.
        """
        ...

    @abstractmethod
    def set_goal_frame(self, image: np.ndarray) -> None:
        """Encode and store the goal frame latent for error computation."""
        ...

    @abstractmethod
    def compute_latent_error(self, current_image: np.ndarray) -> float:
        """
        Encode current_image and compute L2 distance to stored goal latent.
        Used to decide mode switching (threshold = latent_threshold param).
        """
        ...

    @abstractmethod
    def compute_pd_correction(
        self,
        current_image: np.ndarray,
        q_current: np.ndarray,  # (7,) joint positions
        kp: float,
        kd: float,
    ) -> np.ndarray:
        """
        Closed-loop: compute (7,) joint velocity corrections (rad/s)
        via PD control on latent error gradient.
        """
        ...

    @abstractmethod
    def rollout(
        self,
        current_image: np.ndarray,
        q_current: np.ndarray,  # (7,) joint positions
        horizon: int,
    ) -> list[np.ndarray]:
        """
        Open-loop: predict `horizon` action steps from the world model.
        Returns list of (7,) joint velocity arrays (rad/s), one per step.
        """
        ...

    @abstractmethod
    def get_mode(self) -> ServoMode:
        """Return the current active servo mode."""
        ...

    @abstractmethod
    def select_device(self) -> str:
        """Return 'mps' if torch.backends.mps.is_available(), else 'cpu'."""
        ...
