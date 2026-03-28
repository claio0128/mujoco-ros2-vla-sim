"""
Concrete OpenVLA perception implementation.

Loads openvla/openvla-7b from HuggingFace, runs inference on an RGB image
and a natural-language task prompt, and returns a (6,) Cartesian delta + gripper.

Device priority: MPS (Apple Silicon) → CPU.
Model is loaded lazily on first infer() call to allow the ROS2 node to start
before weights are downloaded.
"""
from __future__ import annotations

import numpy as np
import torch
import cv2

from .interfaces import PerceptionBase


def _mat_to_vec6(T: np.ndarray) -> list[float]:
    """Flatten a 4×4 pose to the 6-element [x,y,z,roll,pitch,yaw] format
    that OpenVLA's action-token decoder expects as proprioceptive context."""
    from scipy.spatial.transform import Rotation
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler('xyz')
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
            float(rpy[0]),  float(rpy[1]),  float(rpy[2])]


class OpenVLAModel(PerceptionBase):
    """
    Wraps the HuggingFace openvla/openvla-7b model.

    OpenVLA action format (7-dim):
        [dx, dy, dz, droll, dpitch, dyaw, gripper]
    where gripper ∈ [0, 1]  (0 = open, 1 = close).

    The model uses AutoModelForVision2Seq + AutoProcessor.
    Inference flow:
      1. Resize image to 224×224 (model's expected resolution).
      2. Build prompt: "In: What action should the robot take to <task>?\nOut:"
      3. processor(prompt, image) → input tensors on device.
      4. model.generate(...)      → token ids.
      5. processor.decode(...)    → action string.
      6. processor.action_tokenizer.decode_token_ids_to_actions(ids) → float[7].
    """

    _IMG_SIZE = 224

    def __init__(self) -> None:
        self._model     = None
        self._processor = None
        self._device    = self.select_device()

    def select_device(self) -> str:
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_model(self, model_id: str, cache_dir: str, device: str) -> None:
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._device = device if device != "auto" else self.select_device()

        self._processor = AutoProcessor.from_pretrained(
            model_id,
            cache_dir=cache_dir or None,
            trust_remote_code=True,
        )
        self._model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            cache_dir=cache_dir or None,
            torch_dtype=torch.float16 if self._device != "cpu" else torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            attn_implementation="eager",
        ).to(self._device)
        self._model.eval()

    def infer(
        self,
        image: np.ndarray,
        ee_pose: np.ndarray,
        task_description: str,
    ) -> tuple[np.ndarray, float]:
        if self._model is None:
            raise RuntimeError("Call load_model() before infer().")

        # 1. Resize image to 224×224 RGB
        img_resized = cv2.resize(image, (self._IMG_SIZE, self._IMG_SIZE))
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(img_resized)

        # 2. Build prompt
        prompt = f"In: What action should the robot take to {task_description}?\nOut:"

        # 3. Process inputs
        inputs = self._processor(prompt, pil_img).to(
            self._device, dtype=torch.float16 if self._device != "cpu" else torch.float32
        )

        # 4. Generate action tokens
        with torch.inference_mode():
            action_token_ids = self._model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        # 5. Decode to action vector
        action = self._processor.action_tokenizer.decode_token_ids_to_actions(
            action_token_ids[0, -self._processor.action_tokenizer.action_token_begin_idx:].cpu().numpy()
        )
        # action is a numpy array of shape (7,)
        # [dx, dy, dz, droll, dpitch, dyaw, gripper]
        delta  = np.array(action[:6], dtype=np.float64)
        gripper = float(np.clip(action[6], 0.0, 1.0))
        return delta, gripper
