"""
MuJoCoSimulator — concrete implementation of SimulatorBase for Franka Panda.

Works with or without the actual mujoco_menagerie MJCF:
  - If mjcf_path exists on disk → mujoco.MjModel.from_xml_path(mjcf_path)
  - Otherwise                   → self-contained fallback XML (7-joint arm)
"""
from __future__ import annotations

import os
import textwrap
from typing import Optional

import numpy as np
import mujoco

from .interfaces import SimulatorBase


# ── Fallback MJCF template ────────────────────────────────────────────────────

def _build_fallback_xml(
    obj_type: str,
    obj_size: str,
    obj_rgba: str,
    obj_pos:  str,
    cam_width:  int = 640,
    cam_height: int = 480,
) -> str:
    """Return a self-contained MJCF XML for a Franka-like 7-DOF arm scene."""
    return textwrap.dedent(f"""\
    <mujoco model="panda_fallback">
      <option timestep="0.002" gravity="0 0 -9.81"/>
      <visual>
        <global offwidth="{cam_width}" offheight="{cam_height}"/>
      </visual>
      <worldbody>
        <geom name="table_top" type="box"
              size="0.4 0.4 0.02" pos="0.5 0 0.02"
              rgba="0.82 0.71 0.55 1" contype="1" conaffinity="1"/>
        <body name="panda_link0" pos="0.5 0 0.04">
          <joint name="joint1" type="hinge" axis="0 0 1"
                 range="-2.8973 2.8973" damping="1.0"/>
          <geom type="cylinder" size="0.055 0.06" rgba="0.65 0.65 0.65 1"/>
          <body name="panda_link1" pos="0 0 0.12">
            <joint name="joint2" type="hinge" axis="0 1 0"
                   range="-1.7628 1.7628" damping="1.0"/>
            <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
            <body name="panda_link2" pos="0 -0.316 0.0825">
              <joint name="joint3" type="hinge" axis="0 0 1"
                     range="-2.8973 2.8973" damping="0.5"/>
              <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
              <body name="panda_link3" pos="0.0825 0.316 0">
                <joint name="joint4" type="hinge" axis="0 1 0"
                       range="-3.0718 -0.0698" damping="0.5"/>
                <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
                <body name="panda_link4" pos="-0.0825 0 0">
                  <joint name="joint5" type="hinge" axis="0 0 1"
                         range="-2.8973 2.8973" damping="0.3"/>
                  <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
                  <body name="panda_link5" pos="0 0.384 0">
                    <joint name="joint6" type="hinge" axis="0 1 0"
                           range="-0.0175 3.7525" damping="0.3"/>
                    <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
                    <body name="panda_link6" pos="0.088 0 0">
                      <joint name="joint7" type="hinge" axis="0 0 1"
                             range="-2.8973 2.8973" damping="0.1"/>
                      <geom type="cylinder" size="0.044 0.06" rgba="0.65 0.65 0.65 1"/>
                      <site name="ee_site" pos="0 0 0.107" size="0.008"
                            rgba="1 0.3 0.3 0.8"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
        <body name="target_obj" pos="{obj_pos}">
          <joint name="obj_free" type="free"/>
          <geom name="obj_geom" type="{obj_type}" size="{obj_size}"
                rgba="{obj_rgba}" contype="1" conaffinity="1" mass="0.1"/>
        </body>
        <camera name="left_camera"
                pos="0.44 -0.55 1.10"
                xyaxes="1 0 0 0.18 0.30 1.0"/>
        <camera name="right_camera"
                pos="0.56 -0.55 1.10"
                xyaxes="1 0 0 0.18 0.30 1.0"/>
      </worldbody>
      <actuator>
        <position name="act1" joint="joint1" kp="4500" forcerange="-87 87"/>
        <position name="act2" joint="joint2" kp="4500" forcerange="-87 87"/>
        <position name="act3" joint="joint3" kp="3500" forcerange="-87 87"/>
        <position name="act4" joint="joint4" kp="3500" forcerange="-87 87"/>
        <position name="act5" joint="joint5" kp="2000" forcerange="-12 12"/>
        <position name="act6" joint="joint6" kp="2000" forcerange="-12 12"/>
        <position name="act7" joint="joint7" kp="2000" forcerange="-12 12"/>
      </actuator>
    </mujoco>
    """)


# ── Object randomisation helpers ──────────────────────────────────────────────

_OBJ_TYPES = ["box", "sphere", "cylinder"]


def _random_obj_params(rng: np.random.Generator) -> dict:
    obj_type = _OBJ_TYPES[int(rng.integers(0, len(_OBJ_TYPES)))]
    s = float(rng.uniform(0.025, 0.05))

    if obj_type == "box":
        sx = float(rng.uniform(0.025, 0.05))
        sy = float(rng.uniform(0.025, 0.05))
        sz = float(rng.uniform(0.025, 0.05))
        size_str    = f"{sx:.4f} {sy:.4f} {sz:.4f}"
        half_height = sz
    elif obj_type == "sphere":
        size_str    = f"{s:.4f}"
        half_height = s
    else:  # cylinder
        r = float(rng.uniform(0.02, 0.04))
        h = float(rng.uniform(0.03, 0.06))
        size_str    = f"{r:.4f} {h:.4f}"
        half_height = h

    px  = float(rng.uniform(0.35, 0.65))
    py  = float(rng.uniform(-0.20, 0.20))
    pz  = 0.04 + half_height
    pos = np.array([px, py, pz], dtype=np.float64)

    rgba    = rng.uniform([0.3, 0.3, 0.3, 1.0], [1.0, 1.0, 1.0, 1.0])
    rgba[3] = 1.0
    rgba_str = " ".join(f"{v:.3f}" for v in rgba)

    return {
        "type":     obj_type,
        "size_str": size_str,
        "rgba_str": rgba_str,
        "pos_str":  f"{px:.4f} {py:.4f} {pz:.4f}",
        "pos":      pos,
    }


# ── Main class ────────────────────────────────────────────────────────────────

class MuJoCoSimulator(SimulatorBase):
    """
    Concrete MuJoCo simulator for the Franka Panda arm.

    Supports both the real mujoco_menagerie MJCF and a self-contained
    fallback XML that works without any external assets.
    """

    def __init__(
        self,
        cam_left:   str = "left_camera",
        cam_right:  str = "right_camera",
        img_width:  int = 640,
        img_height: int = 480,
    ) -> None:
        self._cam_left  = cam_left
        self._cam_right = cam_right
        self._img_w     = img_width
        self._img_h     = img_height

        self.model: Optional[mujoco.MjModel] = None
        self.data:  Optional[mujoco.MjData]  = None
        self._renderer_l: Optional[mujoco.Renderer] = None
        self._renderer_r: Optional[mujoco.Renderer] = None

        self._obj_body_id:  int = -1
        self._ee_site_id:   int = -1
        self._ee_body_id:   int = -1
        self._use_fallback: bool = False
        self._cur_obj: Optional[dict] = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_model_from_xml(self, xml: str) -> None:
        self._close_renderers()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data  = mujoco.MjData(self.model)
        self._refresh_ids()
        self._init_renderers()

    def _refresh_ids(self) -> None:
        m = self.model
        self._ee_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._ee_body_id = -1
        for name in ("panda_hand", "fr3_hand", "panda_link7", "panda_link6", "link7"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self._ee_body_id = bid
                break
        if self._ee_body_id < 0:
            self._ee_body_id = m.nbody - 1
        self._obj_body_id = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "target_obj"
        )

    def _init_renderers(self) -> None:
        self._close_renderers()
        self._renderer_l = mujoco.Renderer(self.model, height=self._img_h, width=self._img_w)
        self._renderer_r = mujoco.Renderer(self.model, height=self._img_h, width=self._img_w)

    def _close_renderers(self) -> None:
        for r in (self._renderer_l, self._renderer_r):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
        self._renderer_l = None
        self._renderer_r = None

    def _render_camera(self, renderer: mujoco.Renderer, cam_name: str) -> np.ndarray:
        renderer.update_scene(self.data, camera=cam_name)
        return renderer.render().copy()

    # ── SimulatorBase ─────────────────────────────────────────────────────────

    def load_scene(self, mjcf_path: str, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        if os.path.isfile(mjcf_path):
            self._close_renderers()
            self.model = mujoco.MjModel.from_xml_path(mjcf_path)
            self.data  = mujoco.MjData(self.model)
            self._use_fallback = False
            self._refresh_ids()
            self._init_renderers()
        else:
            self._use_fallback = True
            self._cur_obj = _random_obj_params(rng)
            xml = _build_fallback_xml(
                obj_type=self._cur_obj["type"],
                obj_size=self._cur_obj["size_str"],
                obj_rgba=self._cur_obj["rgba_str"],
                obj_pos=self._cur_obj["pos_str"],
                cam_width=self._img_w,
                cam_height=self._img_h,
            )
            self._load_model_from_xml(xml)
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

    def apply_joint_command(self, positions: np.ndarray) -> None:
        n = min(7, int(self.model.nu))
        self.data.ctrl[:n] = np.asarray(positions, dtype=np.float64)[:n]

    def get_stereo_images(self) -> tuple[np.ndarray, np.ndarray]:
        left  = self._render_camera(self._renderer_l, self._cam_left)
        right = self._render_camera(self._renderer_r, self._cam_right)
        return left, right

    def get_joint_states(self) -> tuple[np.ndarray, np.ndarray]:
        sl = slice(0, 7)
        return self.data.qpos[sl].copy(), self.data.qvel[sl].copy()

    def get_ee_pose(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        if self._ee_site_id >= 0:
            T[:3,  3] = self.data.site_xpos[self._ee_site_id]
            T[:3, :3] = self.data.site_xmat[self._ee_site_id].reshape(3, 3)
        else:
            T[:3,  3] = self.data.xpos[self._ee_body_id]
            T[:3, :3] = self.data.xmat[self._ee_body_id].reshape(3, 3)
        return T

    def check_grasp_success(self, height_threshold: float = 0.10) -> bool:
        if self._obj_body_id < 0:
            return False
        return float(self.data.xpos[self._obj_body_id, 2]) > height_threshold

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        if self._use_fallback:
            self._cur_obj = _random_obj_params(rng)
            xml = _build_fallback_xml(
                obj_type=self._cur_obj["type"],
                obj_size=self._cur_obj["size_str"],
                obj_rgba=self._cur_obj["rgba_str"],
                obj_pos=self._cur_obj["pos_str"],
                cam_width=self._img_w,
                cam_height=self._img_h,
            )
            self._load_model_from_xml(xml)
            obj_type = self._cur_obj["type"]
        else:
            mujoco.mj_resetData(self.model, self.data)
            obj_type = "unknown"

        mujoco.mj_forward(self.model, self.data)

        if self._obj_body_id >= 0:
            T = np.eye(4, dtype=np.float64)
            T[:3,  3] = self.data.xpos[self._obj_body_id]
            T[:3, :3] = self.data.xmat[self._obj_body_id].reshape(3, 3)
        else:
            T = np.eye(4, dtype=np.float64)

        return {"object_type": obj_type, "object_pose": T, "actual_seed": int(seed)}

    def close(self) -> None:
        self._close_renderers()
        self.model = None
        self.data  = None

    def __enter__(self) -> "MuJoCoSimulator":
        return self

    def __exit__(self, *_) -> None:
        self.close()
