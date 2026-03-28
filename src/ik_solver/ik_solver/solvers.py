"""
Concrete IK solver implementations for the Franka Panda 7-DOF arm.

Backends:
  PinkIKSolver  — pinocchio + pink (preferred, differential IK)
  IKPyIKSolver  — ikpy (fallback, optimisation-based)

Factory:
  make_solver(backend) -> IKSolverBase
"""
from __future__ import annotations

import numpy as np
from .interfaces import IKSolverBase, IKNoSolutionError

_PANDA_EE_FRAME = "panda_hand"
_N_JOINTS       = 7
_PINK_DT        = 1e-2
_PINK_SOLVER    = "quadprog"
_PINK_DAMPING   = 1e-12
_DEFAULT_MAX_ITER = 200
_DEFAULT_TOL      = 1e-4


# ══════════════════════════════════════════════════════════════════════════════
# 1.  PinkIKSolver
# ══════════════════════════════════════════════════════════════════════════════

class PinkIKSolver(IKSolverBase):
    """
    Differential IK solver using pinocchio + pink.

    Loop: build Configuration → FrameTask + PostureTask → solve_ik →
          integrate_inplace → check residual → repeat until converged.
    """

    def __init__(
        self,
        max_iterations: int = _DEFAULT_MAX_ITER,
        tolerance: float    = _DEFAULT_TOL,
        ee_frame: str       = _PANDA_EE_FRAME,
    ) -> None:
        self._max_iter    = max_iterations
        self._tol         = tolerance
        self._ee_frame    = ee_frame
        self._model       = None   # pin.Model
        self._data        = None   # pin.Data
        self._ee_frame_id: int | None = None

    def load_robot(self, robot_path: str) -> None:
        import pinocchio as pin
        if robot_path.endswith('.xml'):
            result = pin.buildModelsFromMJCF(robot_path)
            self._model = result[0]  # (model, collision_model, visual_model)
        else:
            self._model = pin.buildModelFromUrdf(robot_path)
        self._data = self._model.createData()
        # Find a usable EE frame: prefer configured name, then any hand/ee frame
        if self._model.existFrame(self._ee_frame):
            self._ee_frame_id = self._model.getFrameId(self._ee_frame)
        else:
            candidates = [
                'attachment_site', 'panda_hand', 'hand',
                'end_effector', 'ee', 'tool0', 'flange',
            ]
            for cand in candidates:
                if self._model.existFrame(cand):
                    self._ee_frame    = cand
                    self._ee_frame_id = self._model.getFrameId(cand)
                    break
            else:
                # Fall back to last non-universe frame
                self._ee_frame_id = self._model.nframes - 1
                self._ee_frame    = self._model.frames[self._ee_frame_id].name

    def solve(
        self,
        target_pose:  np.ndarray,
        q_init:       np.ndarray,
        joint_limits: np.ndarray,
    ) -> np.ndarray:
        import pinocchio as pin
        import pink
        from pink.tasks import FrameTask, PostureTask

        if self._model is None:
            raise RuntimeError("Call load_robot() before solve().")

        # Apply caller joint limits to model
        for i, (lo, hi) in enumerate(joint_limits):
            jid = i + 1   # pinocchio joint 0 = universe
            idx = self._model.joints[jid].idx_q
            self._model.lowerPositionLimit[idx] = lo
            self._model.upperPositionLimit[idx] = hi

        # Build initial configuration vector
        q = pin.neutral(self._model)
        q[:_N_JOINTS] = q_init

        data          = self._model.createData()
        configuration = pink.Configuration(self._model, data, q)

        # EE task
        se3_target = pin.SE3(target_pose[:3, :3], target_pose[:3, 3])
        ee_task    = FrameTask(
            self._ee_frame,
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1e-3,
        )
        ee_task.set_target(se3_target)

        # Posture regularisation
        posture_task = PostureTask(cost=1e-3)
        posture_task.set_target(q)

        tasks = [ee_task, posture_task]

        # Pick an available QP solver
        solver = _PINK_SOLVER
        try:
            import qpsolvers
            if solver not in qpsolvers.available_solvers:
                solver = qpsolvers.available_solvers[0]
        except ImportError:
            pass

        err = np.ones(6)
        for _ in range(self._max_iter):
            velocity = pink.solve_ik(
                configuration, tasks,
                dt=_PINK_DT, solver=solver, damping=_PINK_DAMPING,
            )
            configuration.integrate_inplace(velocity, _PINK_DT)
            err = ee_task.compute_error(configuration)
            if np.linalg.norm(err) < self._tol:
                break
        else:
            raise IKNoSolutionError(
                f"Pink IK did not converge after {self._max_iter} iterations; "
                f"residual={np.linalg.norm(err):.4e} (tol={self._tol})"
            )

        return np.array(configuration.q[:_N_JOINTS], dtype=np.float64)

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        import pinocchio as pin
        if self._model is None:
            raise RuntimeError("Call load_robot() before forward_kinematics().")
        q_full = pin.neutral(self._model)
        q_full[:_N_JOINTS] = q
        pin.forwardKinematics(self._model, self._data, q_full)
        pin.updateFramePlacements(self._model, self._data)
        return np.array(self._data.oMf[self._ee_frame_id].homogeneous, dtype=np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  IKPyIKSolver  (fallback)
# ══════════════════════════════════════════════════════════════════════════════

class IKPyIKSolver(IKSolverBase):
    """
    IK solver using ikpy.chain.Chain (optimisation-based, no pinocchio).
    """

    def __init__(
        self,
        max_iterations: int = _DEFAULT_MAX_ITER,
        tolerance: float    = _DEFAULT_TOL,
    ) -> None:
        self._max_iter       = max_iterations
        self._tol            = tolerance
        self._chain          = None
        self._active_indices: list[int] | None = None

    def load_robot(self, urdf_path: str) -> None:
        from ikpy.chain import Chain
        # Discover link count with no mask
        chain_probe = Chain.from_urdf_file(urdf_path, symbolic=False)
        n_links = len(chain_probe.links)
        # Mark the 7 revolute joints active (indices 1–7, 0 = fixed base)
        mask = [False] * n_links
        for i in range(1, min(_N_JOINTS + 1, n_links)):
            mask[i] = True
        self._chain          = Chain.from_urdf_file(urdf_path, active_links_mask=mask, symbolic=False)
        self._active_indices = [i for i, m in enumerate(mask) if m]

    def solve(
        self,
        target_pose:  np.ndarray,
        q_init:       np.ndarray,
        joint_limits: np.ndarray,
    ) -> np.ndarray:
        if self._chain is None:
            raise RuntimeError("Call load_robot() before solve().")
        n_links = len(self._chain.links)
        initial = np.zeros(n_links)
        for local_i, chain_i in enumerate(self._active_indices):
            if local_i < _N_JOINTS:
                initial[chain_i] = q_init[local_i]
        joints_full = self._chain.inverse_kinematics(
            target_position    = target_pose[:3, 3],
            target_orientation = target_pose[:3, :3],
            orientation_mode   = "all",
            initial_position   = initial,
        )
        q = np.array(
            [joints_full[i] for i in self._active_indices[:_N_JOINTS]],
            dtype=np.float64,
        )
        # Clamp to caller-supplied limits
        for j in range(_N_JOINTS):
            q[j] = np.clip(q[j], joint_limits[j, 0], joint_limits[j, 1])
        # Validate quality
        T   = self.forward_kinematics(q)
        err = np.linalg.norm(T[:3, 3] - target_pose[:3, 3])
        if err > self._tol * 100:
            raise IKNoSolutionError(
                f"IKPy position residual {err:.4e} m exceeds threshold."
            )
        return q

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        if self._chain is None:
            raise RuntimeError("Call load_robot() before forward_kinematics().")
        n_links = len(self._chain.links)
        joints_full = np.zeros(n_links)
        for local_i, chain_i in enumerate(self._active_indices[:_N_JOINTS]):
            joints_full[chain_i] = q[local_i]
        return np.array(self._chain.forward_kinematics(joints_full), dtype=np.float64)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Factory
# ══════════════════════════════════════════════════════════════════════════════

def make_solver(
    backend: str,
    max_iterations: int = _DEFAULT_MAX_ITER,
    tolerance: float    = _DEFAULT_TOL,
) -> IKSolverBase:
    """Return a concrete IKSolverBase for 'pink' or 'ikpy'."""
    backend = backend.strip().lower()
    if backend == "pink":
        try:
            import pinocchio  # noqa: F401
            import pink       # noqa: F401
        except ImportError as exc:
            raise ImportError("Pink backend requires 'pin' and 'pink': pip install pin pink") from exc
        return PinkIKSolver(max_iterations=max_iterations, tolerance=tolerance)
    elif backend == "ikpy":
        try:
            import ikpy  # noqa: F401
        except ImportError as exc:
            raise ImportError("IKPy backend requires 'ikpy': pip install ikpy") from exc
        return IKPyIKSolver(max_iterations=max_iterations, tolerance=tolerance)
    else:
        raise ValueError(f"Unknown IK backend '{backend}'. Valid: 'pink', 'ikpy'.")
