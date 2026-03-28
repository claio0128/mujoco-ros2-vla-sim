"""Pure utility functions for ik_solver (no ROS2 imports)."""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def pose_msg_to_matrix(msg) -> np.ndarray:
    """Convert geometry_msgs/PoseStamped to a 4×4 homogeneous transform."""
    p = msg.pose.position
    q = msg.pose.orientation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3,  3] = [p.x, p.y, p.z]
    return T


def delta_to_target(ee_T: np.ndarray, delta) -> np.ndarray:
    """
    Apply an EEDelta (Cartesian delta) to an EE pose matrix to produce a target pose.

    Parameters
    ----------
    ee_T  : (4, 4) current EE homogeneous transform
    delta : vla_sim_msgs.msg.EEDelta

    Returns
    -------
    (4, 4) target EE homogeneous transform
    """
    dR = Rotation.from_euler('xyz', [delta.droll, delta.dpitch, delta.dyaw]).as_matrix()
    target = ee_T.copy()
    target[:3, :3] = dR @ ee_T[:3, :3]
    target[0, 3]  += delta.dx
    target[1, 3]  += delta.dy
    target[2, 3]  += delta.dz
    return target
