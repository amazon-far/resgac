"""EvalFKEngine — lightweight Pinocchio FK for left/right wrist poses in pelvis frame.

Uses the same Mujoco-to-Pinocchio joint reordering as ``analyzer.py`` and
``eef_error_plot.py`` via :data:`DOF_NAMES`.  EEF poses are expressed in the
pelvis frame (matching ``eef_error_plot.py``'s ``compute_fk_in_pelvis``).
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
from defusedxml import ElementTree

# 29-DOF G1 joint names in Mujoco ordering (same as analyzer.py / eef_error_plot.py)
DOF_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def _strip_visuals(urdf_text: str) -> str:
    """Remove ``<visual>`` and ``<collision>`` elements from URDF XML."""
    root = ElementTree.fromstring(urdf_text)
    for parent in root.iter():
        for child in list(parent):
            if child.tag.split("}")[-1] in {"visual", "collision"}:
                parent.remove(child)
    xml = ElementTree.tostring(root, encoding="unicode")
    if not xml.lstrip().startswith("<?xml"):
        xml = '<?xml version="1.0"?>\n' + xml
    return xml


class EvalFKEngine:
    """Pinocchio-based FK engine for computing wrist poses in the pelvis frame.

    Parameters
    ----------
    urdf_path:
        Path to the G1 29-DOF URDF file.  Exceptions propagate to the caller
        (the :class:`EvalLogger` catches them and falls back to no-FK mode).
    """

    def __init__(self, urdf_path: str) -> None:
        with open(urdf_path, "r", encoding="utf-8") as fh:
            urdf_text = fh.read()

        self._model = pin.buildModelFromXML(
            _strip_visuals(urdf_text), pin.JointModelFreeFlyer()
        )
        self._data = self._model.createData()

        # Build Mujoco → Pinocchio joint index mapping
        pin_names = [
            n for n in self._model.names if n not in ("universe", "root_joint")
        ]
        self._real2pin: list[int] = [pin_names.index(n) for n in DOF_NAMES]

        # Resolve frame IDs once
        self._pelvis_id = self._model.getFrameId("pelvis")
        self._left_id = self._model.getFrameId("left_wrist_yaw_link")
        self._right_id = self._model.getFrameId("right_wrist_yaw_link")

    def compute_eef_poses(
        self,
        joint_pos: np.ndarray,
        base_pos: np.ndarray,
        base_quat_xyzw: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run forward kinematics and return EEF poses in the pelvis frame.

        Parameters
        ----------
        joint_pos:
            Joint positions in Mujoco order, shape ``(29,)``.
        base_pos:
            Pelvis / base position, shape ``(3,)``.
        base_quat_xyzw:
            Pelvis orientation quaternion ``(x, y, z, w)``, shape ``(4,)``.

        Returns
        -------
        dict with keys:
            ``fk_left_eef_pos``  (3,)  — left wrist position in pelvis frame
            ``fk_left_eef_rot``  (9,)  — left wrist 3×3 rotation flattened
            ``fk_right_eef_pos`` (3,)  — right wrist position in pelvis frame
            ``fk_right_eef_rot`` (9,)  — right wrist 3×3 rotation flattened
            ``pelvis_pos``       (3,)  — pelvis position (pass-through)
            ``pelvis_orn_xyzw``  (4,)  — pelvis orientation (pass-through)
        """
        # Reorder joints from Mujoco order to Pinocchio order
        dof_pin = joint_pos[self._real2pin]

        # Pinocchio FreeFlyer config: [pos(3), quat_xyzw(4), dof(...)]
        q = np.concatenate([base_pos, base_quat_xyzw, dof_pin])
        pin.framesForwardKinematics(self._model, self._data, q)

        # Pelvis frame
        p_P = self._data.oMf[self._pelvis_id].translation
        R_P = self._data.oMf[self._pelvis_id].rotation

        # Left wrist in pelvis frame
        p_L = self._data.oMf[self._left_id].translation
        R_L = self._data.oMf[self._left_id].rotation
        left_pos = R_P.T @ (p_L - p_P)
        left_rot = R_P.T @ R_L

        # Right wrist in pelvis frame
        p_R = self._data.oMf[self._right_id].translation
        R_R = self._data.oMf[self._right_id].rotation
        right_pos = R_P.T @ (p_R - p_P)
        right_rot = R_P.T @ R_R

        return {
            "fk_left_eef_pos": left_pos.copy(),
            "fk_left_eef_rot": left_rot.flatten(),
            "fk_right_eef_pos": right_pos.copy(),
            "fk_right_eef_rot": right_rot.flatten(),
            "pelvis_pos": base_pos.copy(),
            "pelvis_orn_xyzw": base_quat_xyzw.copy(),
        }
