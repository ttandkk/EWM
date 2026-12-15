"""Piper relative-IK commands and measured joint state in OpenWAM's EEF10 layout."""
import numpy as np
from scipy.spatial.transform import Rotation

from openwam.dataloader.transforms.rotation import _matrix_to_rotation_6d, _rotation_6d_to_matrix


# Fixed origins (xyz, extrinsic xyz Euler) from AgileX piper_gripper.urdf.
# All six revolute axes are local +Z. The simulator's TCP is 14 cm along
# gripper_base Z and its relative IK term scales translation and rotvec by 0.5.
_XYZ = np.array([[0, 0, .123], [0, 0, 0], [.28503, 0, 0],
                 [-.02198, -.25075, 0], [0, 0, 0], [.000088259, -.091, 0]])
_RPY = Rotation.from_euler("xyz", [[0, 0, 0], [1.5707963, -.1357866, -3.1415926],
                                  [0, 0, -1.7938494], [1.5707963, 0, 0],
                                  [-1.5707963, 0, 0], [1.5707963, 0, 0]])
IK_SCALE = .5


def joint_state_to_eef(joints):
    joints = np.asarray(joints)
    q = joints.reshape(-1, 8)
    pos = np.zeros((len(q), 3))
    rot = Rotation.from_rotvec(pos)
    for i in range(6):
        pos += rot.apply(_XYZ[i])
        rot = rot * _RPY[i] * Rotation.from_euler("z", q[:, i])
    pos += rot.apply([0., 0., .14])
    grip = np.clip(20 * (q[:, 6:7] - q[:, 7:8]) - 1, -1, 1)
    eef = np.concatenate([pos, _matrix_to_rotation_6d(rot.as_matrix()), grip], axis=-1)
    return eef.reshape(*joints.shape[:-1], 10).astype(np.float32)


def command_to_eef(commands):
    cmd = np.asarray(commands)
    rot = Rotation.from_rotvec(cmd[..., 3:6].reshape(-1, 3) * IK_SCALE)
    r6 = _matrix_to_rotation_6d(rot.as_matrix()).reshape(*cmd.shape[:-1], 6)
    return np.concatenate([cmd[..., :3] * IK_SCALE, r6, cmd[..., 6:7]], axis=-1).astype(np.float32)


def eef_to_command(actions):
    """Undo EEF10 after the native deployment normalizer gathers the active slots."""
    a = np.asarray(actions)
    if a.ndim != 2 or a.shape[-1] != 10 or not np.isfinite(a).all():
        raise ValueError("Expected finite [horizon,10] Piper EEF predictions")
    matrix = _rotation_6d_to_matrix(a[:, 3:9])
    # Collinear predicted axes leave orientation undefined. Hold orientation.
    matrix[np.linalg.det(matrix) < .5] = np.eye(3)
    rv = Rotation.from_matrix(matrix).as_rotvec()
    grip = np.where(a[:, 9:] > 0, 1., -1.)
    return np.concatenate([a[:, :3] / IK_SCALE, rv / IK_SCALE, grip], axis=-1).astype(np.float32)
