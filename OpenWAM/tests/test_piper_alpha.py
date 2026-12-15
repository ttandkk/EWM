import numpy as np
from scipy.spatial.transform import Rotation

from openwam.dataloader.piper_alpha import PiperAlphaDataset
from openwam.dataloader.piper_eef import command_to_eef, eef_to_command, joint_state_to_eef


def test_ik_command_has_column_rot6d_and_roundtrips():
    commands = np.array([[.2, .1, -.3, .01, -.3, .4, -1], [0, 0, 0, 0, 0, 0, 1]])
    eef = command_to_eef(commands)
    rot = Rotation.from_rotvec(commands[0, 3:6] * .5).as_matrix()
    np.testing.assert_allclose(eef[0, 3:9], np.r_[rot[:, 0], rot[:, 1]], atol=1e-7)
    np.testing.assert_allclose(eef_to_command(eef), commands, atol=1e-6)
    np.testing.assert_array_equal(eef_to_command(np.zeros((1, 10)))[0, :6], np.zeros(6))


def test_finger_motion_only_changes_opening_and_tail_mask():
    q = np.zeros((2, 8))
    q[1, -2:] = [.05, -.05]
    state = joint_state_to_eef(q)
    np.testing.assert_equal(state[0, :9], state[1, :9])
    np.testing.assert_equal(state[:, 9], [-1, 1])
    reader = object.__new__(PiperAlphaDataset)
    stats = {"min": -np.ones(10), "max": np.ones(10)}
    reader.eef_stats = {"eef": stats, "eef_state": stats}
    reader.horizon = 32
    result = reader.encode_controls(np.tile([0, 0, 0, 0, 0, 0, 1.], (32, 1)), q[:1], 3)
    assert result["action_mask"].shape == (32, 80) and result["action_mask"].sum() == 30
    assert result["action_mask"][:3, :10].all() and result["proprio_mask"].shape == (1, 80)
    assert result["proprio_mask"][0, :10].all() and result["proprio_mask"].sum() == 10
