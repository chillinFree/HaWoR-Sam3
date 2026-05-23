"""Rotation smoothing utilities for HaWoR.

Applies a median + quaternion-unwrap + Butterworth low-pass filter to rotation
sequences. Designed to be plugged in after ``hawor_infiller`` so the final
per-frame hand pose used for MANO/visualization is less jittery.

The high-level entry point is :func:`smooth_hand_pose_world`, which works on
the data shapes that ``hawor_infiller`` emits:

- root in **world-space** axis-angle, shape ``(T, 3)``
- 15 child joints in **MANO local** axis-angle, shape ``(T, 45)``
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, medfilt
from scipy.spatial.transform import Rotation as R


def _median_filter_rotation(rotmatrices: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """Spike-removing median filter on a rotation sequence via quaternions.

    Args:
        rotmatrices: ``(N, 3, 3)`` rotation matrices.
        threshold: per-axis quaternion deviation above which a sample is
            replaced by the median filtered value.

    Returns:
        ``(N, 3, 3)`` filtered rotation matrices. The input is returned
        unchanged when ``N < window_size``.
    """
    assert rotmatrices.ndim == 3 and rotmatrices.shape[1:] == (3, 3), (
        "Input must be a (N, 3, 3) rotation-matrix sequence"
    )

    rotations = R.from_matrix(rotmatrices)
    quaternions = rotations.as_quat(canonical=True)  # (N, 4)

    medfilt_quaternions = np.copy(quaternions)
    window_size = 9
    if len(quaternions) < window_size:
        return rotmatrices

    half = (window_size - 1) // 2
    for axis_idx in range(4):
        padded_vec = np.concatenate(
            [
                np.median(quaternions[: half + 1, axis_idx]) * np.ones((half,)),
                quaternions[:, axis_idx],
                np.median(quaternions[-(half + 1):, axis_idx]) * np.ones((half,)),
            ]
        )
        filtered = medfilt(padded_vec, kernel_size=window_size)[half:-half]
        diff = filtered - quaternions[:, axis_idx]
        is_spike = np.abs(diff) > threshold
        medfilt_quaternions[is_spike, axis_idx] = filtered[is_spike]

    return R.from_quat(medfilt_quaternions).as_matrix()


def _unwrap_quaternion_sequence(quats: np.ndarray) -> np.ndarray:
    """Flip signs so adjacent quaternions have positive dot product.

    Mitigates the ``q`` / ``-q`` ambiguity which otherwise causes spurious
    discontinuities when low-pass filtering the component traces.
    """
    unwrapped = quats.copy()
    for i in range(1, len(unwrapped)):
        if np.dot(unwrapped[i], unwrapped[i - 1]) < 0:
            unwrapped[i] = -unwrapped[i]
    return unwrapped


def _low_pass_filter_trajectory(
    trajectory: np.ndarray,
    fs: float,
    cutoff: float = 3.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter applied per dimension.

    Falls back to returning the input untouched for sequences that are too
    short for a stable ``filtfilt`` (``len < 2*order + 2``). ``padlen`` is also
    clamped to ``len-1`` to keep ``filtfilt`` happy for short but acceptable
    sequences.

    Args:
        trajectory: ``(N, D)`` array.
        fs: sampling frequency in Hz.
        cutoff: cutoff frequency in Hz.
        order: Butterworth filter order.
    """
    min_len = 2 * order + 2
    if len(trajectory) < min_len:
        return trajectory

    nyquist = 0.5 * fs
    b, a = butter(order, cutoff / nyquist, btype="low", analog=False)

    default_padlen = 3 * max(len(a), len(b))
    padlen = min(default_padlen, len(trajectory) - 1)

    filtered = np.zeros_like(trajectory)
    for dim in range(trajectory.shape[1]):
        filtered[:, dim] = filtfilt(b, a, trajectory[:, dim], padlen=padlen)
    return filtered


def _filter_rot_seq(rotmat_seq: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    """Median + quaternion-unwrap + low-pass on a rotation-matrix sequence.

    Args:
        rotmat_seq: ``(T, 3, 3)`` rotation matrices.
        fs: sampling frequency in Hz.
        cutoff: low-pass cutoff frequency in Hz.

    Returns:
        ``(T, 3, 3)`` filtered rotation matrices.
    """
    if len(rotmat_seq) < 2:
        return rotmat_seq

    med = _median_filter_rotation(rotmat_seq.copy())
    quats = R.from_matrix(med).as_quat()
    quats = _unwrap_quaternion_sequence(quats)
    quats = _low_pass_filter_trajectory(quats, fs=fs, cutoff=cutoff)

    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    norm[norm == 0] = 1e-6
    return R.from_quat(quats / norm).as_matrix()


def smooth_hand_pose_world(
    root_aa_world: np.ndarray,
    hand_pose_aa_local: np.ndarray,
    fs: float = 30.0,
    root_cutoff: float = 3.0,
    joint_cutoff: float = 5.0,
):
    """Smooth HaWoR ``hawor_infiller`` output for a single hand.

    The root is already in world coordinates after ``cam2world_convert`` and
    the 15 child joints are MANO local rotations, so both can be filtered
    directly in their respective frames without any extrinsic round-trip.

    Args:
        root_aa_world: ``(T, 3)`` world-space root axis-angle.
        hand_pose_aa_local: ``(T, 45)`` MANO local axis-angle for the 15 child
            joints (in MANO joint order, 3 components per joint).
        fs: sampling frequency in Hz (HaWoR currently decodes at 30 fps).
        root_cutoff: low-pass cutoff applied to the root in Hz.
        joint_cutoff: low-pass cutoff applied to each child joint in Hz.

    Returns:
        ``(root_aa_out, hand_pose_aa_out)``: numpy arrays with the same dtype
        and shape as the inputs.
    """
    root_aa_world = np.asarray(root_aa_world)
    hand_pose_aa_local = np.asarray(hand_pose_aa_local)

    T = root_aa_world.shape[0]
    assert root_aa_world.shape == (T, 3), (
        f"root_aa_world must be (T, 3), got {root_aa_world.shape}"
    )
    assert hand_pose_aa_local.shape == (T, 45), (
        f"hand_pose_aa_local must be (T, 45), got {hand_pose_aa_local.shape}"
    )

    root_rotmat = R.from_rotvec(root_aa_world).as_matrix()
    root_rotmat = _filter_rot_seq(root_rotmat, fs=fs, cutoff=root_cutoff)
    root_aa_out = R.from_matrix(root_rotmat).as_rotvec().astype(root_aa_world.dtype, copy=False)

    hp = hand_pose_aa_local.reshape(T, 15, 3)
    hp_out = np.zeros_like(hp)
    for j in range(15):
        jm = R.from_rotvec(hp[:, j]).as_matrix()
        jm = _filter_rot_seq(jm, fs=fs, cutoff=joint_cutoff)
        hp_out[:, j] = R.from_matrix(jm).as_rotvec()

    return root_aa_out, hp_out.reshape(T, 45).astype(hand_pose_aa_local.dtype, copy=False)


def _median_filter_translation(
    trans: np.ndarray,
    threshold: float = 0.02,
    window_size: int = 9,
) -> np.ndarray:
    """Per-axis median spike filter for an ``(N, 3)`` translation sequence.

    Mirrors :func:`_median_filter_rotation` but operates directly on positions
    (meters). Samples whose deviation from the windowed median exceeds
    ``threshold`` are replaced by the median value; everything else passes
    through untouched. The input is returned unchanged when
    ``len(trans) < window_size``.
    """
    assert trans.ndim == 2 and trans.shape[1] == 3, (
        f"Input must be a (N, 3) translation sequence, got {trans.shape}"
    )
    out = np.copy(trans)
    if len(trans) < window_size:
        return out

    half = (window_size - 1) // 2
    for axis_idx in range(trans.shape[1]):
        padded = np.concatenate(
            [
                np.median(trans[: half + 1, axis_idx]) * np.ones((half,)),
                trans[:, axis_idx],
                np.median(trans[-(half + 1):, axis_idx]) * np.ones((half,)),
            ]
        )
        filtered = medfilt(padded, kernel_size=window_size)[half:-half]
        diff = filtered - trans[:, axis_idx]
        is_spike = np.abs(diff) > threshold
        out[is_spike, axis_idx] = filtered[is_spike]
    return out


def smooth_hand_translation_world(
    trans_world: np.ndarray,
    fs: float = 30.0,
    cutoff: float = 4.0,
    median_threshold: float = 0.02,
    do_median: bool = True,
):
    """Median spike + Butterworth low-pass on a ``(T, 3)`` translation sequence.

    Intended to be applied to ``pred_trans[hand_idx]`` after
    ``hawor_infiller`` (world-space, meters).

    Args:
        trans_world: ``(T, 3)`` world-space hand-root translation in meters.
        fs: sampling frequency in Hz (HaWoR currently decodes at 30 fps).
        cutoff: Butterworth low-pass cutoff in Hz.
        median_threshold: per-axis spike threshold in meters. Samples whose
            median deviation exceeds this are replaced by the median.
        do_median: when ``False`` the median spike step is skipped (Butterworth
            only).

    Returns:
        ``(T, 3)`` smoothed translation, with the same dtype as the input.
    """
    trans_world = np.asarray(trans_world)
    assert trans_world.ndim == 2 and trans_world.shape[1] == 3, (
        f"trans_world must be (T, 3), got {trans_world.shape}"
    )
    if len(trans_world) < 2:
        return trans_world

    out = trans_world.astype(np.float64, copy=True)
    if do_median:
        out = _median_filter_translation(out, threshold=median_threshold)
    out = _low_pass_filter_trajectory(out, fs=fs, cutoff=cutoff)
    return out.astype(trans_world.dtype, copy=False)
