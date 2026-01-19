"""SO3 and quaternion math operations using MLX for GPU acceleration.

All operations work with both MLX arrays and NumPy arrays.
MLX operations run on Apple Silicon GPU via Metal.

Quaternion convention: [x, y, z, w] (Hamilton, scalar-last)
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

# Type aliases for clarity
Vec3 = mx.array  # [3]
Quat = mx.array  # [4] as [x, y, z, w]
Mat3 = mx.array  # [3, 3]

# NumPy equivalents for CPU operations
Vec3Np = NDArray[np.float64]
QuatNp = NDArray[np.float64]
Mat3Np = NDArray[np.float64]


def cross(a: Vec3, b: Vec3) -> Vec3:
    """Cross product of two 3D vectors (MLX doesn't have cross built-in)."""
    return mx.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def quat_identity() -> Quat:
    """Return identity quaternion [0, 0, 0, 1]."""
    return mx.array([0.0, 0.0, 0.0, 1.0])


def quat_multiply(q1: Quat, q2: Quat) -> Quat:
    """Hamilton product of two quaternions.

    Args:
        q1: First quaternion [x, y, z, w]
        q2: Second quaternion [x, y, z, w]

    Returns:
        Product quaternion q1 * q2
    """
    x1, y1, z1, w1 = q1[0], q1[1], q1[2], q1[3]
    x2, y2, z2, w2 = q2[0], q2[1], q2[2], q2[3]

    return mx.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quat_conjugate(q: Quat) -> Quat:
    """Conjugate (inverse for unit quaternions).

    Args:
        q: Quaternion [x, y, z, w]

    Returns:
        Conjugate [-x, -y, -z, w]
    """
    return mx.array([-q[0], -q[1], -q[2], q[3]])


def quat_normalize(q: Quat) -> Quat:
    """Normalize quaternion to unit length.

    Args:
        q: Quaternion [x, y, z, w]

    Returns:
        Unit quaternion
    """
    return q / mx.linalg.norm(q)


def quat_rotate(q: Quat, v: Vec3) -> Vec3:
    """Rotate vector v by quaternion q.

    Computes q * v * q^-1 efficiently.

    Args:
        q: Unit quaternion [x, y, z, w]
        v: Vector [x, y, z]

    Returns:
        Rotated vector
    """
    # Extract quaternion components
    qv = q[:3]  # vector part [x, y, z]
    qw = q[3]  # scalar part w

    # v' = v + 2*w*(qv × v) + 2*(qv × (qv × v))
    # More efficient than full quaternion multiply
    t = 2.0 * cross(qv, v)
    return v + qw * t + cross(qv, t)


def quat_to_rotation_matrix(q: Quat) -> Mat3:
    """Convert quaternion to 3x3 rotation matrix.

    Args:
        q: Unit quaternion [x, y, z, w]

    Returns:
        3x3 rotation matrix
    """
    x, y, z, w = q[0], q[1], q[2], q[3]

    # Precompute products
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return mx.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ]
    )


def rotation_matrix_to_quat(R: Mat3) -> Quat:
    """Convert rotation matrix to quaternion.

    Uses Shepperd's method for numerical stability.

    Args:
        R: 3x3 rotation matrix

    Returns:
        Unit quaternion [x, y, z, w]
    """
    # Shepperd's method
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 0.5 / mx.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * mx.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * mx.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * mx.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return quat_normalize(mx.array([x, y, z, w]))


def so3_exp(omega: Vec3) -> Quat:
    """Exponential map: so(3) -> SO(3) as quaternion.

    Converts axis-angle representation to quaternion.

    Args:
        omega: Rotation vector (axis * angle) [3]

    Returns:
        Unit quaternion representing the rotation
    """
    theta = mx.linalg.norm(omega)

    # Small angle approximation for numerical stability
    if theta < 1e-10:
        # First-order Taylor expansion
        half_omega = 0.5 * omega
        return quat_normalize(mx.array([half_omega[0], half_omega[1], half_omega[2], 1.0]))

    half_theta = 0.5 * theta
    sin_half = mx.sin(half_theta)
    cos_half = mx.cos(half_theta)

    axis = omega / theta
    return mx.array(
        [
            axis[0] * sin_half,
            axis[1] * sin_half,
            axis[2] * sin_half,
            cos_half,
        ]
    )


def so3_log(q: Quat) -> Vec3:
    """Logarithm map: SO(3) -> so(3).

    Converts quaternion to axis-angle representation.

    Args:
        q: Unit quaternion [x, y, z, w]

    Returns:
        Rotation vector (axis * angle) [3]
    """
    # Ensure w is positive for consistent results
    if q[3] < 0:
        q = -q

    # Extract vector part
    v = q[:3]
    v_norm = mx.linalg.norm(v)

    # Small angle approximation
    if v_norm < 1e-10:
        return 2.0 * v

    theta = 2.0 * mx.arctan2(v_norm, q[3])
    return (theta / v_norm) * v


def skew_symmetric(v: Vec3) -> Mat3:
    """Create skew-symmetric matrix from vector.

    The result [v]_× satisfies: [v]_× @ u = v × u

    Args:
        v: Vector [x, y, z]

    Returns:
        3x3 skew-symmetric matrix
    """
    return mx.array(
        [
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ]
    )


def quat_rotate_batch(q: Quat, points: mx.array) -> mx.array:
    """Rotate multiple points by a single quaternion.

    GPU-optimized batch operation.

    Args:
        q: Unit quaternion [x, y, z, w]
        points: Points array [N, 3]

    Returns:
        Rotated points [N, 3]
    """
    # Convert to rotation matrix for efficient batch multiply
    R = quat_to_rotation_matrix(q)
    return points @ R.T


def transform_points_batch(
    points: mx.array,
    orientation: Quat,
    position: Vec3,
) -> mx.array:
    """Transform points from body to world frame.

    GPU-optimized batch operation.

    Args:
        points: Points in body frame [N, 3]
        orientation: Body orientation quaternion [x, y, z, w]
        position: Body position [x, y, z]

    Returns:
        Points in world frame [N, 3]
    """
    R = quat_to_rotation_matrix(orientation)
    return points @ R.T + position


# NumPy versions for CPU operations (e.g., in tests)


def quat_multiply_np(q1: QuatNp, q2: QuatNp) -> QuatNp:
    """NumPy version of quat_multiply for CPU operations."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quat_rotate_np(q: QuatNp, v: Vec3Np) -> Vec3Np:
    """NumPy version of quat_rotate for CPU operations."""
    qv = q[:3]
    qw = q[3]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def so3_exp_np(omega: Vec3Np) -> QuatNp:
    """NumPy version of so3_exp for CPU operations."""
    theta = np.linalg.norm(omega)

    if theta < 1e-10:
        half_omega = 0.5 * omega
        q = np.array([half_omega[0], half_omega[1], half_omega[2], 1.0])
        return q / np.linalg.norm(q)

    half_theta = 0.5 * theta
    sin_half = np.sin(half_theta)
    cos_half = np.cos(half_theta)

    axis = omega / theta
    return np.array(
        [
            axis[0] * sin_half,
            axis[1] * sin_half,
            axis[2] * sin_half,
            cos_half,
        ]
    )


def skew_symmetric_np(v: Vec3Np) -> Mat3Np:
    """NumPy version of skew_symmetric for CPU operations."""
    return np.array(
        [
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ]
    )
