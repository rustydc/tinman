"""Error-State Kalman Filter for LIO.

Uses output mode where angular velocity and acceleration are estimated states.
GPU-accelerated using MLX for matrix operations.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .math import (
    quat_multiply_np,
    skew_symmetric_np,
    so3_exp_np,
)
from .state import LioCovariance, LioState, MeasurementNoise, ProcessNoise


class ESKF:
    """Error-State Kalman Filter for LiDAR-Inertial Odometry.

    Uses output mode: angular velocity and acceleration are estimated states,
    and IMU measurements are used as observations to correct these estimates.

    This is more suitable for point-by-point updates because:
    1. We can propagate state at arbitrary times using estimated ω, a
    2. IMU measurements provide corrections via standard EKF update
    3. Asynchronous IMU/LiDAR data is handled naturally
    """

    def __init__(
        self,
        process_noise: ProcessNoise | None = None,
        measurement_noise: MeasurementNoise | None = None,
    ):
        """Initialize ESKF with identity state.

        Args:
            process_noise: Process noise parameters (uses defaults if None)
            measurement_noise: Measurement noise parameters (uses defaults if None)
        """
        self.state = LioState.identity()
        self.cov = LioCovariance.initial()
        self.process_noise = process_noise or ProcessNoise()
        self.measurement_noise = measurement_noise or MeasurementNoise()

        # Track initialization
        self.initialized = False
        self.imu_init_count = 0
        self.imu_init_samples = 100
        self.mean_accel = np.zeros(3)
        self.mean_gyro = np.zeros(3)

        # Pre-allocated matrices for hot-path (avoid per-call allocation)
        n = LioState.ERROR_DIM
        self._F = np.eye(n, dtype=np.float64)
        self._Q = np.zeros((n, n), dtype=np.float64)
        self._I_n = np.eye(n, dtype=np.float64)

        # Pre-compute Q diagonal coefficients (noise² values, scaled by dt² each call)
        pn = self.process_noise
        self._Q_diag_coeffs = np.zeros(n, dtype=np.float64)
        self._Q_diag_coeffs[LioState.VEL_IDX : LioState.VEL_IDX + 3] = pn.vel_noise**2
        self._Q_diag_coeffs[LioState.OMG_IDX : LioState.OMG_IDX + 3] = pn.gyro_noise**2
        self._Q_diag_coeffs[LioState.ACC_IDX : LioState.ACC_IDX + 3] = pn.accel_noise**2
        self._Q_diag_coeffs[LioState.BG_IDX : LioState.BG_IDX + 3] = pn.gyro_bias_noise**2
        self._Q_diag_coeffs[LioState.BA_IDX : LioState.BA_IDX + 3] = pn.accel_bias_noise**2

        # Static IMU measurement Jacobian (never changes)
        self._H_imu = np.zeros((6, n), dtype=np.float64)
        self._H_imu[0:3, LioState.OMG_IDX : LioState.OMG_IDX + 3] = np.eye(3)
        self._H_imu[0:3, LioState.BG_IDX : LioState.BG_IDX + 3] = np.eye(3)
        self._H_imu[3:6, LioState.ACC_IDX : LioState.ACC_IDX + 3] = np.eye(3)
        self._H_imu[3:6, LioState.BA_IDX : LioState.BA_IDX + 3] = np.eye(3)

        # Cached rotation matrix (updated after every orientation change)
        self._R_cache = np.eye(3, dtype=np.float64)

    def predict(self, dt: float, propagate_cov: bool = True) -> None:
        """Propagate state forward by dt seconds.

        Uses current estimated angular velocity and acceleration.
        This is the output mode prediction - no IMU input needed.

        Args:
            dt: Time step in seconds
            propagate_cov: Whether to propagate covariance (can skip for speed)
        """
        if dt <= 0:
            return

        s = self.state

        # Position update: p += v * dt
        s.position = s.position + s.velocity * dt

        # Orientation update: q = q ⊗ exp(ω * dt)
        delta_q = so3_exp_np(s.angular_velocity * dt)
        s.orientation = quat_multiply_np(s.orientation, delta_q)
        s.orientation /= np.linalg.norm(s.orientation)  # Normalize
        self._update_R_cache()

        # Velocity update: v += (R @ a + g) * dt
        a_world = self._R_cache @ s.acceleration
        s.velocity = s.velocity + (a_world + s.gravity) * dt

        if propagate_cov:
            self._propagate_covariance(dt)

    def _propagate_covariance(self, dt: float) -> None:
        """Propagate error-state covariance.

        P_new = F @ P @ F.T + Q

        Uses pre-allocated F/Q matrices to avoid per-call allocation.
        """
        s = self.state
        F = self._F
        R = self._R_cache
        p, r, v = LioState.POS_IDX, LioState.ROT_IDX, LioState.VEL_IDX
        o, a, g = LioState.OMG_IDX, LioState.ACC_IDX, LioState.GRAV_IDX

        # Update variable blocks in pre-allocated F (identity diagonal is permanent)
        # dp/dv = I * dt  (diagonal entries only)
        F[p, v] = F[p + 1, v + 1] = F[p + 2, v + 2] = dt

        # dq/domg = I * dt
        F[r, o] = F[r + 1, o + 1] = F[r + 2, o + 2] = dt

        # dv/dq = -R @ [a]× * dt  (full 3×3 block)
        F[v : v + 3, r : r + 3] = -R @ skew_symmetric_np(s.acceleration) * dt

        # dv/da = R * dt
        F[v : v + 3, a : a + 3] = R * dt

        # dv/dg = I * dt
        F[v, g] = F[v + 1, g + 1] = F[v + 2, g + 2] = dt

        # Update Q diagonal from pre-computed coefficients
        np.fill_diagonal(self._Q, self._Q_diag_coeffs * (dt * dt))

        # P = F @ P @ F.T + Q
        self.cov.P = F @ self.cov.P @ F.T + self._Q

    def _update_R_cache(self) -> None:
        """Update cached rotation matrix from current quaternion (in-place)."""
        q = self.state.orientation
        x, y, z, w = q

        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        R = self._R_cache
        R[0, 0] = 1 - 2 * (yy + zz)
        R[0, 1] = 2 * (xy - wz)
        R[0, 2] = 2 * (xz + wy)
        R[1, 0] = 2 * (xy + wz)
        R[1, 1] = 1 - 2 * (xx + zz)
        R[1, 2] = 2 * (yz - wx)
        R[2, 0] = 2 * (xz - wy)
        R[2, 1] = 2 * (yz + wx)
        R[2, 2] = 1 - 2 * (xx + yy)

    @property
    def rotation_matrix(self) -> NDArray[np.float64]:
        """Current rotation matrix (cached, read-only)."""
        return self._R_cache

    def update_imu(self, gyro: NDArray, accel: NDArray) -> None:
        """IMU measurement update (output mode).

        In output mode, IMU measurements are observations of the estimated
        angular velocity and acceleration, corrected for biases.

        Args:
            gyro: Measured angular velocity [3] in rad/s
            accel: Measured linear acceleration [3] in m/s²
        """
        s = self.state

        # Handle initialization - accumulate samples to estimate gravity
        if not self.initialized:
            self._accumulate_imu_init(gyro, accel)
            return

        # Innovation: z = measurement - predicted
        z_gyro = gyro - s.angular_velocity - s.gyro_bias
        z_accel = accel - s.acceleration - s.accel_bias
        z = np.concatenate([z_gyro, z_accel])

        # Measurement noise
        R = self.measurement_noise.imu_R()

        # Kalman update (H_imu is static, pre-allocated in __init__)
        self._kalman_update(z, self._H_imu, R)

    def _accumulate_imu_init(self, gyro: NDArray, accel: NDArray) -> None:
        """Accumulate IMU samples for initialization."""
        self.imu_init_count += 1

        # Running average
        alpha = 1.0 / self.imu_init_count
        self.mean_accel = self.mean_accel + alpha * (accel - self.mean_accel)
        self.mean_gyro = self.mean_gyro + alpha * (gyro - self.mean_gyro)

        if self.imu_init_count >= self.imu_init_samples:
            self._finish_imu_init()

    def _finish_imu_init(self) -> None:
        """Complete IMU initialization - estimate gravity and initial orientation."""
        # Gravity is opposite of mean accelerometer reading (assuming stationary)
        gravity_body = -self.mean_accel
        gravity_magnitude = np.linalg.norm(gravity_body)

        # Normalize to get gravity direction in body frame
        gravity_dir_body = gravity_body / gravity_magnitude

        # Expected gravity direction in world frame (down)
        gravity_dir_world = np.array([0, 0, -1], dtype=np.float64)

        # Compute rotation to align body gravity with world gravity
        # Using Rodrigues' formula
        v = np.cross(gravity_dir_body, gravity_dir_world)
        s = np.linalg.norm(v)
        c = np.dot(gravity_dir_body, gravity_dir_world)

        if s < 1e-6:
            # Nearly aligned or opposite
            R_init = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = skew_symmetric_np(v.astype(np.float64))
            R_init = np.eye(3) + vx + vx @ vx * (1 - c) / (s * s)

        # Convert to quaternion
        # Using Shepperd's method
        trace = R_init[0, 0] + R_init[1, 1] + R_init[2, 2]
        if trace > 0:
            s_q = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s_q
            x = (R_init[2, 1] - R_init[1, 2]) * s_q
            y = (R_init[0, 2] - R_init[2, 0]) * s_q
            z = (R_init[1, 0] - R_init[0, 1]) * s_q
        else:
            if R_init[0, 0] > R_init[1, 1] and R_init[0, 0] > R_init[2, 2]:
                s_q = 2.0 * np.sqrt(1.0 + R_init[0, 0] - R_init[1, 1] - R_init[2, 2])
                w = (R_init[2, 1] - R_init[1, 2]) / s_q
                x = 0.25 * s_q
                y = (R_init[0, 1] + R_init[1, 0]) / s_q
                z = (R_init[0, 2] + R_init[2, 0]) / s_q
            elif R_init[1, 1] > R_init[2, 2]:
                s_q = 2.0 * np.sqrt(1.0 + R_init[1, 1] - R_init[0, 0] - R_init[2, 2])
                w = (R_init[0, 2] - R_init[2, 0]) / s_q
                x = (R_init[0, 1] + R_init[1, 0]) / s_q
                y = 0.25 * s_q
                z = (R_init[1, 2] + R_init[2, 1]) / s_q
            else:
                s_q = 2.0 * np.sqrt(1.0 + R_init[2, 2] - R_init[0, 0] - R_init[1, 1])
                w = (R_init[1, 0] - R_init[0, 1]) / s_q
                x = (R_init[0, 2] + R_init[2, 0]) / s_q
                y = (R_init[1, 2] + R_init[2, 1]) / s_q
                z = 0.25 * s_q

        q_init = np.array([x, y, z, w])
        q_init /= np.linalg.norm(q_init)

        # Set initial state
        self.state.orientation = q_init
        self._update_R_cache()
        self.state.gravity = np.array([0, 0, -gravity_magnitude])
        self.state.gyro_bias = self.mean_gyro.copy()  # Initial gyro bias estimate
        self.state.acceleration = np.array([0, 0, gravity_magnitude])  # Counteract gravity

        self.initialized = True
        print(
            f"ESKF initialized: gravity={gravity_magnitude:.3f} m/s², "
            f"gyro_bias={np.linalg.norm(self.mean_gyro):.4f} rad/s"
        )

    def update_lidar_batch(
        self,
        points_body: NDArray[np.float32],
        normals: NDArray[np.float32],
        distances: NDArray[np.float32],
        max_iterations: int = 3,
    ) -> int:
        """Iterated batch LiDAR measurement update.

        Uses iterated EKF approach from Point-LIO: re-linearizes the measurement
        model around the updated state for better convergence.

        Args:
            points_body: Points in body frame [N, 3]
            normals: Plane normals in world frame [N, 3]
            distances: Plane distances (n·p + d = 0) [N]
            max_iterations: Maximum iterations for convergence

        Returns:
            Number of points used in update
        """
        if not self.initialized:
            return 0

        n_points = len(points_body)
        if n_points == 0:
            return 0

        # Measurement noise variance (scalar, same for all points)
        r_var = self.measurement_noise.lidar_R()

        # Iterated EKF: re-linearize around updated state
        for iteration in range(max_iterations):
            # Transform points to world frame with CURRENT state
            R = self._R_cache
            points_world = (points_body @ R.T) + self.state.position

            # Compute residuals: z = -(n·p_world + d)
            residuals = -(np.sum(normals * points_world, axis=1) + distances)

            # Check convergence (mean absolute residual)
            mean_residual = np.mean(np.abs(residuals))
            if iteration > 0 and mean_residual < 0.01:  # 1cm convergence
                break

            # Vectorized Jacobian computation
            # h(x) = n^T @ (R @ p_b + t) + d
            # dh/dt = n^T (position part is just the normal)
            # dh/dδθ: for right-perturbation R_new = R @ exp([δθ]×)
            #   d(R @ p_b)/dδθ = -R @ [p_b]×
            #   dh/dδθ = -n^T @ R @ [p_b]× = -[p_b]× @ (R^T @ n) = p_b × (R^T @ n)

            # Compute R^T @ n for all points: [N, 3]
            Rtn = normals @ R  # [N, 3] @ [3, 3] = [N, 3] (this is R^T @ n row-wise)

            # Rotation Jacobian: p_b × (R^T @ n)
            rot_jacobian = np.cross(points_body, Rtn)  # [N, 3]

            # Build full Jacobian H [N, ERROR_DIM]
            n = LioState.ERROR_DIM
            H = np.zeros((n_points, n), dtype=np.float64)
            H[:, LioState.POS_IDX : LioState.POS_IDX + 3] = normals
            H[:, LioState.ROT_IDX : LioState.ROT_IDX + 3] = rot_jacobian

            # Kalman update
            self._kalman_update(residuals, H, r_var)

        return n_points

    def _kalman_update(
        self, z: NDArray, H: NDArray, R: NDArray | float
    ) -> None:
        """Perform Kalman update step using NumPy.

        When R is a scalar, it is treated as isotropic noise (R = σ²I) and
        the Woodbury identity is used to work in state-space (n×n) instead
        of measurement-space (m×m).  This turns an O(m³) solve into O(n³)
        which is dramatically faster when m >> n (e.g. 300 LiDAR points vs
        24-dim state).

        When R is a matrix, falls back to the standard formulation.

        Args:
            z: Innovation vector [m]
            H: Measurement Jacobian [m, n]
            R: Measurement noise — scalar σ² for isotropic, or [m, m] matrix
        """
        P = self.cov.P
        n = P.shape[0]
        m = H.shape[0]

        if np.isscalar(R):
            # Fast path: R = σ²I — Woodbury identity gives K via n×n solve
            # instead of m×m (e.g. 24×24 instead of 300×300).
            #
            # K = P Hᵀ (H P Hᵀ + σ²I)⁻¹   ... standard: m×m solve
            #   = (σ²I + P HᵀH)⁻¹ P Hᵀ    ... Woodbury: n×n solve
            sigma2 = float(R)
            PHt = P @ H.T                          # [n, m]
            A = sigma2 * self._I_n + PHt @ H       # [n, n]
            K = np.linalg.solve(A, PHt)             # [n, m]

            dx = K @ z
            self._apply_error_state(dx)

            # Joseph form for numerical stability (keeps P positive-definite)
            # K R Kᵀ = σ² K Kᵀ  (no m×m R matrix needed)
            I_KH = self._I_n - K @ H               # [n, n]
            self.cov.P = I_KH @ P @ I_KH.T + sigma2 * (K @ K.T)
            self.cov.P = 0.5 * (self.cov.P + self.cov.P.T)
        else:
            # General case: R is a full matrix
            PHt = P @ H.T       # [n, m]
            S = H @ PHt + R     # [m, m]

            if m == 1:
                K = PHt * (1.0 / S[0, 0])
            else:
                K = np.linalg.solve(S.T, PHt.T).T

            dx = K @ z
            self._apply_error_state(dx)

            # Joseph form
            I_KH = self._I_n - K @ H
            self.cov.P = I_KH @ P @ I_KH.T + K @ R @ K.T
            self.cov.P = 0.5 * (self.cov.P + self.cov.P.T)

    def _apply_error_state(self, dx: NDArray[np.float64]) -> None:
        """Apply error state correction to nominal state.

        Args:
            dx: Error state vector [ERROR_DIM]
        """
        s = self.state

        # Position
        s.position += dx[LioState.POS_IDX : LioState.POS_IDX + 3]

        # Orientation (multiplicative)
        dq = so3_exp_np(dx[LioState.ROT_IDX : LioState.ROT_IDX + 3])
        s.orientation = quat_multiply_np(s.orientation, dq)
        s.orientation /= np.linalg.norm(s.orientation)
        self._update_R_cache()

        # Velocity
        s.velocity += dx[LioState.VEL_IDX : LioState.VEL_IDX + 3]

        # Angular velocity
        s.angular_velocity += dx[LioState.OMG_IDX : LioState.OMG_IDX + 3]

        # Acceleration
        s.acceleration += dx[LioState.ACC_IDX : LioState.ACC_IDX + 3]

        # Gyro bias
        s.gyro_bias += dx[LioState.BG_IDX : LioState.BG_IDX + 3]

        # Accel bias
        s.accel_bias += dx[LioState.BA_IDX : LioState.BA_IDX + 3]

        # Gravity
        s.gravity += dx[LioState.GRAV_IDX : LioState.GRAV_IDX + 3]

    def get_pose(self) -> tuple[NDArray, NDArray, NDArray]:
        """Get current pose estimate.

        Returns:
            Tuple of (position [3], orientation [4], velocity [3])
        """
        return (
            self.state.position.copy(),
            self.state.orientation.copy(),
            self.state.velocity.copy(),
        )

    def get_uncertainty(self) -> tuple[float, float]:
        """Get position and orientation uncertainty from covariance.

        Returns:
            Tuple of (position_std, orientation_std) in meters and radians
        """
        P = self.cov.P

        # Position uncertainty: sqrt of trace of position covariance (indices 0-2)
        pos_var = P[0, 0] + P[1, 1] + P[2, 2]
        pos_std = float(np.sqrt(pos_var))

        # Orientation uncertainty: sqrt of trace of orientation covariance (indices 3-5)
        ori_var = P[3, 3] + P[4, 4] + P[5, 5]
        ori_std = float(np.sqrt(ori_var))

        return pos_std, ori_std
