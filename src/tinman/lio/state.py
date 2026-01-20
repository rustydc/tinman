"""LIO state representation and covariance management.

Uses NumPy for covariance operations (faster than MLX for small matrices).
State uses output mode: angular velocity and acceleration are estimated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray


@dataclass
class LioState:
    """Full LIO state vector (output mode).

    Output mode estimates angular velocity and acceleration as states,
    rather than using raw IMU as input. This provides:
    - Smoother interpolation between measurements
    - Better handling of asynchronous IMU/LiDAR data
    - Filtered ω and a for point-by-point propagation

    State dimension: 30 DOF
    Error state dimension: 27 (orientation uses 3-param error)
    """

    # Core state - world frame
    position: NDArray[np.float64]  # [3] meters
    orientation: NDArray[np.float64]  # [4] quaternion [x,y,z,w]
    velocity: NDArray[np.float64]  # [3] m/s

    # Estimated IMU outputs - body frame
    angular_velocity: NDArray[np.float64]  # [3] rad/s (estimated, not measured)
    acceleration: NDArray[np.float64]  # [3] m/s² (estimated, not measured)

    # Biases - body frame
    gyro_bias: NDArray[np.float64]  # [3] rad/s
    accel_bias: NDArray[np.float64]  # [3] m/s²

    # Gravity vector - world frame
    gravity: NDArray[np.float64]  # [3] m/s²

    # LiDAR-IMU extrinsics (optional, can be fixed or estimated)
    lidar_R_imu: NDArray[np.float64] = field(
        default_factory=lambda: np.eye(3, dtype=np.float64)
    )  # [3,3] rotation
    lidar_t_imu: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )  # [3] translation

    # Error state indices (for covariance matrix)
    # Total: 3+3+3+3+3+3+3+3 = 24 (without extrinsics)
    # With extrinsics: 24 + 3 + 3 = 30
    POS_IDX = 0  # position error [0:3]
    ROT_IDX = 3  # rotation error [3:6] (so3)
    VEL_IDX = 6  # velocity error [6:9]
    OMG_IDX = 9  # angular velocity error [9:12]
    ACC_IDX = 12  # acceleration error [12:15]
    BG_IDX = 15  # gyro bias error [15:18]
    BA_IDX = 18  # accel bias error [18:21]
    GRAV_IDX = 21  # gravity error [21:24]
    # Extrinsics (if estimating)
    EXT_R_IDX = 24  # extrinsic rotation error [24:27]
    EXT_T_IDX = 27  # extrinsic translation error [27:30]

    ERROR_DIM = 24  # Without extrinsic estimation
    ERROR_DIM_WITH_EXT = 30  # With extrinsic estimation

    @staticmethod
    def identity(gravity_magnitude: float = 9.81) -> LioState:
        """Create identity/initial state.

        Args:
            gravity_magnitude: Expected gravity magnitude (default 9.81 m/s²)

        Returns:
            Initial state at origin with identity orientation
        """
        return LioState(
            position=np.zeros(3, dtype=np.float64),
            orientation=np.array([0, 0, 0, 1], dtype=np.float64),  # identity
            velocity=np.zeros(3, dtype=np.float64),
            angular_velocity=np.zeros(3, dtype=np.float64),
            acceleration=np.zeros(3, dtype=np.float64),
            gyro_bias=np.zeros(3, dtype=np.float64),
            accel_bias=np.zeros(3, dtype=np.float64),
            gravity=np.array([0, 0, -gravity_magnitude], dtype=np.float64),
        )

    def copy(self) -> LioState:
        """Create a deep copy of the state."""
        return LioState(
            position=self.position.copy(),
            orientation=self.orientation.copy(),
            velocity=self.velocity.copy(),
            angular_velocity=self.angular_velocity.copy(),
            acceleration=self.acceleration.copy(),
            gyro_bias=self.gyro_bias.copy(),
            accel_bias=self.accel_bias.copy(),
            gravity=self.gravity.copy(),
            lidar_R_imu=self.lidar_R_imu.copy(),
            lidar_t_imu=self.lidar_t_imu.copy(),
        )

    def to_mlx(self) -> dict[str, mx.array]:
        """Convert state to MLX arrays for GPU operations."""
        return {
            "position": mx.array(self.position),
            "orientation": mx.array(self.orientation),
            "velocity": mx.array(self.velocity),
            "angular_velocity": mx.array(self.angular_velocity),
            "acceleration": mx.array(self.acceleration),
            "gyro_bias": mx.array(self.gyro_bias),
            "accel_bias": mx.array(self.accel_bias),
            "gravity": mx.array(self.gravity),
        }


@dataclass
class LioCovariance:
    """Error-state covariance matrix.

    Uses NumPy for matrix operations (faster than MLX for small matrices).
    """

    P: NDArray[np.float64]  # [ERROR_DIM, ERROR_DIM]

    @staticmethod
    def initial(
        pos_std: float = 0.001,
        rot_std: float = 0.001,
        vel_std: float = 0.1,
        omg_std: float = 0.01,
        acc_std: float = 0.1,
        bg_std: float = 0.0001,
        ba_std: float = 0.0001,
        grav_std: float = 0.01,
        error_dim: int = LioState.ERROR_DIM,
    ) -> LioCovariance:
        """Create initial covariance with given standard deviations.

        Args:
            pos_std: Position uncertainty (meters)
            rot_std: Rotation uncertainty (radians)
            vel_std: Velocity uncertainty (m/s)
            omg_std: Angular velocity uncertainty (rad/s)
            acc_std: Acceleration uncertainty (m/s²)
            bg_std: Gyro bias uncertainty (rad/s)
            ba_std: Accel bias uncertainty (m/s²)
            grav_std: Gravity uncertainty (m/s²)
            error_dim: Error state dimension

        Returns:
            Initial covariance matrix
        """
        stds = np.array(
            [
                pos_std,
                pos_std,
                pos_std,  # position
                rot_std,
                rot_std,
                rot_std,  # rotation
                vel_std,
                vel_std,
                vel_std,  # velocity
                omg_std,
                omg_std,
                omg_std,  # angular velocity
                acc_std,
                acc_std,
                acc_std,  # acceleration
                bg_std,
                bg_std,
                bg_std,  # gyro bias
                ba_std,
                ba_std,
                ba_std,  # accel bias
                grav_std,
                grav_std,
                grav_std,  # gravity
            ],
            dtype=np.float64,
        )[:error_dim]

        return LioCovariance(P=np.diag(stds**2))

    def to_numpy(self) -> NDArray[np.float64]:
        """Convert to NumPy array."""
        return self.P.copy()

    def condition_number(self) -> float:
        """Compute condition number for numerical stability check."""
        eigvals = np.linalg.eigvalsh(self.P)
        min_pos = eigvals[eigvals > 1e-10].min() if np.any(eigvals > 1e-10) else 1e-10
        return float(np.max(eigvals) / min_pos)


@dataclass
class ProcessNoise:
    """Process noise parameters for the ESKF.

    These control how quickly uncertainty grows during prediction.
    Tuned to match Point-LIO settings for output mode.
    """

    # Velocity random walk (m/s/√s)
    vel_noise: float = 0.01

    # Angular velocity random walk (rad/s/√s)
    # NOTE: This is set high (1000) in Point-LIO output mode to ensure
    # the filter trusts gyro measurements heavily and angular velocity
    # converges quickly to the true value.
    gyro_noise: float = 1000.0

    # Acceleration random walk (m/s²/√s)
    # Also set high in Point-LIO output mode
    accel_noise: float = 100.0

    # Gyro bias instability (rad/s²/√s)
    gyro_bias_noise: float = 0.0001

    # Accel bias instability (m/s³/√s)
    accel_bias_noise: float = 0.0001

    def build_Q_matrix(self, dt: float, error_dim: int = LioState.ERROR_DIM) -> NDArray[np.float64]:
        """Build process noise covariance matrix.

        Args:
            dt: Time step in seconds
            error_dim: Error state dimension

        Returns:
            Process noise covariance matrix [error_dim, error_dim]
        """
        Q = np.zeros((error_dim, error_dim), dtype=np.float64)

        # Velocity noise (affects velocity state)
        vel_var = (self.vel_noise * dt) ** 2
        vi, vj = LioState.VEL_IDX, LioState.VEL_IDX + 3
        Q[vi:vj, vi:vj] = np.eye(3) * vel_var

        # Angular velocity noise
        omg_var = (self.gyro_noise * dt) ** 2
        oi, oj = LioState.OMG_IDX, LioState.OMG_IDX + 3
        Q[oi:oj, oi:oj] = np.eye(3) * omg_var

        # Acceleration noise
        acc_var = (self.accel_noise * dt) ** 2
        ai, aj = LioState.ACC_IDX, LioState.ACC_IDX + 3
        Q[ai:aj, ai:aj] = np.eye(3) * acc_var

        # Gyro bias noise
        bg_var = (self.gyro_bias_noise * dt) ** 2
        bgi, bgj = LioState.BG_IDX, LioState.BG_IDX + 3
        Q[bgi:bgj, bgi:bgj] = np.eye(3) * bg_var

        # Accel bias noise
        ba_var = (self.accel_bias_noise * dt) ** 2
        bai, baj = LioState.BA_IDX, LioState.BA_IDX + 3
        Q[bai:baj, bai:baj] = np.eye(3) * ba_var

        return Q


@dataclass
class MeasurementNoise:
    """Measurement noise parameters."""

    # LiDAR point-to-plane noise (meters)
    lidar_point_noise: float = 0.01

    # IMU gyroscope noise (rad/s) - matches Point-LIO L2 config
    imu_gyro_noise: float = 0.1

    # IMU accelerometer noise (m/s²) - matches Point-LIO L2 config
    imu_accel_noise: float = 0.1

    def lidar_R(self) -> float:
        """LiDAR measurement noise variance."""
        return self.lidar_point_noise**2

    def imu_R(self) -> NDArray[np.float64]:
        """IMU measurement noise covariance [6, 6]."""
        return np.diag(
            np.array(
                [
                    self.imu_gyro_noise**2,
                    self.imu_gyro_noise**2,
                    self.imu_gyro_noise**2,
                    self.imu_accel_noise**2,
                    self.imu_accel_noise**2,
                    self.imu_accel_noise**2,
                ],
                dtype=np.float64,
            )
        )
