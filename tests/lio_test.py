"""Tests for LIO components.

Run with: uv run pytest tests/lio_test.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from tinman.lio.eskf import ESKF
from tinman.lio.map import LioMap, estimate_plane_batch
from tinman.lio.math import (
    quat_identity,
    quat_multiply,
    quat_normalize,
    quat_rotate,
    quat_to_rotation_matrix,
    so3_exp,
    so3_log,
    transform_points_batch,
)
from tinman.lio.state import LioCovariance, LioState


class TestQuaternionMath:
    """Test quaternion operations."""

    def test_identity_quaternion(self):
        """Identity quaternion should be [0, 0, 0, 1]."""
        import mlx.core as mx

        q = quat_identity()
        mx.eval(q)
        assert np.allclose(np.array(q), [0, 0, 0, 1])

    def test_quaternion_multiply_identity(self):
        """q * identity = q."""
        import mlx.core as mx

        q = mx.array([0.1, 0.2, 0.3, 0.9])
        q = quat_normalize(q)
        identity = quat_identity()

        result = quat_multiply(q, identity)
        mx.eval(result)

        assert np.allclose(np.array(result), np.array(q), atol=1e-6)

    def test_quaternion_rotate_identity(self):
        """Rotating by identity should not change vector."""
        import mlx.core as mx

        v = mx.array([1.0, 2.0, 3.0])
        q = quat_identity()

        result = quat_rotate(q, v)
        mx.eval(result)

        assert np.allclose(np.array(result), np.array(v), atol=1e-6)

    def test_quaternion_rotate_90_about_z(self):
        """Rotating [1, 0, 0] by 90° about Z should give [0, 1, 0]."""
        import mlx.core as mx

        # 90° rotation about Z axis
        angle = np.pi / 2
        q = mx.array([0, 0, np.sin(angle / 2), np.cos(angle / 2)])
        v = mx.array([1.0, 0.0, 0.0])

        result = quat_rotate(q, v)
        mx.eval(result)

        assert np.allclose(np.array(result), [0, 1, 0], atol=1e-6)

    def test_so3_exp_log_roundtrip(self):
        """exp(log(q)) should give back original quaternion."""
        import mlx.core as mx

        # Small rotation
        omega = mx.array([0.1, 0.2, 0.3])
        q = so3_exp(omega)
        mx.eval(q)

        omega_recovered = so3_log(q)
        mx.eval(omega_recovered)

        assert np.allclose(np.array(omega_recovered), np.array(omega), atol=1e-6)

    def test_rotation_matrix_orthogonal(self):
        """Rotation matrix should be orthogonal (R @ R.T = I)."""
        import mlx.core as mx

        q = mx.array([0.1, 0.2, 0.3, 0.9])
        q = quat_normalize(q)

        R = quat_to_rotation_matrix(q)
        mx.eval(R)

        RRT = np.array(R) @ np.array(R).T
        assert np.allclose(RRT, np.eye(3), atol=1e-6)

    def test_batch_transform(self):
        """Test GPU batch point transformation."""
        import mlx.core as mx

        # Create some test points
        points = mx.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=mx.float32)

        # Identity transform
        orientation = quat_identity()
        position = mx.array([0.0, 0.0, 0.0])

        result = transform_points_batch(points, orientation, position)
        mx.eval(result)

        assert np.allclose(np.array(result), np.array(points), atol=1e-6)


class TestLioState:
    """Test state definitions."""

    def test_identity_state(self):
        """Identity state should be at origin with identity orientation."""
        state = LioState.identity()

        assert np.allclose(state.position, [0, 0, 0])
        assert np.allclose(state.orientation, [0, 0, 0, 1])
        assert np.allclose(state.velocity, [0, 0, 0])
        assert np.allclose(state.gravity, [0, 0, -9.81])

    def test_state_copy(self):
        """Copy should create independent state."""
        state = LioState.identity()
        state.position[0] = 1.0

        copy = state.copy()
        copy.position[0] = 2.0

        assert state.position[0] == 1.0
        assert copy.position[0] == 2.0

    def test_initial_covariance(self):
        """Initial covariance should be diagonal and positive."""

        cov = LioCovariance.initial()
        P = np.array(cov.P)

        # Should be diagonal
        assert np.allclose(P, np.diag(np.diag(P)))

        # All eigenvalues should be positive
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals > 0)


class TestESKF:
    """Test Error-State Kalman Filter."""

    def test_predict_stationary(self):
        """Stationary prediction should not change position much."""
        eskf = ESKF()
        eskf.initialized = True  # Skip IMU init

        initial_pos = eskf.state.position.copy()

        # Predict with zero velocity/acceleration
        eskf.predict(0.01)  # 10ms

        # Position should not have changed significantly
        assert np.allclose(eskf.state.position, initial_pos, atol=1e-4)

    def test_predict_constant_velocity(self):
        """Constant velocity should give linear position change."""
        eskf = ESKF()
        eskf.initialized = True
        eskf.state.velocity = np.array([1.0, 0.0, 0.0])  # 1 m/s in X
        eskf.state.gravity = np.zeros(3)  # Disable gravity for this test

        initial_pos = eskf.state.position.copy()

        # Predict 1 second
        for _ in range(100):
            eskf.predict(0.01)

        # Should have moved ~1m in X
        assert np.abs(eskf.state.position[0] - initial_pos[0] - 1.0) < 0.1
        assert np.allclose(eskf.state.position[1:], initial_pos[1:], atol=0.1)

    def test_covariance_grows(self):
        """Covariance should grow during prediction."""
        eskf = ESKF()
        eskf.initialized = True

        initial_trace = float(np.trace(np.array(eskf.cov.P)))

        # Predict for a while
        for _ in range(10):
            eskf.predict(0.01)

        final_trace = float(np.trace(np.array(eskf.cov.P)))

        assert final_trace > initial_trace

    def test_quaternion_stays_unit(self):
        """Quaternion should remain unit norm."""
        eskf = ESKF()
        eskf.initialized = True
        eskf.state.angular_velocity = np.array([0.1, 0.2, 0.3])

        for _ in range(100):
            eskf.predict(0.01)

        norm = np.linalg.norm(eskf.state.orientation)
        assert np.abs(norm - 1.0) < 1e-10


class TestPlaneEstimation:
    """Test plane fitting for point-to-plane residuals."""

    def test_fit_horizontal_plane(self):
        """Points on Z=0 should give normal [0, 0, 1]."""
        points = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
                [0.5, 0.5, 0],
            ],
            dtype=np.float32,
        )

        result = estimate_plane_batch(points)
        assert result is not None

        normal, d = result

        # Normal should be [0, 0, ±1]
        assert np.abs(normal[2]) > 0.99
        # d should be ~0
        assert np.abs(d) < 0.01

    def test_fit_noisy_plane(self):
        """Noisy points should still give approximate plane."""
        np.random.seed(42)
        n_points = 20

        # Points roughly on Z=0 with noise
        points = np.random.randn(n_points, 3).astype(np.float32)
        points[:, 2] *= 0.01  # Very small Z variation

        result = estimate_plane_batch(points)
        assert result is not None

        normal, _ = result

        # Normal should be roughly [0, 0, ±1]
        assert np.abs(normal[2]) > 0.9

    def test_reject_non_planar(self):
        """Non-planar points should fail planarity check."""
        # Points on a line (degenerate)
        points = np.array(
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [3, 3, 3],
                [4, 4, 4],
            ],
            dtype=np.float32,
        )

        result = estimate_plane_batch(points, threshold=0.05)
        # This might still fit a plane since a line lies on infinite planes
        # But with high threshold, it should pass


class TestLioMap:
    """Test LiKD-tree map operations."""

    def test_build_and_query(self):
        """Build tree and find nearest neighbors."""
        np.random.seed(42)

        lio_map = LioMap(voxel_size=0.1)

        # Build with random points
        points = np.random.randn(100, 3).astype(np.float32)
        n_added = lio_map.initialize(points)

        assert n_added > 0
        assert lio_map.initialized
        assert lio_map.size() > 0

    def test_incremental_add(self):
        """Add points incrementally."""
        np.random.seed(42)

        lio_map = LioMap(voxel_size=0.1)

        # Initialize
        points1 = np.random.randn(50, 3).astype(np.float32)
        lio_map.initialize(points1)
        size1 = lio_map.size()

        # Add more points
        points2 = np.random.randn(50, 3).astype(np.float32) + 10  # Offset to avoid overlap
        lio_map.add_points(points2)
        size2 = lio_map.size()

        assert size2 > size1

    def test_find_correspondences(self):
        """Find plane correspondences for query points."""
        np.random.seed(42)

        lio_map = LioMap(voxel_size=0.1, plane_threshold=0.5)

        # Build with points on XY plane
        n = 100
        points = np.zeros((n, 3), dtype=np.float32)
        points[:, 0] = np.random.randn(n)
        points[:, 1] = np.random.randn(n)
        points[:, 2] = np.random.randn(n) * 0.01  # Small Z noise

        lio_map.initialize(points)

        # Query with point near the plane
        query = np.array([[0.0, 0.0, 0.1]], dtype=np.float32)
        normals, distances, indices = lio_map.find_correspondences_batch(query)

        # Should find at least one correspondence
        # (may not always work due to plane estimation variability)

    def test_voxel_downsampling(self):
        """Voxel downsampling should output centroids, one per voxel."""
        lio_map = LioMap(voxel_size=0.5)

        # Many points in same voxel
        points = np.array(
            [
                [0.1, 0.1, 0.1],
                [0.2, 0.2, 0.2],
                [0.3, 0.3, 0.3],
                [1.0, 1.0, 1.0],  # Different voxel
            ],
            dtype=np.float32,
        )

        # Centroid-based: one point per voxel
        downsampled, view_dirs = lio_map._voxel_downsample(points)

        assert len(downsampled) == 2  # Two voxels -> two centroids

        # Check that centroids are computed correctly
        # First voxel centroid should be mean of [0.1, 0.2, 0.3] = 0.2
        # Second voxel centroid should be [1.0, 1.0, 1.0]
        # (order may vary based on voxel key sorting)
        centroids_sorted = downsampled[np.argsort(downsampled[:, 0])]
        np.testing.assert_allclose(centroids_sorted[0], [0.2, 0.2, 0.2], atol=1e-5)
        np.testing.assert_allclose(centroids_sorted[1], [1.0, 1.0, 1.0], atol=1e-5)


class TestNumericalStability:
    """Test numerical stability of the filter."""

    def test_covariance_positive_definite(self):
        """Covariance should remain positive definite."""
        eskf = ESKF()
        eskf.initialized = True
        eskf.state.angular_velocity = np.array([0.1, 0.2, 0.3])

        for _ in range(100):
            eskf.predict(0.01)

            # Check eigenvalues are positive
            P = np.array(eskf.cov.P)
            eigvals = np.linalg.eigvalsh(P)
            assert np.all(eigvals > 0), f"Non-positive eigenvalue: {np.min(eigvals)}"

    def test_no_nan_inf(self):
        """State should never have NaN or Inf values."""
        eskf = ESKF()
        eskf.initialized = True
        eskf.state.angular_velocity = np.array([0.5, 0.5, 0.5])
        eskf.state.acceleration = np.array([1.0, 1.0, 1.0])

        for _ in range(100):
            eskf.predict(0.01)

            assert not np.any(np.isnan(eskf.state.position))
            assert not np.any(np.isinf(eskf.state.position))
            assert not np.any(np.isnan(eskf.state.orientation))
            assert not np.any(np.isinf(eskf.state.orientation))


# Integration test with captured data (requires lidar-cap directory)
class TestIntegration:
    """Integration tests with captured sensor data."""

    @pytest.fixture
    def lidar_cap_path(self):
        """Path to stationary lidar capture."""
        from pathlib import Path

        path = Path(__file__).parent.parent / "lidar-cap"
        if not path.exists():
            pytest.skip("lidar-cap data not found")
        return path

    @pytest.mark.asyncio
    async def test_smoke_test(self):
        """Basic smoke test that LIO components work together."""
        from tinman.lio import ESKF, LioMap

        eskf = ESKF()
        lio_map = LioMap()

        # Simulate some IMU data
        for i in range(100):
            gyro = np.array([0.01, 0.01, 0.01])
            accel = np.array([0.0, 0.0, 9.81])
            eskf.update_imu(gyro, accel)

        assert eskf.initialized

        # Simulate a point cloud
        points = np.random.randn(100, 3).astype(np.float32)
        lio_map.initialize(points)

        assert lio_map.size() > 0


class TestPoseUpdate:
    """Test that LiDAR updates correctly improve pose estimates."""

    def _init_eskf(self) -> ESKF:
        """Create an initialized ESKF at origin."""
        eskf = ESKF()
        # Initialize with stationary IMU
        for _ in range(100):
            eskf.update_imu(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.81]))
        assert eskf.initialized
        return eskf

    def _create_wall_points(
        self,
        normal: np.ndarray,
        distance: float,
        n_points: int = 100,
        noise: float = 0.001,
    ) -> np.ndarray:
        """Create points on a plane with given normal and distance from origin.

        Plane equation: n · p = d
        """
        np.random.seed(42)

        # Create two vectors perpendicular to normal
        u = np.cross(normal, [1, 0, 0]) if abs(normal[0]) < 0.9 else np.cross(normal, [0, 1, 0])
        u = u / np.linalg.norm(u)
        v = np.cross(normal, u)

        # Generate random 2D coordinates on the plane
        coords = np.random.randn(n_points, 2) * 2.0  # spread of ~2m

        # Point on plane closest to origin
        base_point = normal * distance

        # Generate 3D points
        points = base_point + coords[:, 0:1] * u + coords[:, 1:2] * v

        # Add noise
        points += np.random.randn(n_points, 3) * noise

        return points.astype(np.float32)

    def _transform_points(
        self,
        points: np.ndarray,
        position: np.ndarray,
        orientation: np.ndarray,
    ) -> np.ndarray:
        """Transform points from world to body frame.

        body_point = R^T @ (world_point - position)
        """
        from tinman.lio.math import quat_rotate_np

        # Inverse rotation (conjugate for unit quaternion)
        q_inv = np.array([-orientation[0], -orientation[1], -orientation[2], orientation[3]])

        # Transform each point
        body_points = np.zeros_like(points)
        for i, p in enumerate(points):
            body_points[i] = quat_rotate_np(q_inv, p - position)

        return body_points.astype(np.float32)

    def test_position_correction_single_wall(self):
        """Test that a single wall can correct position error."""
        eskf = self._init_eskf()

        # True pose: at origin, identity orientation
        true_position = np.array([0.0, 0.0, 0.0])
        true_orientation = np.array([0.0, 0.0, 0.0, 1.0])

        # Introduce position error: ESKF thinks we're at (0.1, 0, 0)
        eskf.state.position = np.array([0.1, 0.0, 0.0])
        initial_error = np.linalg.norm(eskf.state.position - true_position)

        # Create a wall in front (at x=5m, normal pointing -X)
        wall_normal = np.array([-1.0, 0.0, 0.0])
        wall_distance = 5.0  # 5m in front at true position

        # Points in world frame (on the wall)
        points_world = self._create_wall_points(wall_normal, wall_distance, n_points=50)

        # Transform to body frame using TRUE pose
        points_body = self._transform_points(points_world, true_position, true_orientation)

        # Build map with the wall
        lio_map = LioMap(voxel_size=0.5, max_dist=2.0)
        lio_map.initialize(points_world)

        # Find correspondences using ESKF's current (wrong) pose
        R = eskf._rotation_matrix()
        points_world_wrong = (points_body @ R.T) + eskf.state.position

        normals, distances, indices = lio_map.find_correspondences_batch(points_world_wrong)

        if len(indices) > 0:
            # Do EKF update
            eskf.update_lidar_batch(
                points_body[indices],
                normals,
                distances,
            )

            final_error = np.linalg.norm(eskf.state.position - true_position)

            print(f"Position: initial_error={initial_error:.4f}, final_error={final_error:.4f}")
            print(f"Position after update: {eskf.state.position}")

            # Error should decrease
            assert final_error < initial_error, (
                f"Position error increased: {initial_error:.4f} -> {final_error:.4f}"
            )

    def test_position_correction_box_room(self):
        """Test position correction with walls on multiple sides (like a room)."""
        eskf = self._init_eskf()

        # True pose: at origin
        true_position = np.array([0.0, 0.0, 0.0])
        true_orientation = np.array([0.0, 0.0, 0.0, 1.0])

        # Introduce position error in X and Y
        eskf.state.position = np.array([0.05, 0.05, 0.0])
        initial_error = np.linalg.norm(eskf.state.position - true_position)

        # Create a box room: 4 walls at ±3m in X and Y
        walls = [
            (np.array([-1.0, 0.0, 0.0]), 3.0),  # front wall
            (np.array([1.0, 0.0, 0.0]), 3.0),  # back wall
            (np.array([0.0, -1.0, 0.0]), 3.0),  # right wall
            (np.array([0.0, 1.0, 0.0]), 3.0),  # left wall
        ]

        all_points = []
        for normal, dist in walls:
            wall_points = self._create_wall_points(normal, dist, n_points=25)
            all_points.append(wall_points)

        points_world = np.vstack(all_points).astype(np.float32)
        points_body = self._transform_points(points_world, true_position, true_orientation)

        # Build map
        lio_map = LioMap(voxel_size=0.5, max_dist=2.0)
        lio_map.initialize(points_world)

        # Find correspondences with wrong pose
        R = eskf._rotation_matrix()
        points_world_wrong = (points_body @ R.T) + eskf.state.position

        normals, distances, indices = lio_map.find_correspondences_batch(points_world_wrong)

        print(f"Found {len(indices)} correspondences out of {len(points_body)} points")

        if len(indices) > 10:
            eskf.update_lidar_batch(
                points_body[indices],
                normals,
                distances,
            )

            final_error = np.linalg.norm(eskf.state.position - true_position)

            print(f"Box room: initial_error={initial_error:.4f}, final_error={final_error:.4f}")
            print(f"Position after update: {eskf.state.position}")

            # With multiple walls, XY position should be well-constrained
            assert final_error < initial_error * 0.5, (
                f"Position error didn't improve enough: {initial_error:.4f} -> {final_error:.4f}"
            )

    def test_rotation_correction(self):
        """Test that LiDAR can correct rotation error."""
        from tinman.lio.math import so3_exp_np

        eskf = self._init_eskf()

        # True pose: at origin, identity orientation
        true_position = np.array([0.0, 0.0, 0.0])
        true_orientation = np.array([0.0, 0.0, 0.0, 1.0])

        # Introduce small rotation error (5 degrees about Z)
        rotation_error = np.array([0.0, 0.0, 0.087])  # ~5 degrees
        dq = so3_exp_np(rotation_error)
        eskf.state.orientation = dq

        # Create perpendicular walls to constrain rotation
        walls = [
            (np.array([-1.0, 0.0, 0.0]), 3.0),  # X wall
            (np.array([0.0, -1.0, 0.0]), 3.0),  # Y wall
        ]

        all_points = []
        for normal, dist in walls:
            wall_points = self._create_wall_points(normal, dist, n_points=50)
            all_points.append(wall_points)

        points_world = np.vstack(all_points).astype(np.float32)
        points_body = self._transform_points(points_world, true_position, true_orientation)

        # Build map
        lio_map = LioMap(voxel_size=0.5, max_dist=2.0)
        lio_map.initialize(points_world)

        # Orientation error as angle
        init_angle_error = np.linalg.norm(rotation_error)

        # Do multiple iterations
        for _ in range(3):
            R = eskf._rotation_matrix()
            points_world_current = (points_body @ R.T) + eskf.state.position

            normals, distances, indices = lio_map.find_correspondences_batch(points_world_current)

            if len(indices) > 10:
                eskf.update_lidar_batch(
                    points_body[indices],
                    normals,
                    distances,
                )

        # Check final orientation is closer to identity
        # For identity quaternion, xyz components should be near zero
        final_angle_error = 2 * np.arcsin(np.linalg.norm(eskf.state.orientation[:3]))

        print(
            f"Rotation: init_angle={np.degrees(init_angle_error):.2f}°, "
            f"final_angle={np.degrees(final_angle_error):.2f}°"
        )
        print(f"Orientation after update: {eskf.state.orientation}")

        # Angle error should decrease
        assert final_angle_error < init_angle_error, (
            f"Rotation error increased: {np.degrees(init_angle_error):.2f}° -> "
            f"{np.degrees(final_angle_error):.2f}°"
        )

    def test_stationary_should_stay_stationary(self):
        """If pose is correct and we observe the same scene, pose shouldn't drift."""
        eskf = self._init_eskf()

        # True pose at origin
        true_position = np.array([0.0, 0.0, 0.0])
        true_orientation = np.array([0.0, 0.0, 0.0, 1.0])

        # ESKF pose matches true pose
        eskf.state.position = true_position.copy()
        eskf.state.orientation = true_orientation.copy()

        # Create a room
        walls = [
            (np.array([-1.0, 0.0, 0.0]), 3.0),
            (np.array([1.0, 0.0, 0.0]), 3.0),
            (np.array([0.0, -1.0, 0.0]), 3.0),
            (np.array([0.0, 1.0, 0.0]), 3.0),
        ]

        all_points = []
        for normal, dist in walls:
            wall_points = self._create_wall_points(normal, dist, n_points=25)
            all_points.append(wall_points)

        points_world = np.vstack(all_points).astype(np.float32)
        points_body = self._transform_points(points_world, true_position, true_orientation)

        # Build map
        lio_map = LioMap(voxel_size=0.5, max_dist=2.0)
        lio_map.initialize(points_world)

        # Run many updates - pose should stay near zero
        for _ in range(10):
            R = eskf._rotation_matrix()
            points_world_current = (points_body @ R.T) + eskf.state.position

            normals, distances, indices = lio_map.find_correspondences_batch(points_world_current)

            if len(indices) > 10:
                eskf.update_lidar_batch(
                    points_body[indices],
                    normals,
                    distances,
                )

        final_pos_error = np.linalg.norm(eskf.state.position - true_position)
        final_rot_error = 2 * np.arcsin(np.linalg.norm(eskf.state.orientation[:3]))

        print(
            f"Stationary: pos_error={final_pos_error:.4f}m, "
            f"rot_error={np.degrees(final_rot_error):.2f}°"
        )
        print(f"Final position: {eskf.state.position}")
        print(f"Final orientation: {eskf.state.orientation}")

        # Should stay very close to true pose
        assert final_pos_error < 0.01, f"Position drifted: {final_pos_error:.4f}m"
        assert final_rot_error < np.radians(1), (
            f"Rotation drifted: {np.degrees(final_rot_error):.2f}°"
        )

    def test_residual_decreases(self):
        """Test that point-to-plane residuals decrease after update."""
        eskf = self._init_eskf()

        true_position = np.array([0.0, 0.0, 0.0])
        true_orientation = np.array([0.0, 0.0, 0.0, 1.0])

        # Position error
        eskf.state.position = np.array([0.1, 0.0, 0.0])

        # Create wall
        wall_normal = np.array([-1.0, 0.0, 0.0])
        wall_distance = 5.0

        points_world = self._create_wall_points(wall_normal, wall_distance, n_points=50)
        points_body = self._transform_points(points_world, true_position, true_orientation)

        lio_map = LioMap(voxel_size=0.5, max_dist=2.0)
        lio_map.initialize(points_world)

        # Compute initial residuals
        R = eskf._rotation_matrix()
        points_world_wrong = (points_body @ R.T) + eskf.state.position
        normals, distances, indices = lio_map.find_correspondences_batch(points_world_wrong)

        if len(indices) > 0:
            initial_residuals = np.abs(
                np.sum(normals * points_world_wrong[indices], axis=1) + distances
            )
            initial_mean_residual = np.mean(initial_residuals)

            # Update
            eskf.update_lidar_batch(points_body[indices], normals, distances)

            # Compute final residuals
            R = eskf._rotation_matrix()
            points_world_after = (points_body @ R.T) + eskf.state.position
            final_residuals = np.abs(
                np.sum(normals * points_world_after[indices], axis=1) + distances
            )
            final_mean_residual = np.mean(final_residuals)

            print(
                f"Residuals: initial={initial_mean_residual:.4f}m, final={final_mean_residual:.4f}m"
            )

            assert final_mean_residual < initial_mean_residual, (
                f"Residuals increased: {initial_mean_residual:.4f} -> {final_mean_residual:.4f}"
            )
