"""Tinman async node for Point-LIO.

Provides the main LIO processing pipeline that can be used with
tinman playback or live sensor data.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray

from tinman import In, Out, timer
from tinman.codecs import (
    DataclassCodec,
    FloatCodec,
    IntCodec,
    NumpyArrayCodec,
    OptionalCodec,
)

from .eskf import ESKF
from .map import LioMap


@dataclass
class PoseQuality:
    """Quality metrics for pose estimate."""

    correspondence_ratio: float  # 0-1, fraction of points with valid plane matches
    mean_residual: float  # meters, average point-to-plane error
    num_correspondences: int  # absolute count of matched points
    position_std: float  # meters, sqrt of position covariance trace
    orientation_std: float  # radians, sqrt of orientation covariance trace


@dataclass
class Pose:
    """6-DOF pose output from LIO."""

    timestamp_ns: int
    position: NDArray[np.float64]  # [x, y, z] meters
    orientation: NDArray[np.float64]  # [x, y, z, w] quaternion
    velocity: NDArray[np.float64]  # [vx, vy, vz] m/s
    quality: PoseQuality | None = None  # Optional quality metrics


@dataclass
class WorldPoints:
    """Transformed points in world frame with sensor origin for ray tracing."""

    timestamp_ns: int
    points: NDArray[np.float32]  # [N, 3] in world frame
    origin: NDArray[np.float32]  # [3] sensor origin in world frame
    intensities: NDArray[np.uint8] | None = None  # [N] intensity values (0-255)
    residuals: NDArray[np.float32] | None = None  # [N] point-to-plane residuals


@dataclass
class MapPoints:
    """All points in the map for visualization."""

    timestamp_ns: int
    points: NDArray[np.float32]  # [N, 3] in world frame


_quality_schema = {
    "correspondence_ratio": FloatCodec(),
    "mean_residual": FloatCodec(),
    "num_correspondences": IntCodec(),
    "position_std": FloatCodec(),
    "orientation_std": FloatCodec(),
}


def PoseCodec():
    """Codec for Pose dataclass."""
    return DataclassCodec(
        Pose,
        {
            "timestamp_ns": IntCodec(),
            "position": NumpyArrayCodec(),
            "orientation": NumpyArrayCodec(),
            "velocity": NumpyArrayCodec(),
            "quality": OptionalCodec(DataclassCodec(PoseQuality, _quality_schema)),
        },
        allow_missing=True,
    )


def WorldPointsCodec():
    """Codec for WorldPoints dataclass."""
    return DataclassCodec(
        WorldPoints,
        {
            "timestamp_ns": IntCodec(),
            "points": NumpyArrayCodec(),
            "origin": NumpyArrayCodec(),
            "intensities": OptionalCodec(NumpyArrayCodec()),
            "residuals": OptionalCodec(NumpyArrayCodec()),
        },
        allow_missing=True,
    )


def MapPointsCodec():
    """Codec for MapPoints dataclass."""
    return DataclassCodec(
        MapPoints,
        {
            "timestamp_ns": IntCodec(),
            "points": NumpyArrayCodec(),
        },
    )


@dataclass
class ImuData:
    """IMU data from sensor."""

    timestamp_ns: int
    quaternion: NDArray[np.float64]  # [x, y, z, w]
    angular_velocity: NDArray[np.float64]  # rad/s
    linear_acceleration: NDArray[np.float64]  # m/s²


@dataclass
class PointCloud:
    """Point cloud from sensor."""

    timestamp_ns: int
    points: NDArray[np.float32]  # [N, 3] in body frame
    intensities: NDArray[np.uint8] | None = None  # [N] intensity values (0-255)


class LioProcessor:
    """Main LIO processing class.

    Handles IMU and point cloud processing with proper synchronization.
    Designed for high-rate (200+ Hz) LiDAR data.
    """

    def __init__(
        self,
        voxel_size: float = 0.5,
        use_imu: bool = True,
        publish_every_n: int = 1,
        warmup_scans: int = 100,  # ~0.5s at 215Hz = one full rotation
        batch_size: int = 0,  # Points per mini-batch (0 = all at once)
    ):
        """Initialize LIO processor.

        Args:
            voxel_size: Voxel size for map downsampling (meters)
            use_imu: Whether to use IMU for state propagation
            publish_every_n: Publish pose every N scans (for rate limiting)
            warmup_scans: Build map for this many scans before doing EKF updates
            batch_size: Number of points per mini-batch. Smaller = more pose updates
                        within each sweep (better motion compensation, slower).
                        0 = process all points at once.
        """
        self.eskf = ESKF()
        self.map = LioMap(voxel_size=voxel_size)
        self.batch_size = batch_size
        self.use_imu = use_imu
        self.publish_every_n = publish_every_n
        self.warmup_scans = warmup_scans

        self.last_imu_time: int | None = None
        self.last_cloud_time: int | None = None
        self.scan_count = 0

        # Performance tracking
        self.total_process_time = 0.0
        self.total_scans = 0

        # Correspondence tracking (for debugging)
        self.last_corr_valid = 0
        self.last_corr_total = 0
        self.last_mean_residual = 0.0
        self.last_residual_std = 0.0

        # Tracking health monitoring
        self._prev_position: NDArray[np.float64] | None = None
        self._prev_orientation: NDArray[np.float64] | None = None
        self._low_corr_streak = 0  # Consecutive scans with low correspondences
        self._high_residual_streak = 0  # Consecutive scans with high residuals
        self._tracking_lost = False

    def process_imu(self, imu: ImuData) -> None:
        """Process IMU measurement.

        Args:
            imu: IMU data
        """
        if not self.use_imu:
            return

        # Don't propagate during warmup - just let ESKF initialize and collect IMU
        # This prevents drift that would corrupt the map
        if self.scan_count < self.warmup_scans:
            if not self.eskf.initialized:
                # Still do IMU init
                self.eskf.update_imu(imu.angular_velocity, imu.linear_acceleration)
            self.last_imu_time = imu.timestamp_ns
            return

        # Propagate state
        if self.last_imu_time is not None:
            dt = (imu.timestamp_ns - self.last_imu_time) / 1e9
            if dt > 0:
                self.eskf.predict(dt, propagate_cov=True)

        # IMU measurement update
        self.eskf.update_imu(imu.angular_velocity, imu.linear_acceleration)

        self.last_imu_time = imu.timestamp_ns

    def process_pointcloud(self, cloud: PointCloud) -> tuple[Pose | None, WorldPoints | None]:
        """Process point cloud.

        Args:
            cloud: Point cloud data

        Returns:
            Tuple of (pose, world_points) if ready to publish, else (None, None)
        """
        start_time = time.perf_counter()

        # Propagate state if no IMU
        if not self.use_imu and self.last_cloud_time is not None:
            dt = (cloud.timestamp_ns - self.last_cloud_time) / 1e9
            if dt > 0:
                self.eskf.predict(dt, propagate_cov=True)

        self.last_cloud_time = cloud.timestamp_ns

        # Skip if not initialized
        if not self.eskf.initialized:
            return None, None

        points_body = cloud.points.astype(np.float32)

        # Initialize map or process
        if not self.map.initialized:
            points_world = self._transform_to_world_cpu(points_body)
            position = self.eskf.state.position.astype(np.float32)
            n_added = self.map.initialize(points_world, origin=position)
            self.scan_count += 1
            print(f"Map initialized with {n_added} points")
            return self._make_outputs(cloud.timestamp_ns, points_world, cloud.intensities)

        # During warmup: just add points to map, don't do EKF updates
        if self.scan_count < self.warmup_scans:
            points_world = self._transform_to_world_cpu(points_body)
            position = self.eskf.state.position.astype(np.float32)
            self.map.add_points(points_world, origin=position)
            self.scan_count += 1
            self.total_scans += 1
            if self.scan_count == self.warmup_scans:
                print(
                    f"Warmup complete: {self.warmup_scans} scans, map has {self.map.size()} points"
                )
            return None, None

        # Find correspondences and update EKF in mini-batches
        # This provides some motion compensation within each sweep
        points_body_all = points_body
        n_points = len(points_body_all)

        # Determine batch size (0 means all at once)
        bs = self.batch_size if self.batch_size > 0 else n_points

        total_valid = 0
        total_residual = 0.0
        total_residual_sq = 0.0

        # Track per-point residuals (NaN for points without correspondence)
        point_residuals = np.full(n_points, np.nan, dtype=np.float32)

        for batch_start in range(0, n_points, bs):
            batch_end = min(batch_start + bs, n_points)
            points_body_batch = points_body_all[batch_start:batch_end]

            # Transform this batch with current pose (CPU - avoids GPU transfer overhead)
            points_world_batch = self._transform_to_world_cpu(points_body_batch)
            position = self.eskf.state.position.astype(np.float32)

            # Find correspondences for this batch
            normals, distances, valid_indices = self.map.find_correspondences_batch(
                points_world_batch, origin=position
            )

            if len(valid_indices) > 0:
                # Get corresponding body and world points
                points_body_valid = points_body_batch[valid_indices]
                points_world_valid = points_world_batch[valid_indices]

                # Track residuals for debugging
                residuals = np.abs(np.sum(normals * points_world_valid, axis=1) + distances)
                total_valid += len(valid_indices)
                total_residual += np.sum(residuals)
                total_residual_sq += np.sum(residuals**2)

                # Store per-point residuals (global indices)
                global_indices = batch_start + valid_indices
                point_residuals[global_indices] = residuals.astype(np.float32)

                # EKF update with this mini-batch
                self.eskf.update_lidar_batch(points_body_valid, normals, distances)

        # Track correspondence stats
        self.last_corr_total = n_points
        self.last_corr_valid = total_valid
        if total_valid > 0:
            self.last_mean_residual = float(total_residual / total_valid)
            variance = (total_residual_sq / total_valid) - self.last_mean_residual**2
            self.last_residual_std = float(np.sqrt(max(0, variance)))
        else:
            self.last_mean_residual = 0.0
            self.last_residual_std = 0.0

        # Store per-point residuals for output
        self._last_point_residuals = point_residuals

        # Re-transform all points with final pose for map update
        points_world = self._transform_to_world_cpu(points_body)
        position = self.eskf.state.position.astype(np.float32)

        # Always add points to map to keep it fresh
        # The map's voxel check prevents duplicates
        self.map.add_points(points_world, origin=position)

        self.scan_count += 1
        self.total_scans += 1
        self.total_process_time += time.perf_counter() - start_time

        # Rate limit output
        if self.scan_count % self.publish_every_n == 0:
            return self._make_outputs(cloud.timestamp_ns, points_world, cloud.intensities)

        return None, None

    def _transform_to_world_cpu(self, points_body: NDArray[np.float32]) -> NDArray[np.float32]:
        """Transform points from body to world frame using CPU (NumPy).

        Uses the ESKF's cached rotation matrix to avoid recomputation.
        """
        R = self.eskf.rotation_matrix.astype(np.float32)
        t = self.eskf.state.position
        return (points_body @ R.T + t).astype(np.float32)

    def _make_outputs(
        self,
        timestamp_ns: int,
        points_world: NDArray[np.float32],
        intensities: NDArray[np.uint8] | None = None,
    ) -> tuple[Pose, WorldPoints]:
        """Create output Pose and WorldPoints."""
        position, orientation, velocity = self.eskf.get_pose()
        pos_std, ori_std = self.eskf.get_uncertainty()

        # Build quality metrics
        corr_ratio = (
            self.last_corr_valid / self.last_corr_total if self.last_corr_total > 0 else 0.0
        )
        quality = PoseQuality(
            correspondence_ratio=corr_ratio,
            mean_residual=self.last_mean_residual,
            num_correspondences=self.last_corr_valid,
            position_std=pos_std,
            orientation_std=ori_std,
        )

        pose = Pose(
            timestamp_ns=timestamp_ns,
            position=position,
            orientation=orientation,
            velocity=velocity,
            quality=quality,
        )

        # Get per-point residuals (may be None during warmup/init)
        residuals = getattr(self, "_last_point_residuals", None)

        world_points = WorldPoints(
            timestamp_ns=timestamp_ns,
            points=points_world,
            origin=position.astype(np.float32),  # Sensor origin is current position
            intensities=intensities,
            residuals=residuals,
        )

        return pose, world_points

    def get_stats(self) -> dict:
        """Get processing statistics."""
        avg_time = self.total_process_time / self.total_scans if self.total_scans > 0 else 0
        return {
            "total_scans": self.total_scans,
            "avg_process_time_ms": avg_time * 1000,
            "map_size": self.map.size(),
            "initialized": self.eskf.initialized,
        }

    def get_correspondence_stats(self) -> dict:
        """Get correspondence statistics from last scan."""
        return {
            "valid": self.last_corr_valid,
            "total": self.last_corr_total,
            "mean_residual": self.last_mean_residual,
            "residual_std": self.last_residual_std,
        }


# Tinman node functions


async def lio_node(
    imu_input: Annotated[In[ImuData], "imu"],
    pointcloud_input: Annotated[In[PointCloud], "pointclouds"],
    pose_output: Annotated[Out[Pose], "pose", PoseCodec()],
    world_points_output: Annotated[Out[WorldPoints], "world_points", WorldPointsCodec()],
    map_output: Annotated[Out[MapPoints], "map", MapPointsCodec()],
) -> None:
    """Point-LIO odometry node.

    Processes IMU and point cloud data for real-time pose estimation.
    """
    processor = LioProcessor()

    async def process_imu():
        async for imu in imu_input:
            processor.process_imu(imu)

    async def process_pointclouds():
        async for cloud in pointcloud_input:
            pose, world_points = processor.process_pointcloud(cloud)

            if pose is not None:
                await pose_output.publish(pose)

            if world_points is not None:
                await world_points_output.publish(world_points)

    async def publish_map():
        async for tick in timer.periodic(0.1):  # 10 Hz
            map_points = processor.map.get_all_points()
            if map_points is not None:
                await map_output.publish(MapPoints(timestamp_ns=tick, points=map_points))

    # Run all processors concurrently.
    # When the data tasks finish (channels close), cancel the free-running map publisher.
    async with asyncio.TaskGroup() as tg:
        map_task = tg.create_task(publish_map())

        async def run_data():
            async with asyncio.TaskGroup() as data_tg:
                data_tg.create_task(process_imu())
                data_tg.create_task(process_pointclouds())
            map_task.cancel()

        tg.create_task(run_data())


async def lio_debug_node(
    imu_input: Annotated[In[ImuData], "imu"],
    pointcloud_input: Annotated[In[PointCloud], "pointclouds"],
) -> None:
    """Debug node that prints LIO state without publishing."""
    processor = LioProcessor(publish_every_n=50)  # Print every 50 scans
    start_time = timer.time_ns() / 1e9
    pose_count = 0
    last_pos = np.zeros(3)
    last_time = start_time

    async def process_imu():
        async for imu in imu_input:
            processor.process_imu(imu)

    async def process_pointclouds():
        nonlocal pose_count, last_pos, last_time
        async for cloud in pointcloud_input:
            pose, _ = processor.process_pointcloud(cloud)

            if pose is not None:
                pose_count += 1
                now = time.time()
                elapsed = now - start_time
                dt = now - last_time
                stats = processor.get_stats()
                p = pose.position
                q = pose.orientation  # [x, y, z, w]

                # Calculate velocity from position change
                dp = p - last_pos
                vel = np.linalg.norm(dp) / dt if dt > 0 else 0

                # Convert quaternion to Euler for readability (roll, pitch, yaw)
                # Simplified: just show quaternion xyz (rotation axis scaled by sin(angle/2))
                qxyz = q[:3]  # Rotation axis * sin(angle/2)

                # Get correspondence stats
                corr_stats = processor.get_correspondence_stats()

                print(
                    f"[{elapsed:.1f}s] "
                    f"pos=[{p[0]:6.2f}, {p[1]:6.2f}, {p[2]:6.2f}] "
                    f"rot=[{qxyz[0]:5.2f}, {qxyz[1]:5.2f}, {qxyz[2]:5.2f}] "
                    f"vel={vel:.2f} "
                    f"res={corr_stats['mean_residual']:.3f} "
                    f"corr={corr_stats['valid']}/{corr_stats['total']} "
                    f"map={stats['map_size']}"
                )

                last_pos = p.copy()
                last_time = now

    async with asyncio.TaskGroup() as tg:
        tg.create_task(process_imu())
        tg.create_task(process_pointclouds())
