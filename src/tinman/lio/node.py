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

from tinman import In, Out
from tinman.oblog import Codec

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


class PoseCodec(Codec[Pose]):
    """Codec for Pose dataclass."""

    def encode(self, item: Pose) -> bytes:
        import struct

        # Pack: timestamp(Q) + position(3d) + orientation(4d) + velocity(3d) + quality(5d)
        q = item.quality
        if q is not None:
            quality_data = (
                q.correspondence_ratio,
                q.mean_residual,
                float(q.num_correspondences),
                q.position_std,
                q.orientation_std,
            )
        else:
            quality_data = (0.0, 0.0, 0.0, 0.0, 0.0)

        return struct.pack(
            "<Q3d4d3d5d",
            item.timestamp_ns,
            *item.position,
            *item.orientation,
            *item.velocity,
            *quality_data,
        )

    def decode(self, data: bytes) -> Pose:
        import struct

        values = struct.unpack("<Q3d4d3d5d", bytes(data))
        quality = PoseQuality(
            correspondence_ratio=values[11],
            mean_residual=values[12],
            num_correspondences=int(values[13]),
            position_std=values[14],
            orientation_std=values[15],
        )
        return Pose(
            timestamp_ns=values[0],
            position=np.array(values[1:4]),
            orientation=np.array(values[4:8]),
            velocity=np.array(values[8:11]),
            quality=quality,
        )


class WorldPointsCodec(Codec[WorldPoints]):
    """Codec for WorldPoints dataclass.

    Format:
        - timestamp_ns: uint64
        - n_points: uint32
        - has_intensities: uint8 (0 or 1)
        - has_residuals: uint8 (0 or 1)
        - origin: 3 x float32
        - points: N x 3 x float32
        - intensities (if has_intensities): N x uint8
        - residuals (if has_residuals): N x float32
    """

    def encode(self, item: WorldPoints) -> bytes:
        import struct

        has_intensities = item.intensities is not None
        has_residuals = item.residuals is not None

        header = struct.pack(
            "<QIBB",
            item.timestamp_ns,
            len(item.points),
            int(has_intensities),
            int(has_residuals),
        )

        # Origin (3 floats) + points
        data = header + item.origin.astype(np.float32).tobytes()
        data += item.points.astype(np.float32).tobytes()

        if has_intensities and item.intensities is not None:
            data += item.intensities.astype(np.uint8).tobytes()
        if has_residuals and item.residuals is not None:
            data += item.residuals.astype(np.float32).tobytes()

        return data

    def decode(self, data: bytes) -> WorldPoints:
        import struct

        data_bytes = bytes(data)
        timestamp_ns, n_points, has_intensities, has_residuals = struct.unpack(
            "<QIBB", data_bytes[:14]
        )

        offset = 14

        # Read origin (3 floats)
        origin = np.frombuffer(data_bytes[offset : offset + 12], dtype=np.float32).copy()
        offset += 12

        # Read points
        points_size = n_points * 3 * 4  # 3 floats per point
        points = np.frombuffer(data_bytes[offset : offset + points_size], dtype=np.float32).reshape(
            -1, 3
        )
        offset += points_size

        intensities = None
        if has_intensities:
            intensities = np.frombuffer(data_bytes[offset : offset + n_points], dtype=np.uint8)
            offset += n_points

        residuals = None
        if has_residuals:
            residuals = np.frombuffer(data_bytes[offset : offset + n_points * 4], dtype=np.float32)

        return WorldPoints(
            timestamp_ns=timestamp_ns,
            points=points,
            origin=origin,
            intensities=intensities,
            residuals=residuals,
        )


class MapPointsCodec(Codec[MapPoints]):
    """Codec for MapPoints dataclass."""

    def encode(self, item: MapPoints) -> bytes:
        import struct

        header = struct.pack("<QI", item.timestamp_ns, len(item.points))
        return header + item.points.astype(np.float32).tobytes()

    def decode(self, data: bytes) -> MapPoints:
        import struct

        data_bytes = bytes(data)
        timestamp_ns, n_points = struct.unpack("<QI", data_bytes[:12])
        points = np.frombuffer(data_bytes[12:], dtype=np.float32).reshape(-1, 3)
        return MapPoints(timestamp_ns=timestamp_ns, points=points)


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

        Faster than GPU for small batches due to no transfer overhead.
        """
        q = self.eskf.state.orientation
        t = self.eskf.state.position

        # Quaternion to rotation matrix (inline for speed)
        x, y, z, w = q
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        R = np.array(
            [
                [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
                [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
                [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
            ],
            dtype=np.float32,
        )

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
    last_map_publish = 0.0
    map_publish_interval = 0.1  # 10 Hz

    async def process_imu():
        async for imu in imu_input:
            processor.process_imu(imu)

    async def process_pointclouds():
        nonlocal last_map_publish
        async for cloud in pointcloud_input:
            pose, world_points = processor.process_pointcloud(cloud)

            if pose is not None:
                await pose_output.publish(pose)

            if world_points is not None:
                await world_points_output.publish(world_points)

            # Publish map at lower rate
            now = time.time()
            if now - last_map_publish >= map_publish_interval:
                map_points = processor.map.get_all_points()
                if map_points is not None:
                    await map_output.publish(
                        MapPoints(timestamp_ns=cloud.timestamp_ns, points=map_points)
                    )
                    last_map_publish = now

    # Run both processors concurrently
    async with asyncio.TaskGroup() as tg:
        tg.create_task(process_imu())
        tg.create_task(process_pointclouds())


async def lio_debug_node(
    imu_input: Annotated[In[ImuData], "imu"],
    pointcloud_input: Annotated[In[PointCloud], "pointclouds"],
) -> None:
    """Debug node that prints LIO state without publishing."""
    processor = LioProcessor(publish_every_n=50)  # Print every 50 scans
    start_time = time.time()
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
