"""Voxel-based mapping with occupancy, normals, and intensity.

Builds a rich 3D map from WorldPoints, tracking per-voxel:
- Centroid (running mean of point positions)
- Normal (from incremental covariance)
- Intensity (mean of point intensities)
- Occupancy (hit_count / (hit_count + pass_count))
"""

import math
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from numpy.typing import NDArray

from tinman import In, Out
from tinman.oblog import Codec

from .node import WorldPoints


@dataclass
class Voxel:
    """Per-voxel accumulated data."""

    # Running mean position
    centroid: NDArray[np.float32]  # [3]

    # For incremental covariance (to compute normal)
    sum_outer: NDArray[np.float64]  # [3, 3] sum of outer products
    sum_pos: NDArray[np.float64]  # [3] sum of positions

    # Running mean of view direction (from sensor to voxel)
    view_direction: NDArray[np.float32]  # [3] for orienting normal

    # Intensity
    intensity_sum: float
    intensity_count: int

    # Occupancy tracking
    hit_count: int  # Points landed in this voxel
    pass_count: int  # Rays passed through this voxel

    # Permanently free - robot passed through this voxel
    free: bool = False

    @property
    def intensity(self) -> float:
        """Mean intensity."""
        return self.intensity_sum / self.intensity_count if self.intensity_count > 0 else 0.0

    @property
    def opacity(self) -> float:
        """Occupancy probability based on hit/pass ratio."""
        if self.free:
            return 0.0
        total = self.hit_count + self.pass_count
        return self.hit_count / total if total > 0 else 0.5

    @property
    def normal(self) -> NDArray[np.float32] | None:
        """Compute normal from covariance via PCA, oriented toward sensor."""
        if self.hit_count < 3:
            return None

        # Covariance = E[xx^T] - E[x]E[x]^T
        mean = self.sum_pos / self.hit_count
        cov = self.sum_outer / self.hit_count - np.outer(mean, mean)

        # Eigendecomposition - smallest eigenvalue's eigenvector is normal
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            normal = eigenvectors[:, 0].astype(np.float32)  # Smallest eigenvalue

            # Orient normal toward sensor (opposite to view direction)
            # view_direction points from sensor to surface, normal should point back
            if np.dot(normal, self.view_direction) > 0:
                normal = -normal

            return normal
        except np.linalg.LinAlgError:
            return None


class VoxelMap:
    """Sparse voxel map with occupancy and surface properties."""

    def __init__(self, voxel_size: float = 0.1):
        self.voxel_size = voxel_size
        # Key is (x, y, z)
        self.voxels: dict[tuple[int, int, int], Voxel] = {}

    def _point_to_voxel_key(self, point: NDArray[np.float32]) -> tuple[int, int, int]:
        """Convert a 3D point to voxel grid coordinates."""
        inv_vs = 1.0 / self.voxel_size
        return (
            int(math.floor(point[0] * inv_vs)),
            int(math.floor(point[1] * inv_vs)),
            int(math.floor(point[2] * inv_vs)),
        )

    def _get_or_create_voxel(self, key: tuple[int, int, int]) -> Voxel:
        """Get existing voxel or create a new one."""
        if key not in self.voxels:
            self.voxels[key] = Voxel(
                centroid=np.zeros(3, dtype=np.float32),
                sum_outer=np.zeros((3, 3), dtype=np.float64),
                sum_pos=np.zeros(3, dtype=np.float64),
                view_direction=np.zeros(3, dtype=np.float32),
                intensity_sum=0.0,
                intensity_count=0,
                hit_count=0,
                pass_count=0,
            )
        return self.voxels[key]

    def add_points(
        self,
        points: NDArray[np.float32],
        origin: NDArray[np.float32],
        intensities: NDArray[np.uint8] | None = None,
    ) -> int:
        """Add points to the map with ray tracing for occupancy.

        Args:
            points: [N, 3] points in world frame
            origin: [3] sensor origin in world frame
            intensities: [N] optional intensity values

        Returns:
            Number of voxels updated
        """
        if len(points) == 0:
            return 0

        updated_voxels: set[tuple[int, int, int]] = set()

        # === PHASE 1: Vectorized hit voxel processing ===

        # Compute all view directions at once
        view_vecs = points - origin  # [N, 3]
        view_norms = np.linalg.norm(view_vecs, axis=1)  # [N]
        valid_mask = view_norms > 0.01

        if not np.any(valid_mask):
            return 0

        # Filter to valid points
        valid_points = points[valid_mask]
        valid_norms = view_norms[valid_mask]
        valid_view_dirs = view_vecs[valid_mask] / valid_norms[:, np.newaxis]
        valid_intensities = intensities[valid_mask] if intensities is not None else None

        # Compute voxel keys for all points (vectorized)
        inv_vs = 1.0 / self.voxel_size
        voxel_indices = np.floor(valid_points * inv_vs).astype(np.int32)  # [N, 3]

        # Group points by voxel key using unique
        unique_voxels, inverse_indices, counts = np.unique(
            voxel_indices, axis=0, return_inverse=True, return_counts=True
        )
        n_unique = len(unique_voxels)

        # Compute per-voxel sums using bincount (vectorized aggregation)
        # Sum of positions per voxel
        sum_x = np.bincount(inverse_indices, weights=valid_points[:, 0], minlength=n_unique)
        sum_y = np.bincount(inverse_indices, weights=valid_points[:, 1], minlength=n_unique)
        sum_z = np.bincount(inverse_indices, weights=valid_points[:, 2], minlength=n_unique)

        # Sum of view directions per voxel
        sum_vx = np.bincount(inverse_indices, weights=valid_view_dirs[:, 0], minlength=n_unique)
        sum_vy = np.bincount(inverse_indices, weights=valid_view_dirs[:, 1], minlength=n_unique)
        sum_vz = np.bincount(inverse_indices, weights=valid_view_dirs[:, 2], minlength=n_unique)

        # Sum of intensities per voxel (if provided)
        sum_intensities = None
        if valid_intensities is not None:
            sum_intensities = np.bincount(
                inverse_indices, weights=valid_intensities.astype(np.float64), minlength=n_unique
            )

        # Update hit voxels with aggregated data
        for idx in range(n_unique):
            vx, vy, vz = unique_voxels[idx]
            hit_key = (int(vx), int(vy), int(vz))
            voxel = self._get_or_create_voxel(hit_key)

            if voxel.free:
                continue

            count = counts[idx]
            old_n = voxel.hit_count
            new_n = old_n + count

            # Update centroid (weighted mean)
            new_sum = np.array([sum_x[idx], sum_y[idx], sum_z[idx]], dtype=np.float32)
            voxel.centroid = (voxel.centroid * old_n + new_sum) / new_n

            # Update covariance sums - need to compute outer products for points in this voxel
            # Get indices of points belonging to this voxel
            voxel.sum_pos += np.array([sum_x[idx], sum_y[idx], sum_z[idx]], dtype=np.float64)

            # For outer product, we need individual points - do this per-voxel
            voxel_point_mask = inverse_indices == idx
            voxel_points = valid_points[voxel_point_mask]
            for pt in voxel_points:
                voxel.sum_outer += np.outer(pt, pt)

            # Update view direction (weighted mean)
            new_view_sum = np.array([sum_vx[idx], sum_vy[idx], sum_vz[idx]], dtype=np.float32)
            voxel.view_direction = (voxel.view_direction * old_n + new_view_sum) / new_n

            # Update intensity
            if sum_intensities is not None:
                voxel.intensity_sum += sum_intensities[idx]
                voxel.intensity_count += count

            voxel.hit_count = new_n
            updated_voxels.add(hit_key)

        # === PHASE 2: Ray tracing for pass-through voxels ===
        # Only trace rays for points that are far enough (optimization)
        min_ray_dist = self.voxel_size * 2  # Skip very short rays
        ray_mask = valid_norms > min_ray_dist
        ray_points = valid_points[ray_mask]

        # Get hit keys for ray points to exclude from pass-through
        # Note: voxel_indices is already filtered to valid_points, so just apply ray_mask
        ray_voxel_indices = voxel_indices[ray_mask]

        for i, point in enumerate(ray_points):
            hit_key = (
                int(ray_voxel_indices[i, 0]),
                int(ray_voxel_indices[i, 1]),
                int(ray_voxel_indices[i, 2]),
            )
            pass_keys = self._trace_ray(origin, point)
            for pass_key in pass_keys:
                if pass_key != hit_key:
                    pass_voxel = self._get_or_create_voxel(pass_key)
                    pass_voxel.pass_count += 1
                    updated_voxels.add(pass_key)

        return len(updated_voxels)

    def _trace_ray(
        self,
        origin: NDArray[np.float32],
        endpoint: NDArray[np.float32],
    ) -> list[tuple[int, int, int]]:
        """Trace ray from origin to endpoint using 3D DDA algorithm.

        Returns list of voxel keys the ray passes through (excluding endpoint).
        Uses optimized stepping without per-iteration argmin.
        """
        direction = endpoint - origin
        length = float(np.linalg.norm(direction))
        if length < self.voxel_size:
            return []

        direction = direction / length  # Normalize

        # DDA setup - extract scalars for faster inner loop
        dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        ex, ey, ez = float(endpoint[0]), float(endpoint[1]), float(endpoint[2])
        vs = self.voxel_size
        inv_vs = 1.0 / vs

        # Starting and ending voxel (inline _point_to_voxel_key)
        vx = int(math.floor(ox * inv_vs))
        vy = int(math.floor(oy * inv_vs))
        vz = int(math.floor(oz * inv_vs))
        end_vx = int(math.floor(ex * inv_vs))
        end_vy = int(math.floor(ey * inv_vs))
        end_vz = int(math.floor(ez * inv_vs))

        if vx == end_vx and vy == end_vy and vz == end_vz:
            return []

        # Step direction for each axis
        step_x = 1 if dx >= 0 else -1
        step_y = 1 if dy >= 0 else -1
        step_z = 1 if dz >= 0 else -1

        # Distance to next voxel boundary for each axis
        voxel_min_x = vx * vs
        voxel_min_y = vy * vs
        voxel_min_z = vz * vs

        # t values for next boundary crossing
        if abs(dx) < 1e-10:
            t_max_x = float("inf")
            t_delta_x = float("inf")
        else:
            if dx > 0:
                t_max_x = (voxel_min_x + vs - ox) / dx
            else:
                t_max_x = (voxel_min_x - ox) / dx
            t_delta_x = vs / abs(dx)

        if abs(dy) < 1e-10:
            t_max_y = float("inf")
            t_delta_y = float("inf")
        else:
            if dy > 0:
                t_max_y = (voxel_min_y + vs - oy) / dy
            else:
                t_max_y = (voxel_min_y - oy) / dy
            t_delta_y = vs / abs(dy)

        if abs(dz) < 1e-10:
            t_max_z = float("inf")
            t_delta_z = float("inf")
        else:
            if dz > 0:
                t_max_z = (voxel_min_z + vs - oz) / dz
            else:
                t_max_z = (voxel_min_z - oz) / dz
            t_delta_z = vs / abs(dz)

        # Traverse voxels - unrolled comparisons (no argmin!)
        traversed: list[tuple[int, int, int]] = []
        max_steps = int(length / vs) + 10  # Safety limit

        for _ in range(max_steps):
            if vx == end_vx and vy == end_vy and vz == end_vz:
                break

            traversed.append((vx, vy, vz))

            # Find axis with smallest t_max using direct comparisons
            if t_max_x < t_max_y:
                if t_max_x < t_max_z:
                    vx += step_x
                    t_max_x += t_delta_x
                else:
                    vz += step_z
                    t_max_z += t_delta_z
            else:
                if t_max_y < t_max_z:
                    vy += step_y
                    t_max_y += t_delta_y
                else:
                    vz += step_z
                    t_max_z += t_delta_z

        return traversed

    def get_voxel(self, key: tuple[int, int, int]) -> Voxel | None:
        """Get voxel by key (x, y, z)."""
        return self.voxels.get(key)

    def get_voxel_at(self, point: NDArray[np.float32]) -> Voxel | None:
        """Get voxel containing a point."""
        key = self._point_to_voxel_key(point)
        return self.voxels.get(key)

    def get_occupied_voxels(self, min_hits: int = 1) -> list[tuple[int, int, int]]:
        """Get keys of voxels with at least min_hits."""
        return [k for k, v in self.voxels.items() if v.hit_count >= min_hits and not v.free]

    def get_centroids(self, min_hits: int = 1) -> NDArray[np.float32]:
        """Get centroids of occupied voxels as point cloud."""
        voxels = [v for v in self.voxels.values() if v.hit_count >= min_hits]
        if not voxels:
            return np.zeros((0, 3), dtype=np.float32)
        return np.array([v.centroid for v in voxels], dtype=np.float32)

    def get_map_data(
        self, min_hits: int = 3
    ) -> tuple[
        NDArray[np.float32],  # centroids [N, 3]
        NDArray[np.float32],  # normals [N, 3]
        NDArray[np.float32],  # intensities [N]
        NDArray[np.float32],  # opacities [N]
    ]:
        """Get all map data for voxels with sufficient hits.

        Returns centroids, normals, intensities, and opacities.
        Voxels without valid normals or marked as free are excluded.
        """
        centroids = []
        normals = []
        intensities = []
        opacities = []

        for voxel in self.voxels.values():
            if voxel.free or voxel.hit_count < min_hits:
                continue
            normal = voxel.normal
            if normal is None:
                continue

            centroids.append(voxel.centroid)
            normals.append(normal)
            intensities.append(voxel.intensity)
            opacities.append(voxel.opacity)

        if not centroids:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.float32),
            )

        return (
            np.array(centroids, dtype=np.float32),
            np.array(normals, dtype=np.float32),
            np.array(intensities, dtype=np.float32),
            np.array(opacities, dtype=np.float32),
        )

    def size(self) -> int:
        """Number of voxels in the map."""
        return len(self.voxels)

    def occupied_count(self, min_hits: int = 1) -> int:
        """Number of voxels with at least min_hits."""
        return sum(1 for v in self.voxels.values() if v.hit_count >= min_hits)

    def clear_along_trajectory(
        self,
        start: NDArray[np.float32],
        end: NDArray[np.float32],
    ) -> int:
        """Mark voxels along a trajectory as permanently free.

        Used to mark voxels that the robot has passed through,
        since they can't be occupied if the robot was there.
        Points landing in free voxels are ignored.

        Args:
            start: [3] start position of trajectory segment
            end: [3] end position of trajectory segment

        Returns:
            Number of voxels marked as free
        """
        traversed = self._trace_ray(start, end)
        # Also include the endpoint voxel
        end_key = self._point_to_voxel_key(end)
        if end_key not in traversed:
            traversed.append(end_key)

        marked = 0
        for key in traversed:
            voxel = self._get_or_create_voxel(key)
            if not voxel.free:
                voxel.free = True
                # Reset hit data since this voxel is now known to be free
                voxel.hit_count = 0
                voxel.intensity_sum = 0.0
                voxel.intensity_count = 0
                marked += 1

        return marked


@dataclass
class VoxelMapSnapshot:
    """Snapshot of voxel map for serialization/visualization."""

    timestamp_ns: int
    voxel_size: float
    centroids: NDArray[np.float32]  # [N, 3]
    normals: NDArray[np.float32]  # [N, 3]
    intensities: NDArray[np.float32]  # [N]
    opacities: NDArray[np.float32]  # [N]


class VoxelMapSnapshotCodec(Codec[VoxelMapSnapshot]):
    """Codec for VoxelMapSnapshot."""

    def encode(self, item: VoxelMapSnapshot) -> bytes:
        import struct

        n_voxels = len(item.centroids)
        header = struct.pack("<QfI", item.timestamp_ns, item.voxel_size, n_voxels)

        data = header
        data += item.centroids.astype(np.float32).tobytes()
        data += item.normals.astype(np.float32).tobytes()
        data += item.intensities.astype(np.float32).tobytes()
        data += item.opacities.astype(np.float32).tobytes()

        return data

    def decode(self, data: bytes) -> VoxelMapSnapshot:
        import struct

        data_bytes = bytes(data)
        timestamp_ns, voxel_size, n_voxels = struct.unpack("<QfI", data_bytes[:16])

        offset = 16
        centroids_size = n_voxels * 3 * 4
        centroids = np.frombuffer(
            data_bytes[offset : offset + centroids_size], dtype=np.float32
        ).reshape(-1, 3)
        offset += centroids_size

        normals = np.frombuffer(
            data_bytes[offset : offset + centroids_size], dtype=np.float32
        ).reshape(-1, 3)
        offset += centroids_size

        intensities = np.frombuffer(data_bytes[offset : offset + n_voxels * 4], dtype=np.float32)
        offset += n_voxels * 4

        opacities = np.frombuffer(data_bytes[offset : offset + n_voxels * 4], dtype=np.float32)

        return VoxelMapSnapshot(
            timestamp_ns=timestamp_ns,
            voxel_size=voxel_size,
            centroids=centroids,
            normals=normals,
            intensities=intensities,
            opacities=opacities,
        )


class VoxelMapper:
    """Mapping node that builds a voxel map from WorldPoints."""

    def __init__(self, voxel_size: float = 0.2, snapshot_interval: int = 100):
        """Initialize voxel mapper.

        Args:
            voxel_size: Size of each voxel in meters
            snapshot_interval: Emit snapshot every N updates
        """
        self.voxel_map = VoxelMap(voxel_size=voxel_size)
        self.snapshot_interval = snapshot_interval
        self.update_count = 0
        self.last_timestamp_ns = 0
        self.last_origin: NDArray[np.float32] | None = None

    def process(self, world_points: WorldPoints) -> VoxelMapSnapshot | None:
        """Process incoming WorldPoints and update the map.

        Args:
            world_points: Points with origin for ray tracing

        Returns:
            VoxelMapSnapshot if snapshot_interval reached, else None
        """
        origin = world_points.origin

        # Clear voxels along the trajectory (robot can't pass through occupied space)
        if self.last_origin is not None:
            self.voxel_map.clear_along_trajectory(self.last_origin, origin)

        self.last_origin = origin.copy()

        self.voxel_map.add_points(
            points=world_points.points,
            origin=origin,
            intensities=world_points.intensities,
        )

        self.update_count += 1
        self.last_timestamp_ns = world_points.timestamp_ns

        # Emit snapshot periodically
        if self.update_count % self.snapshot_interval == 0:
            return self._create_snapshot()

        return None

    def _create_snapshot(self) -> VoxelMapSnapshot:
        """Create a snapshot of the current map state."""
        centroids, normals, intensities, opacities = self.voxel_map.get_map_data(min_hits=3)

        return VoxelMapSnapshot(
            timestamp_ns=self.last_timestamp_ns,
            voxel_size=self.voxel_map.voxel_size,
            centroids=centroids,
            normals=normals,
            intensities=intensities,
            opacities=opacities,
        )

    def get_snapshot(self) -> VoxelMapSnapshot:
        """Get current map snapshot on demand."""
        return self._create_snapshot()

    def get_stats(self) -> dict:
        """Get mapping statistics."""
        return {
            "total_voxels": self.voxel_map.size(),
            "occupied_voxels": self.voxel_map.occupied_count(min_hits=1),
            "surface_voxels": self.voxel_map.occupied_count(min_hits=3),
            "update_count": self.update_count,
        }


# Global instance for the node function
_mapper: VoxelMapper | None = None


async def voxel_mapper_node(
    world_points_input: Annotated[In[WorldPoints], "world_points"],
    map_snapshot_output: Annotated[Out[VoxelMapSnapshot], "voxel_map", VoxelMapSnapshotCodec()],
):
    """Node that builds a voxel map from WorldPoints.

    Subscribes to world_points and builds an occupancy map with:
    - Voxel centroids
    - Surface normals
    - Average intensity
    - Opacity (hit/pass ratio from ray tracing)

    Emits map snapshots periodically.
    """
    global _mapper

    voxel_size = 0.2  # meters
    snapshot_interval = 25  # updates

    if _mapper is None:
        _mapper = VoxelMapper(voxel_size=voxel_size, snapshot_interval=snapshot_interval)

    async for world_points in world_points_input:
        snapshot = _mapper.process(world_points)
        if snapshot is not None:
            await map_snapshot_output.publish(snapshot)
