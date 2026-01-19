"""Voxel-based mapping with occupancy, normals, and intensity.

Builds a rich 3D map from WorldPoints, tracking per-voxel:
- Centroid (running mean of point positions)
- Normal (from incremental covariance)
- Intensity (mean of point intensities)
- Occupancy (hit_count / (hit_count + pass_count))
"""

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
        idx = np.floor(point / self.voxel_size).astype(np.int32)
        return (int(idx[0]), int(idx[1]), int(idx[2]))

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

        updated_voxels = set()

        for i, point in enumerate(points):
            # Compute view direction
            view_dir = point - origin
            view_norm = np.linalg.norm(view_dir)
            if view_norm < 0.01:
                continue
            view_dir = view_dir / view_norm

            # Get voxel key
            hit_key = self._point_to_voxel_key(point)
            voxel = self._get_or_create_voxel(hit_key)

            # Skip permanently free voxels (robot passed through)
            if voxel.free:
                continue

            # Update centroid (running mean)
            n = voxel.hit_count
            voxel.hit_count += 1
            voxel.centroid = (voxel.centroid * n + point) / voxel.hit_count

            # Update covariance sums
            voxel.sum_pos += point.astype(np.float64)
            voxel.sum_outer += np.outer(point, point)

            # Update view direction (running mean)
            voxel.view_direction = (voxel.view_direction * n + view_dir) / voxel.hit_count

            # Update intensity
            if intensities is not None:
                voxel.intensity_sum += float(intensities[i])
                voxel.intensity_count += 1

            updated_voxels.add(hit_key)

            # Ray trace from origin to point, increment pass_count for traversed voxels
            pass_keys = self._trace_ray(origin, point)
            for pass_key in pass_keys:
                if pass_key != hit_key:  # Don't count hit voxel as pass-through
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
        """
        direction = endpoint - origin
        length = np.linalg.norm(direction)
        if length < self.voxel_size:
            return []

        direction = direction / length  # Normalize

        # Starting voxel
        current = origin.copy()
        current_key = self._point_to_voxel_key(current)
        end_key = self._point_to_voxel_key(endpoint)

        # DDA setup
        # Step direction for each axis
        step = np.sign(direction).astype(np.int32)
        step[step == 0] = 1  # Avoid zero step

        # Distance to next voxel boundary for each axis
        voxel_min = np.array(current_key, dtype=np.float32) * self.voxel_size
        voxel_max = voxel_min + self.voxel_size

        # t values for next boundary crossing
        t_max = np.zeros(3, dtype=np.float32)
        t_delta = np.zeros(3, dtype=np.float32)

        for axis in range(3):
            if abs(direction[axis]) < 1e-10:
                t_max[axis] = np.inf
                t_delta[axis] = np.inf
            else:
                if direction[axis] > 0:
                    t_max[axis] = (voxel_max[axis] - origin[axis]) / direction[axis]
                else:
                    t_max[axis] = (voxel_min[axis] - origin[axis]) / direction[axis]
                t_delta[axis] = self.voxel_size / abs(direction[axis])

        # Traverse voxels
        traversed = []
        max_steps = int(length / self.voxel_size) + 10  # Safety limit

        for _ in range(max_steps):
            if current_key == end_key:
                break

            traversed.append(current_key)

            # Find axis with smallest t_max (next boundary crossing)
            axis = int(np.argmin(t_max))

            # Move to next voxel
            current_key = (
                current_key[0] + (step[0] if axis == 0 else 0),
                current_key[1] + (step[1] if axis == 1 else 0),
                current_key[2] + (step[2] if axis == 2 else 0),
            )
            t_max[axis] += t_delta[axis]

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

    def __init__(self, voxel_size: float = 0.1, snapshot_interval: int = 100):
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

    voxel_size = 0.15  # meters
    snapshot_interval = 50  # updates

    if _mapper is None:
        _mapper = VoxelMapper(voxel_size=voxel_size, snapshot_interval=snapshot_interval)

    async for world_points in world_points_input:
        snapshot = _mapper.process(world_points)
        if snapshot is not None:
            await map_snapshot_output.publish(snapshot)
