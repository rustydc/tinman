"""LIO map management using LiKD-tree.

Provides incremental map building with voxel downsampling and
vectorized batch plane estimation.
"""

from __future__ import annotations

from threading import Lock

import likd_tree  # noqa: F401 (used in __init__)
import numpy as np
from numpy.typing import NDArray


def _batch_inv_3x3_np(A: NDArray) -> NDArray:
    """Compute batched inverse of 3x3 matrices using explicit formula.

    Faster than np.linalg.solve for small batches of tiny matrices.

    Args:
        A: [M, 3, 3] batch of matrices

    Returns:
        [M, 3, 3] batch of inverse matrices
    """
    # Extract elements
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]

    # Determinant
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

    # Cofactors (transposed for adjugate)
    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    c10 = -(b * i - c * h)
    c11 = a * i - c * g
    c12 = -(a * h - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d

    inv_det = 1.0 / (det + 1e-10)

    result = np.empty_like(A)
    result[:, 0, 0] = c00 * inv_det
    result[:, 0, 1] = c10 * inv_det
    result[:, 0, 2] = c20 * inv_det
    result[:, 1, 0] = c01 * inv_det
    result[:, 1, 1] = c11 * inv_det
    result[:, 1, 2] = c21 * inv_det
    result[:, 2, 0] = c02 * inv_det
    result[:, 2, 1] = c12 * inv_det
    result[:, 2, 2] = c22 * inv_det

    return result


class LioMap:
    """Incremental map using LiKD-tree with vectorized plane estimation.

    Features:
    - Voxel grid downsampling to control map density
    - Thread-safe map updates
    - Batch k-NN queries (C++ accelerated)
    - Vectorized plane estimation (NumPy batched ops)
    - Pre-allocated point storage to avoid np.vstack overhead
    """

    def __init__(
        self,
        voxel_size: float = 0.5,
        k_neighbors: int = 5,
        plane_threshold: float = 0.1,
        max_dist: float = 2.2,  # Point-LIO uses sqrt(5) ≈ 2.24m
        points_capacity: int = 500_000,  # Pre-allocate for this many points
    ):
        """Initialize LIO map.

        Args:
            voxel_size: Voxel grid size for downsampling (meters)
            k_neighbors: Number of neighbors for plane estimation (Point-LIO uses 5)
            plane_threshold: Max point-to-plane residual in meters (Point-LIO uses 0.1)
            max_dist: Maximum furthest neighbor distance (Point-LIO uses sqrt(5)≈2.236)
            points_capacity: Initial capacity for point storage (will grow if needed)
        """
        self.tree = likd_tree.KDTree()
        self.voxel_size = voxel_size
        self.k_neighbors = k_neighbors
        self.plane_threshold = plane_threshold
        self.max_dist = max_dist

        # Pre-allocated point storage (avoids np.vstack overhead)
        self._points_capacity = points_capacity
        self._points: NDArray[np.float32] = np.empty((points_capacity, 3), dtype=np.float32)
        self._view_dirs: NDArray[np.float32] = np.empty((points_capacity, 3), dtype=np.float32)
        self._num_points = 0
        self._has_view_dirs = False

        self._lock = Lock()
        self._initialized = False

    def initialize(
        self,
        points_world: NDArray[np.float32],
        origin: NDArray[np.float32] | None = None,
    ) -> int:
        """Initialize map with first point cloud.

        Args:
            points_world: Points in world frame [N, 3]
            origin: Sensor origin for view direction computation [3]

        Returns:
            Number of points added to map
        """
        downsampled, view_dirs = self._voxel_downsample(points_world, origin)
        n = len(downsampled)

        with self._lock:
            self.tree.build(downsampled)

            # Ensure capacity
            if n > self._points_capacity:
                self._grow_capacity(n * 2)

            self._points[:n] = downsampled
            self._num_points = n

            if view_dirs is not None:
                self._view_dirs[:n] = view_dirs
                self._has_view_dirs = True

            self._initialized = True

        return n

    def _grow_capacity(self, new_capacity: int) -> None:
        """Grow pre-allocated arrays to new capacity. Must hold lock."""
        new_points = np.empty((new_capacity, 3), dtype=np.float32)
        new_points[: self._num_points] = self._points[: self._num_points]
        self._points = new_points

        new_view_dirs = np.empty((new_capacity, 3), dtype=np.float32)
        if self._has_view_dirs:
            new_view_dirs[: self._num_points] = self._view_dirs[: self._num_points]
        self._view_dirs = new_view_dirs

        self._points_capacity = new_capacity

    @property
    def initialized(self) -> bool:
        """Check if map is initialized."""
        return self._initialized

    def size(self) -> int:
        """Return number of points in map."""
        return self._num_points

    def get_all_points(self) -> NDArray[np.float32] | None:
        """Get all points in map.

        Returns:
            [N, 3] array of all map points, or None if not initialized
        """
        with self._lock:
            if not self._initialized:
                return None
            return self._points[: self._num_points].copy()

    def find_correspondences_batch(
        self,
        points_world: NDArray[np.float32],
        origin: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int32]]:
        """Find plane correspondences for multiple points (vectorized).

        This is the main entry point for LiDAR updates. Uses batch k-NN
        query followed by vectorized plane estimation - no Python loops.

        Args:
            points_world: Query points in world frame [N, 3]
            origin: Sensor origin for view direction filtering [3]

        Returns:
            Tuple of:
            - normals: Plane normals [M, 3] for valid correspondences
            - distances: Plane distances [M] (n·p + d = 0)
            - indices: Original point indices [M] that have valid planes
        """
        empty_result = (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int32),
        )

        if not self._initialized or self._num_points < self.k_neighbors:
            return empty_result

        n_points = len(points_world)
        if n_points == 0:
            return empty_result

        # Compute query view directions if origin provided
        query_view_dirs: NDArray[np.float32] | None = None
        if origin is not None:
            view_vecs = points_world - origin
            view_norms = np.linalg.norm(view_vecs, axis=1, keepdims=True)
            view_norms = np.maximum(view_norms, 1e-6)
            query_view_dirs = (view_vecs / view_norms).astype(np.float32)

        # Batch k-NN query (C++ accelerated) - request more neighbors for filtering
        k_query = self.k_neighbors * 2 if self._has_view_dirs else self.k_neighbors

        with self._lock:
            dists, knn_indices = self.tree.k_nearest_neighbors(
                points_world.astype(np.float32), k_query
            )
            # Get sliced views of the actual data
            map_points = self._points[: self._num_points]
            map_view_dirs = self._view_dirs[: self._num_points] if self._has_view_dirs else None

        # Filter neighbors by view direction compatibility if we have view dirs
        if map_view_dirs is not None and query_view_dirs is not None:
            # Vectorized view direction filtering
            # Get view directions for all neighbors: [N, k_query, 3]
            neighbor_views = map_view_dirs[knn_indices]

            # Dot product of each query's view dir with its neighbors' view dirs
            # query_view_dirs: [N, 3] -> [N, 1, 3]
            # neighbor_views: [N, k_query, 3]
            # Result: [N, k_query]
            dots = np.einsum("ni,nki->nk", query_view_dirs, neighbor_views)

            # Mask incompatible neighbors (dot <= 0)
            incompatible = dots <= 0

            # Set incompatible neighbors to large distance so they sort to end
            dists_masked = dists.copy()
            dists_masked[incompatible] = np.inf

            # Sort each row by masked distance to get compatible neighbors first
            sort_indices = np.argsort(dists_masked, axis=1)

            # Gather sorted indices and distances
            row_indices = np.arange(n_points)[:, None]
            knn_indices = knn_indices[row_indices, sort_indices][:, : self.k_neighbors]
            dists = dists_masked[row_indices, sort_indices][:, : self.k_neighbors]

        # Filter by max distance (using furthest neighbor)
        valid_dist_mask = dists[:, -1] < self.max_dist
        valid_indices = np.where(valid_dist_mask)[0]

        if len(valid_indices) == 0:
            return empty_result

        # Gather neighbor points for all valid queries: [M, k, 3]
        valid_knn_indices = knn_indices[valid_indices]  # [M, k]
        neighbor_points = map_points[valid_knn_indices]  # [M, k, 3]
        query_points = points_world[valid_indices]  # [M, 3]

        # Vectorized plane estimation
        normals, plane_dists, plane_valid = self._estimate_planes_batch(
            neighbor_points, query_points
        )

        if not np.any(plane_valid):
            return empty_result

        # Filter to valid planes
        final_normals = normals[plane_valid]
        final_dists = plane_dists[plane_valid]
        final_indices = valid_indices[plane_valid].astype(np.int32)

        return final_normals, final_dists, final_indices

    def _estimate_planes_batch(
        self,
        neighbor_points: NDArray[np.float32],
        query_points: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        """Vectorized plane estimation using custom 3x3 inverse.

        Solves least-squares plane fitting using explicit 3x3 matrix inverse
        which is faster than np.linalg.solve for small batches.
        Uses Point-LIO's formulation: n·p = -1 for all neighbors.

        Args:
            neighbor_points: [M, k, 3] neighbor points for each query
            query_points: [M, 3] the query points

        Returns:
            Tuple of:
            - normals: [M, 3] plane normals (may be invalid)
            - distances: [M] plane distances
            - valid: [M] boolean mask of valid planes
        """
        # Solve Ax = b using normal equations: x = (A^T A)^-1 @ A^T b
        # A^T @ A: [M, 3, k] @ [M, k, 3] = [M, 3, 3]
        AtA = np.einsum("mki,mkj->mij", neighbor_points, neighbor_points)

        # Add regularization
        AtA = AtA + 1e-6 * np.eye(3, dtype=np.float32)

        # A^T @ b where b = -1: -sum over k
        Atb = -np.sum(neighbor_points, axis=1)  # [M, 3]

        # Custom batched 3x3 inverse (faster than linalg.solve for small matrices)
        AtA_inv = _batch_inv_3x3_np(AtA)

        # x = AtA_inv @ Atb  (batch matrix-vector multiply)
        normvecs = np.einsum("mij,mj->mi", AtA_inv, Atb)  # [M, 3]

        # Compute norms and normalize
        norms = np.linalg.norm(normvecs, axis=1, keepdims=True)  # [M, 1]
        valid = (norms > 1e-6).flatten()  # [M]

        safe_norms = np.where(norms > 1e-6, norms, 1.0)
        normals = (normvecs / safe_norms).astype(np.float32)  # [M, 3]
        plane_dists = (1.0 / safe_norms).flatten().astype(np.float32)  # [M]

        # Validate: check all neighbors close to plane
        residuals = np.abs(np.einsum("mki,mi->mk", neighbor_points, normals) + plane_dists[:, None])
        max_residuals = np.max(residuals, axis=1)
        valid &= max_residuals < self.plane_threshold

        # Flip normals to point towards query
        centroids = np.mean(neighbor_points, axis=1)
        to_query = query_points - centroids
        dot_products = np.sum(normals * to_query, axis=1)
        flip_mask = dot_products < 0
        normals[flip_mask] *= -1
        plane_dists[flip_mask] *= -1

        return normals, plane_dists, valid

    def add_points(
        self,
        points_world: NDArray[np.float32],
        origin: NDArray[np.float32] | None = None,
    ) -> int:
        """Add new points to the map, avoiding duplicate voxels.

        Uses neighbor queries to check if voxels are already occupied,
        similar to Point-LIO's map_incremental approach.

        Args:
            points_world: Points in world frame [N, 3]
            origin: Sensor origin for view direction computation [3]

        Returns:
            Number of points actually added
        """
        if not self._initialized:
            return self.initialize(points_world, origin)

        # First downsample incoming points to one centroid per voxel
        downsampled, view_dirs = self._voxel_downsample(points_world, origin)
        if len(downsampled) == 0:
            return 0

        # Check which voxels are already occupied in the map
        # Like Point-LIO: query nearest neighbor and check if it's in the same voxel
        with self._lock:
            if self._num_points == 0:
                # Empty map, add all points
                points_to_add = downsampled
                views_to_add = view_dirs
            else:
                # Check which voxels are already occupied using radius query
                # (early-exit optimization). Occupied if any point within half voxel size.
                voxel_radius = 0.5 * self.voxel_size
                occupied = self.tree.has_points_within_radius(downsampled, voxel_radius)
                unoccupied_mask = ~occupied

                points_to_add = downsampled[unoccupied_mask]
                views_to_add = view_dirs[unoccupied_mask] if view_dirs is not None else None

            n_add = len(points_to_add)
            if n_add == 0:
                return 0

            # Ensure capacity
            new_total = self._num_points + n_add
            if new_total > self._points_capacity:
                self._grow_capacity(max(new_total * 2, self._points_capacity * 2))

            # Add to k-d tree
            self.tree.add_points(points_to_add)

            # Add to pre-allocated arrays using slice assignment (fast!)
            self._points[self._num_points : new_total] = points_to_add

            if views_to_add is not None:
                self._view_dirs[self._num_points : new_total] = views_to_add
                self._has_view_dirs = True

            self._num_points = new_total

        return n_add

    def _voxel_downsample(
        self,
        points: NDArray[np.float32],
        origin: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
        """Voxel grid downsampling using centroids (like PCL/Point-LIO).

        Computes the centroid of all points in each voxel, outputting
        one synthetic point per occupied voxel. Also computes mean view
        direction per voxel if origin is provided.

        Args:
            points: Input points [N, 3]
            origin: Sensor origin for view direction computation [3]

        Returns:
            Tuple of:
            - Downsampled points [M, 3] where M = number of occupied voxels
            - View directions [M, 3] or None if origin not provided
        """
        if len(points) == 0:
            return points, None

        # Quantize to voxel grid
        voxel_indices = np.floor(points / self.voxel_size).astype(np.int32)

        # Convert voxel indices to unique keys
        # Shift indices to handle negatives
        offset = 100000  # Handles coordinates up to ±30km at 0.3m voxels
        voxel_keys = (
            (voxel_indices[:, 0] + offset).astype(np.int64) * (2 * offset) ** 2
            + (voxel_indices[:, 1] + offset).astype(np.int64) * (2 * offset)
            + (voxel_indices[:, 2] + offset).astype(np.int64)
        )

        # Find unique voxels and compute centroids
        unique_keys, inverse_indices = np.unique(voxel_keys, return_inverse=True)
        n_voxels = len(unique_keys)

        # Count points per voxel
        counts = np.bincount(inverse_indices, minlength=n_voxels)

        # Accumulate sums per voxel using bincount (much faster than add.at)
        centroids = np.column_stack(
            [
                np.bincount(inverse_indices, weights=points[:, 0], minlength=n_voxels),
                np.bincount(inverse_indices, weights=points[:, 1], minlength=n_voxels),
                np.bincount(inverse_indices, weights=points[:, 2], minlength=n_voxels),
            ]
        )

        # Compute mean (centroid)
        centroids = (centroids / counts[:, np.newaxis]).astype(np.float32)

        # Compute view directions if origin provided
        view_dirs: NDArray[np.float32] | None = None
        if origin is not None:
            # For each point, compute normalized view direction (sensor to point)
            view_vecs = points - origin  # [N, 3]
            view_norms = np.linalg.norm(view_vecs, axis=1, keepdims=True)
            view_norms = np.maximum(view_norms, 1e-6)
            normalized_views = view_vecs / view_norms  # [N, 3]

            # Average view direction per voxel using bincount (faster than add.at)
            voxel_view_dirs = np.column_stack(
                [
                    np.bincount(
                        inverse_indices, weights=normalized_views[:, 0], minlength=n_voxels
                    ),
                    np.bincount(
                        inverse_indices, weights=normalized_views[:, 1], minlength=n_voxels
                    ),
                    np.bincount(
                        inverse_indices, weights=normalized_views[:, 2], minlength=n_voxels
                    ),
                ]
            )
            voxel_view_dirs /= counts[:, np.newaxis]

            # Re-normalize the averaged directions
            view_norms = np.linalg.norm(voxel_view_dirs, axis=1, keepdims=True)
            view_norms = np.maximum(view_norms, 1e-6)
            view_dirs = (voxel_view_dirs / view_norms).astype(np.float32)

        return centroids, view_dirs


def estimate_plane_batch(
    points: NDArray[np.float32],
    threshold: float = 0.1,
) -> tuple[NDArray[np.float32], float] | None:
    """Estimate plane from points using PCA.

    Standalone function for testing.

    Args:
        points: Points [N, 3] where N >= 3
        threshold: Planarity threshold

    Returns:
        (normal [3], d) where n·p + d = 0, or None if not planar
    """
    if len(points) < 3:
        return None

    centroid = np.mean(points, axis=0)
    centered = points - centroid

    try:
        _, s, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    if s[1] < 1e-6:
        return None

    planarity = s[2] / s[1]
    if planarity > threshold:
        return None

    normal = vh[2].astype(np.float32)
    d = -np.dot(normal, centroid)

    return normal, float(d)
