"""Unitree L2 LiDAR data types and processing nodes.

This module provides:
1. PointCloud dataclass for representing LiDAR scan data
2. PointCloudCodec for efficient serialization
3. Processing nodes for filtering and visualization

For actual L2 packet decoding, see l2_decoder.py which handles:
- UDP packet parsing (via UdpSensor)
- Protocol decoding (point clouds + IMU)
- Coordinate transforms

See Also:
    examples/l2_decoder.py - L2 packet decoder
    examples/udp_sensor.py - Generic UDP capture
    docs/unitree-l2-integration.md - Complete integration guide
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

import numpy as np

from tinman import In, Out


# =============================================================================
# Data Types
# =============================================================================


@dataclass
class PointCloud:
    """Point cloud data from LiDAR scan.
    
    Attributes:
        timestamp_ns: Capture timestamp in nanoseconds (scan start time)
        seq: Sequence number
        points: Nx3 array of (x, y, z) coordinates in meters
        intensities: N-length array of intensity values (0-255)
        ranges: N-length array of range measurements in meters
        angles: N-length array of angles in radians
        time_increment: Time between consecutive points in seconds
    """
    timestamp_ns: int
    seq: int
    points: np.ndarray  # (N, 3) float32
    intensities: np.ndarray  # (N,) uint8
    ranges: np.ndarray  # (N,) float32
    angles: np.ndarray  # (N,) float32
    time_increment: float = 0.0  # seconds between points


# =============================================================================
# Codec
# =============================================================================


def PointCloudCodec():
    """Create a codec for PointCloud dataclass.
    
    Uses DataclassCodec with NumpyArrayCodec for efficient zero-copy array handling.
    This is best for disk storage (zero-copy reads from mmap).
    """
    from tinman.codecs import DataclassCodec, NumpyArrayCodec, IntCodec, FloatCodec
    
    return DataclassCodec(PointCloud, {
        'timestamp_ns': IntCodec(),
        'seq': IntCodec(),
        'points': NumpyArrayCodec(),
        'intensities': NumpyArrayCodec(),
        'ranges': NumpyArrayCodec(),
        'angles': NumpyArrayCodec(),
        'time_increment': FloatCodec(),
    })


def PointCloudMsgPackCodec():
    """Create a MsgPack codec for PointCloud dataclass.
    
    Uses MsgPack with numpy extension for efficient serialization.
    This is best for network streaming (WebSocket, etc).
    """
    from tinman.codecs import MsgPackDataclassCodec
    
    return MsgPackDataclassCodec(PointCloud)


# =============================================================================
# Processing Nodes
# =============================================================================


async def point_cloud_stats(
    input: Annotated[In[PointCloud], "lidar"],
) -> None:
    """Print point cloud statistics."""
    print("📊 Stats collector started")
    scan_count = 0
    total_points = 0
    first_time: int | None = None
    last_time: int = 0
    
    async for scan in input:
        if first_time is None:
            first_time = scan.timestamp_ns
        last_time = scan.timestamp_ns
        
        scan_count += 1
        total_points += len(scan.points)
        
        if scan_count % 10 == 0:
            elapsed = (last_time - first_time) / 1_000_000_000 if first_time else 0
            actual_hz = scan_count / elapsed if elapsed > 0 else 0
            avg_points = total_points / scan_count
            print(
                f"📊 Scan {scan.seq}: "
                f"{len(scan.points)} points, "
                f"actual Hz: {actual_hz:.1f}, "
                f"avg: {avg_points:.0f} pts/scan"
            )
    
    if first_time is not None and last_time > first_time:
        elapsed = (last_time - first_time) / 1_000_000_000
        avg_hz = scan_count / elapsed
        print(f"📊 Summary: {scan_count} scans, {elapsed:.1f}s, "
              f"avg {avg_hz:.1f} Hz, {total_points} total points")


async def point_cloud_filter(
    input: Annotated[In[PointCloud], "lidar"],
    output: Annotated[Out[PointCloud], "filtered_lidar", PointCloudCodec()],
) -> None:
    """Filter point cloud data (remove outliers, downsample, etc.)."""
    print("🔍 Filter started")
    
    async for scan in input:
        # Filter by range
        mask = (scan.ranges >= 0.1) & (scan.ranges <= 30.0)
        
        # Create filtered point cloud
        filtered = PointCloud(
            timestamp_ns=scan.timestamp_ns,
            seq=scan.seq,
            points=scan.points[mask],
            intensities=scan.intensities[mask],
            ranges=scan.ranges[mask],
            angles=scan.angles[mask],
        )
        
        await output.publish(filtered)
    
    print("🔍 Filter stopped")


async def point_cloud_visualize(
    input: Annotated[In[PointCloud], "lidar"],
) -> None:
    """Visualize point cloud data (placeholder for visualization logic)."""
    print("🎨 Visualizer started")
    
    # You could use:
    # - Open3D for 3D visualization
    # - matplotlib for 2D top-down view
    # - Custom OpenGL/Pygame renderer
    
    async for scan in input:
        # Placeholder: print basic stats
        if scan.seq % 10 == 0:
            print(f"🎨 Visualizing scan {scan.seq}: {len(scan.points)} points")
    
    print("🎨 Visualizer stopped")
