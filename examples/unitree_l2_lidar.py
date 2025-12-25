"""Unitree L2 LiDAR sensor node example.

This example demonstrates:
1. A sensor node that captures point cloud data from Unitree L2 LiDAR
2. Using a custom PointCloudCodec for efficient serialization
3. Using Timer for controlled scan rates
4. Recording and playing back LiDAR data

Communication Mode:
    This example uses Ethernet/UDP mode (recommended for tinman).
    The L2 also supports serial mode - see docs/unitree-l2-integration.md
    for comparison and implementation details.

Network Setup:
    1. Configure L2 IP (default usually 192.168.1.100)
    2. Set your computer's network interface to same subnet:
       sudo ifconfig eth0 192.168.1.10 netmask 255.255.255.0
    3. Test: ping 192.168.1.100
    4. Check data: sudo tcpdump -i eth0 -n src 192.168.1.100

Usage:
    # Record 10 seconds of LiDAR data
    tinman run examples.unitree_l2_lidar:record_pipeline --log-dir lidar_logs/

    # Playback recorded data (realtime)
    tinman playback examples.unitree_l2_lidar:display_nodes --from lidar_logs/ --speed 1.0

    # Playback stats only (fast-forward)
    tinman playback examples.unitree_l2_lidar:stats_nodes --from lidar_logs/
    
See Also:
    docs/unitree-l2-integration.md - Complete integration guide
"""

from __future__ import annotations

import asyncio
import socket
import struct
from dataclasses import dataclass
from typing import Annotated

import numpy as np

from tinman import In, Out
from tinman.oblog import Codec
from tinman.timer import Timer


# =============================================================================
# Data Types
# =============================================================================


@dataclass
class PointCloud:
    """Point cloud data from LiDAR scan.
    
    Attributes:
        timestamp_ns: Capture timestamp in nanoseconds
        seq: Sequence number
        points: Nx3 array of (x, y, z) coordinates in meters
        intensities: N-length array of intensity values (0-255)
        ranges: N-length array of range measurements in meters
        angles: N-length array of angles in radians
    """
    timestamp_ns: int
    seq: int
    points: np.ndarray  # (N, 3) float32
    intensities: np.ndarray  # (N,) uint8
    ranges: np.ndarray  # (N,) float32
    angles: np.ndarray  # (N,) float32


# =============================================================================
# Codec
# =============================================================================


class PointCloudCodec(Codec[PointCloud]):
    """Efficient codec for point cloud data.
    
    Uses numpy's native binary format for arrays to avoid overhead.
    """
    
    def encode(self, item: PointCloud) -> bytes:
        """Encode point cloud to bytes."""
        # Header: timestamp, seq, num_points
        num_points = len(item.points)
        header = struct.pack('<QII', item.timestamp_ns, item.seq, num_points)
        
        # Serialize arrays directly as bytes
        points_bytes = item.points.astype(np.float32).tobytes()
        intensities_bytes = item.intensities.astype(np.uint8).tobytes()
        ranges_bytes = item.ranges.astype(np.float32).tobytes()
        angles_bytes = item.angles.astype(np.float32).tobytes()
        
        return header + points_bytes + intensities_bytes + ranges_bytes + angles_bytes
    
    def decode(self, data: bytes) -> PointCloud:
        """Decode bytes to point cloud."""
        # Parse header
        header_size = struct.calcsize('<QII')
        timestamp_ns, seq, num_points = struct.unpack('<QII', data[:header_size])
        
        offset = header_size
        
        # Parse arrays
        points_size = num_points * 3 * 4  # 3 floats per point
        points = np.frombuffer(
            data[offset:offset + points_size], 
            dtype=np.float32
        ).reshape(-1, 3)
        offset += points_size
        
        intensities_size = num_points
        intensities = np.frombuffer(
            data[offset:offset + intensities_size],
            dtype=np.uint8
        )
        offset += intensities_size
        
        ranges_size = num_points * 4
        ranges = np.frombuffer(
            data[offset:offset + ranges_size],
            dtype=np.float32
        )
        offset += ranges_size
        
        angles_size = num_points * 4
        angles = np.frombuffer(
            data[offset:offset + angles_size],
            dtype=np.float32
        )
        
        return PointCloud(
            timestamp_ns=timestamp_ns,
            seq=seq,
            points=points,
            intensities=intensities,
            ranges=ranges,
            angles=angles,
        )


# =============================================================================
# Sensor Node
# =============================================================================


class UnitreeL2Sensor:
    """Unitree L2 LiDAR capture node.
    
    Connects to the L2 LiDAR via UDP/TCP, receives point cloud data,
    and publishes to the "lidar" channel.
    
    Example:
        >>> sensor = UnitreeL2Sensor(ip="192.168.1.100", port=2368, scan_rate=10.0)
        >>> await run([sensor.run, point_cloud_processor])
    """
    
    def __init__(
        self,
        ip: str = "192.168.1.100",
        port: int = 2368,
        scan_rate: float = 10.0,  # Hz
        duration: float | None = None,
        max_range: float = 30.0,  # meters
        min_range: float = 0.1,
    ):
        """Initialize L2 LiDAR sensor.
        
        Args:
            ip: LiDAR device IP address
            port: UDP port for data stream
            scan_rate: Expected scans per second
            duration: How long to capture (None = indefinitely)
            max_range: Maximum valid range in meters
            min_range: Minimum valid range in meters
        """
        self.ip = ip
        self.port = port
        self.scan_rate = scan_rate
        self.duration = duration
        self.max_range = max_range
        self.min_range = min_range
    
    async def run(
        self,
        output: Annotated[Out[PointCloud], "lidar", PointCloudCodec()],
        timer: Timer,
    ) -> None:
        """Capture and publish LiDAR scans.
        
        Uses Timer.periodic() for consistent scan timing that works
        correctly in both real-time and playback modes.
        """
        loop = asyncio.get_running_loop()
        
        # Create UDP socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', self.port))
        sock.setblocking(False)
        
        try:
            seq = 0
            start_time = timer.time_ns()
            end_time = (
                start_time + int(self.duration * 1_000_000_000)
                if self.duration
                else None
            )
            
            print(f"📡 L2 LiDAR started ({self.ip}:{self.port}, {self.scan_rate} Hz)")
            
            # Buffer for accumulating packets into complete scans
            scan_buffer = []
            
            async for tick_time in timer.periodic(1.0 / self.scan_rate):
                # Check duration limit
                if end_time and tick_time >= end_time:
                    break
                
                # Receive and parse LiDAR packets
                # Note: This is a simplified example. Real implementation would:
                # 1. Handle multi-packet scans
                # 2. Parse Unitree's specific packet format
                # 3. Handle packet loss and reordering
                
                try:
                    # Receive packet (non-blocking, offloaded to executor)
                    data = await loop.sock_recv(sock, 1500)
                    
                    # Parse packet (you'll need to implement based on L2 protocol)
                    points_data = self._parse_l2_packet(data, scan_buffer)
                    
                    if points_data is None:
                        # Scan not complete yet
                        continue
                    
                    # Create point cloud from accumulated data
                    point_cloud = PointCloud(
                        timestamp_ns=tick_time,
                        seq=seq,
                        **points_data
                    )
                    
                    await output.publish(point_cloud)
                    seq += 1
                    
                    # Clear buffer for next scan
                    scan_buffer.clear()
                    
                    if seq % int(self.scan_rate) == 0:
                        elapsed = (tick_time - start_time) / 1_000_000_000
                        print(f"📡 Captured {seq} scans ({elapsed:.1f}s, "
                              f"{len(point_cloud.points)} points/scan)")
                
                except BlockingIOError:
                    print("⚠️  No data available, waiting...")
                    continue
            
            print(f"📡 L2 LiDAR stopped ({seq} scans total)")
        
        finally:
            sock.close()
    
    def _parse_l2_packet(
        self, 
        packet: bytes, 
        scan_buffer: list
    ) -> dict | None:
        """Parse Unitree L2 packet format.
        
        TODO: Implement based on Unitree L2 protocol specification.
        This is a placeholder showing the expected structure.
        
        Returns:
            Dictionary with points, intensities, ranges, angles if scan complete,
            None if more packets needed.
        """
        # Placeholder implementation - you'll need to implement based on L2 spec
        # The L2 likely sends:
        # - Header with packet metadata
        # - Point data (range, angle, intensity) in blocks
        # - Footer indicating scan complete
        
        # Example structure (ADJUST TO ACTUAL L2 FORMAT):
        # header = struct.unpack('<IHHH', packet[:8])
        # packet_type, scan_id, packet_num, total_packets = header
        
        # scan_buffer.append(packet)
        
        # if len(scan_buffer) == total_packets:
        #     # Combine all packets into point cloud
        #     return self._assemble_scan(scan_buffer)
        
        # return None
        
        # For now, generate dummy data
        num_points = 1000
        angles = np.linspace(0, 2 * np.pi, num_points, dtype=np.float32)
        ranges = np.random.uniform(1.0, 10.0, num_points).astype(np.float32)
        
        # Convert polar to Cartesian
        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        z = np.zeros_like(x)
        points = np.stack([x, y, z], axis=1)
        
        intensities = np.random.randint(0, 256, num_points, dtype=np.uint8)
        
        return {
            'points': points,
            'intensities': intensities,
            'ranges': ranges,
            'angles': angles,
        }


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


# =============================================================================
# CLI-friendly exports
# =============================================================================


def create_sensor(
    ip: str = "192.168.1.100",
    scan_rate: float = 10.0,
    duration: float = 10.0
):
    """Factory to create an L2 LiDAR sensor node."""
    return UnitreeL2Sensor(
        ip=ip,
        scan_rate=scan_rate,
        duration=duration
    ).run


def record_pipeline():
    """Factory returning nodes for recording LiDAR data."""
    sensor = UnitreeL2Sensor(scan_rate=10.0, duration=10.0)
    return [sensor.run, point_cloud_stats]


# Nodes for playback
stats_nodes = [point_cloud_stats]
display_nodes = [point_cloud_stats, point_cloud_visualize]
filter_pipeline = [point_cloud_filter, point_cloud_stats]
