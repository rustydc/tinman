"""Unitree L2 LiDAR packet decoder.

This module decodes raw UDP packets from the Unitree L2 LiDAR into point clouds and IMU data.
Based on: https://github.com/dilohn/unitree-L2-lidar/blob/main/decode_lidar_3d.py
Protocol: https://github.com/unitreerobotics/unilidar_sdk2/blob/main/unitree_lidar_sdk/include/unitree_lidar_protocol.h

Usage:
    # Capture and decode L2 data (point clouds + IMU)
    from examples.udp_sensor import UdpSensor
    from examples.l2_decoder import l2_decoder
    
    sensor = UdpSensor(port=6201, duration=10.0)
    await run([sensor.run, l2_decoder, point_cloud_consumer, imu_consumer])
"""

from __future__ import annotations

import binascii
import math
import struct
from dataclasses import dataclass
from typing import Annotated

import numpy as np

from tinman import In, Out
from tinman.oblog import Codec

# Import from other examples
from examples.udp_sensor import UdpPacket
from examples.unitree_l2_lidar import PointCloud, PointCloudCodec


# L2 packet constants
MAGIC = b"\x55\xAA\x05\x0A"
POINTCLOUD_TYPE = 0x66  # 102 - 3D point cloud packet type
IMU_TYPE = 0x68         # 104 - IMU packet type
MAX_POINTS = 300

# Track which packet types we've warned about (to avoid spamming logs)
_warned_packet_types: set[int] = set()


# =============================================================================
# Parsed Packet Dataclasses
# =============================================================================

@dataclass
class L2PointCloudPacket:
    """Parsed L2 point cloud packet (type 0x66).
    
    Contains the semantic content from a point cloud packet.
    """
    # Timing
    timestamp_ns: int
    seq: int
    
    # Calibration parameters
    a_axis_dist: float
    b_axis_dist: float
    theta_angle_bias: float
    alpha_angle_bias: float
    beta_angle: float
    xi_angle: float
    range_bias: float
    range_scale: float
    
    # Scan geometry
    h_angle_start: float
    h_angle_step: float
    angle_min: float
    angle_increment: float
    time_increment: float
    
    # Point data
    ranges_mm: np.ndarray      # uint16[point_num]
    intensities: np.ndarray    # uint8[point_num]
    
    # CRC validation
    crc_ok: bool


@dataclass
class L2ImuPacket:
    """Parsed L2 IMU packet (type 0x68).
    
    Contains the semantic content from an IMU packet.
    """
    timestamp_ns: int
    seq: int
    quaternion: np.ndarray         # float32[4] - [x, y, z, w]
    angular_velocity: np.ndarray   # float32[3] - rad/s
    linear_acceleration: np.ndarray  # float32[3] - m/s²
    crc_ok: bool


# =============================================================================
# IMU Data Class
# =============================================================================

@dataclass
class ImuData:
    """IMU data from Unitree L2 LiDAR.
    
    Attributes:
        timestamp_ns: Timestamp in nanoseconds
        seq: Sequence number
        quaternion: Orientation as [x, y, z, w] quaternion
        angular_velocity: Angular velocity [x, y, z] in rad/s
        linear_acceleration: Linear acceleration [x, y, z] in m/s²
    """
    timestamp_ns: int
    seq: int
    quaternion: np.ndarray      # [x, y, z, w]
    angular_velocity: np.ndarray   # [x, y, z] rad/s
    linear_acceleration: np.ndarray  # [x, y, z] m/s²


class ImuDataCodec(Codec[ImuData]):
    """Codec for serializing/deserializing IMU data."""
    
    def encode(self, item: ImuData) -> bytes:
        # Pack: timestamp (Q), seq (I), quaternion (4f), angular_vel (3f), linear_accel (3f)
        return struct.pack(
            "<QI10f",
            item.timestamp_ns,
            item.seq,
            *item.quaternion,
            *item.angular_velocity,
            *item.linear_acceleration,
        )
    
    def decode(self, data: bytes) -> ImuData:
        values = struct.unpack("<QI10f", data)
        return ImuData(
            timestamp_ns=values[0],
            seq=values[1],
            quaternion=np.array(values[2:6], dtype=np.float32),
            angular_velocity=np.array(values[6:9], dtype=np.float32),
            linear_acceleration=np.array(values[9:12], dtype=np.float32),
        )


# =============================================================================
# Unified L2 Decoder (Point Clouds + IMU)
# =============================================================================


async def l2_decoder(
    input: Annotated[In[UdpPacket], "udp"],
    lidar_output: Annotated[Out[PointCloud], "pointclouds", PointCloudCodec()],
    imu_output: Annotated[Out[ImuData], "imu", ImuDataCodec()],
) -> None:
    """Decode Unitree L2 UDP packets into point clouds and IMU data.
    
    This unified decoder handles both packet types:
    - Type 0x66 (102): 3D point cloud data -> lidar channel
    - Type 0x68 (104): IMU data -> imu channel
    """
    print("🔧 L2 decoder started (point clouds + IMU)")
    
    pointcloud_count = 0
    imu_count = 0
    decode_errors = 0
    crc_errors = 0
    
    async for udp_packet in input:
        try:
            data = udp_packet.data
            offset = 0
            
            # Process all packets in this UDP payload (there may be multiple)
            while offset < len(data):
                # Quick check for minimum packet size and magic
                remaining = len(data) - offset
                if remaining < 24:
                    break
                
                magic, packet_type, packet_size = struct.unpack_from("<4sII", data, offset)
                if magic != MAGIC:
                    break  # No more valid packets
                
                # Check if we have enough data for this packet
                if packet_size > remaining:
                    if packet_type not in _warned_packet_types:
                        _warned_packet_types.add(packet_type)
                        print(f"⚠️  Packet size mismatch for type {packet_type} (0x{packet_type:02x}): "
                              f"header says {packet_size}, remaining {remaining}")
                    break
                
                # Extract this packet
                packet = data[offset:offset + packet_size]
                offset += packet_size
            
                # Route based on packet type
                if packet_type == POINTCLOUD_TYPE:
                    # Parse point cloud packet
                    parsed = _parse_l2_packet(packet)
                    if parsed is None:
                        continue
                    
                    # Check CRC
                    if not parsed.crc_ok:
                        crc_errors += 1
                        continue
                    
                    # Extract and transform point cloud
                    point_cloud = _transform_pointcloud(parsed)
                    if point_cloud is not None:
                        await lidar_output.publish(point_cloud)
                        pointcloud_count += 1
                        
                        if pointcloud_count == 1:
                            _debug_first_pointcloud(parsed, point_cloud)
                        
                elif packet_type == IMU_TYPE:
                    # Parse IMU packet
                    parsed_imu = _parse_l2_imu_packet(packet)
                    if parsed_imu is None:
                        continue
                    
                    # Check CRC
                    if not parsed_imu.crc_ok:
                        crc_errors += 1
                        continue
                    
                    # Create IMU data
                    imu_data = ImuData(
                        timestamp_ns=parsed_imu.timestamp_ns,
                        seq=parsed_imu.seq,
                        quaternion=parsed_imu.quaternion,
                        angular_velocity=parsed_imu.angular_velocity,
                        linear_acceleration=parsed_imu.linear_acceleration,
                    )
                    
                    await imu_output.publish(imu_data)
                    imu_count += 1
                    
                    if imu_count == 1:
                        print(f"🔍 First IMU: quat=[{imu_data.quaternion[0]:.3f}, {imu_data.quaternion[1]:.3f}, "
                              f"{imu_data.quaternion[2]:.3f}, {imu_data.quaternion[3]:.3f}] "
                              f"accel=[{imu_data.linear_acceleration[0]:.2f}, {imu_data.linear_acceleration[1]:.2f}, "
                              f"{imu_data.linear_acceleration[2]:.2f}]")
                
                else:
                    # Unknown packet type - warn once per type
                    if packet_type not in _warned_packet_types:
                        _warned_packet_types.add(packet_type)
                        print(f"⚠️  Unknown packet type: {packet_type} (0x{packet_type:02x}), size={packet_size}")
        
        except ValueError as e:
            decode_errors += 1
            if decode_errors % 10 == 1:
                print(f"⚠️  Decode error: {e}")
            continue
    
    print(f"🔧 L2 decoder stopped: {pointcloud_count} point clouds, {imu_count} IMU, "
          f"{decode_errors} errors, {crc_errors} CRC errors")


def _transform_pointcloud(pkt: L2PointCloudPacket) -> PointCloud | None:
    """Transform parsed packet data into a PointCloud."""
    point_num = len(pkt.ranges_mm)
    if point_num == 0:
        return None
    
    # Precompute rotation constants
    sin_beta = math.sin(pkt.beta_angle)
    cos_beta = math.cos(pkt.beta_angle)
    sin_xi = math.sin(pkt.xi_angle)
    cos_xi = math.cos(pkt.xi_angle)
    cos_beta_sin_xi = cos_beta * sin_xi
    sin_beta_cos_xi = sin_beta * cos_xi
    sin_beta_sin_xi = sin_beta * sin_xi
    cos_beta_cos_xi = cos_beta * cos_xi
    
    # Starting angles
    alpha_cur = pkt.angle_min + pkt.alpha_angle_bias
    theta_cur = pkt.h_angle_start + pkt.theta_angle_bias
    alpha_step = pkt.angle_increment
    theta_step = pkt.h_angle_step
    
    # Compute 3D coordinates
    x_coords = np.zeros(point_num, dtype=np.float32)
    y_coords = np.zeros(point_num, dtype=np.float32)
    z_coords = np.zeros(point_num, dtype=np.float32)
    
    for j in range(point_num):
        raw_r = pkt.ranges_mm[j]
        if raw_r < 1:
            alpha_cur += alpha_step
            theta_cur += theta_step
            continue
        
        r = pkt.range_scale * (raw_r + pkt.range_bias)
        
        sin_a = math.sin(alpha_cur)
        cos_a = math.cos(alpha_cur)
        sin_t = math.sin(theta_cur)
        cos_t = math.cos(theta_cur)
        
        A = (-cos_beta_sin_xi + sin_beta_cos_xi * sin_a) * r + pkt.b_axis_dist
        B = cos_a * cos_xi * r
        C = (sin_beta_sin_xi + cos_beta_cos_xi * sin_a) * r
        
        x_coords[j] = cos_t * A - sin_t * B
        y_coords[j] = sin_t * A + cos_t * B
        z_coords[j] = C + pkt.a_axis_dist
        
        alpha_cur += alpha_step
        theta_cur += theta_step
    
    points = np.stack([x_coords, y_coords, z_coords], axis=1)
    angles = np.linspace(
        pkt.h_angle_start + pkt.theta_angle_bias,
        pkt.h_angle_start + pkt.theta_angle_bias + (point_num - 1) * theta_step,
        point_num, dtype=np.float32
    )
    
    # Note: range_scale converts raw values to meters, so points are already in meters
    # ranges_mm is actually in raw units, convert to meters for the output
    return PointCloud(
        timestamp_ns=pkt.timestamp_ns,
        seq=pkt.seq,
        points=points,  # Already in meters after range_scale multiplication
        intensities=pkt.intensities,
        ranges=pkt.ranges_mm.astype(np.float32) * pkt.range_scale,  # Convert to meters
        angles=angles,
    )


def _debug_first_pointcloud(pkt: L2PointCloudPacket, cloud: PointCloud) -> None:
    """Print debug info for first point cloud."""
    print(f"🔍 Calibration: a_axis={pkt.a_axis_dist}, b_axis={pkt.b_axis_dist}, "
          f"beta={pkt.beta_angle:.4f}, xi={pkt.xi_angle:.4f}")
    print(f"🔍 Geometry: h_start={pkt.h_angle_start:.4f}, h_step={pkt.h_angle_step:.6f}, "
          f"angle_min={pkt.angle_min:.4f}, increment={pkt.angle_increment:.6f}")
    valid = cloud.ranges > 0.001
    if np.any(valid):
        print(f"🔍 3D (valid points): X=[{cloud.points[valid, 0].min():.2f}, {cloud.points[valid, 0].max():.2f}] "
              f"Y=[{cloud.points[valid, 1].min():.2f}, {cloud.points[valid, 1].max():.2f}] "
              f"Z=[{cloud.points[valid, 2].min():.2f}, {cloud.points[valid, 2].max():.2f}] m")


def _parse_l2_imu_packet(packet: bytes) -> L2ImuPacket | None:
    """Parse a raw L2 IMU packet.
    
    Returns:
        L2ImuPacket with parsed data, or None if not an IMU packet.
    """
    if len(packet) < 24:
        raise ValueError(f"Packet too short, got {len(packet)} bytes")
    
    magic, packet_type, packet_size = struct.unpack_from("<4sII", packet, 0)
    if magic != MAGIC:
        hex_dump = ' '.join(f'{b:02x}' for b in packet[:16])
        raise ValueError(f"Bad magic: {magic!r}. First 16 bytes: {hex_dump}")
    
    if packet_type != IMU_TYPE:
        return None
    
    if len(packet) != packet_size:
        raise ValueError(f"Packet size mismatch: header says {packet_size}, actual {len(packet)}")
    
    # DataInfo (16 B at offset 12)
    seq, payload_size, sec, nsec = struct.unpack_from("<IIII", packet, 12)
    
    # IMU data at offset 28
    quaternion = struct.unpack_from("<4f", packet, 28)
    angular_velocity = struct.unpack_from("<3f", packet, 44)
    linear_acceleration = struct.unpack_from("<3f", packet, 56)
    
    # CRC check - covers data only (excludes 12-byte FrameHeader)
    tail_off = packet_size - 12
    crc32_recv, = struct.unpack_from("<I", packet, tail_off)
    crc_computed = binascii.crc32(packet[12:tail_off]) & 0xFFFFFFFF  # data only
    
    return L2ImuPacket(
        timestamp_ns=sec * 1_000_000_000 + nsec,
        seq=seq,
        quaternion=np.array(quaternion, dtype=np.float32),
        angular_velocity=np.array(angular_velocity, dtype=np.float32),
        linear_acceleration=np.array(linear_acceleration, dtype=np.float32),
        crc_ok=(crc32_recv == crc_computed),
    )


# =============================================================================
# Point Cloud Packet Parser
# =============================================================================

def _parse_l2_packet(packet: bytes) -> L2PointCloudPacket | None:
    """Parse a raw L2 LiDAR point cloud packet.
    
    Based on the Unitree L2 protocol specification.
    
    Returns:
        L2PointCloudPacket with parsed data, or None if packet should be ignored.
    
    Raises:
        ValueError: If packet is invalid or malformed.
    """
    # Minimal length: FrameHeader (12) + FrameTail (12)
    if len(packet) < 12 + 12:
        raise ValueError(f"Packet too short, got {len(packet)} bytes")
    
    # Parse FrameHeader (little-endian) - starts at offset 0
    magic, packet_type, packet_size = struct.unpack_from("<4sII", packet, 0)
    if magic != MAGIC:
        hex_dump = ' '.join(f'{b:02x}' for b in packet[:16])
        raise ValueError(f"Bad magic: {magic!r}, expected {MAGIC!r}. First 16 bytes: {hex_dump}")
    
    # Skip IMU packets (type 0x68)
    if packet_type == IMU_TYPE:
        return None
    
    if packet_type != POINTCLOUD_TYPE:
        raise ValueError(f"Unexpected packet_type: {packet_type:#x} (expected {POINTCLOUD_TYPE:#x})")
    
    if len(packet) != packet_size:
        raise ValueError(f"Packet size mismatch: header says {packet_size}, actual {len(packet)}")
    
    # DataInfo (16 B at offset 12)
    seq, payload_size, sec, nsec = struct.unpack_from("<IIII", packet, 12)
    
    # Skip InsideState (36 B at offset 28) - not needed for semantic content
    
    # Calibration params (32 B at offset 64)
    (
        a_axis_dist, b_axis_dist, theta_angle_bias, alpha_angle_bias,
        beta_angle, xi_angle, range_bias, range_scale
    ) = struct.unpack_from("<ffffffff", packet, 64)
    
    # Scan geometry and timing (32 B at offset 96)
    (
        h_angle_start, h_angle_step, scan_period, range_min,
        range_max, angle_min, angle_increment, time_increment
    ) = struct.unpack_from("<ffffffff", packet, 96)
    
    # Point data begins at offset 128
    point_num, = struct.unpack_from("<I", packet, 128)
    if point_num > MAX_POINTS:
        raise ValueError(f"point_num {point_num} exceeds max {MAX_POINTS}")
    
    # Fixed-size arrays of 300, but only use point_num
    ranges = struct.unpack_from("<300H", packet, 132)
    intensities = struct.unpack_from("<300B", packet, 732)
    
    # CRC check - covers data only (excludes 12-byte FrameHeader)
    tail_off = packet_size - 12
    crc32_recv, = struct.unpack_from("<I", packet, tail_off)
    crc_computed = binascii.crc32(packet[12:tail_off]) & 0xFFFFFFFF  # data only
    crc_ok = (crc32_recv == crc_computed)
    
    return L2PointCloudPacket(
        timestamp_ns=sec * 1_000_000_000 + nsec,
        seq=seq,
        a_axis_dist=a_axis_dist,
        b_axis_dist=b_axis_dist,
        theta_angle_bias=theta_angle_bias,
        alpha_angle_bias=alpha_angle_bias,
        beta_angle=beta_angle,
        xi_angle=xi_angle,
        range_bias=range_bias,
        range_scale=range_scale,
        h_angle_start=h_angle_start,
        h_angle_step=h_angle_step,
        angle_min=angle_min,
        angle_increment=angle_increment,
        time_increment=time_increment,
        ranges_mm=np.array(ranges[:point_num], dtype=np.uint16),
        intensities=np.array(intensities[:point_num], dtype=np.uint8),
        crc_ok=(crc32_recv == crc_computed),
    )


# =============================================================================
# CLI-friendly pipelines
# =============================================================================

def create_l2_pipeline():
    """Create a complete L2 capture and decode pipeline with point clouds and IMU."""
    from examples.udp_sensor import UdpSensor
    from examples.unitree_l2_lidar import point_cloud_stats
    
    sensor = UdpSensor(port=6201, duration=10.0)
    
    # Unified decoder outputs both lidar and IMU to different channels
    async def decoder(
        input: Annotated[In[UdpPacket], "udp"],
        lidar_output: Annotated[Out[PointCloud], "lidar", PointCloudCodec()],
        imu_output: Annotated[Out[ImuData], "imu", ImuDataCodec()],
    ):
        await l2_decoder(input, lidar_output, imu_output)
    
    return [sensor.run, decoder, point_cloud_stats]


# =============================================================================
# PLY Export
# =============================================================================

class PlyWriter:
    """Accumulates point clouds and writes to PLY file."""
    
    def __init__(self, output_path: str = "pointcloud.ply", max_points: int = 1_000_000):
        """Initialize PLY writer.
        
        Args:
            output_path: Path to output PLY file
            max_points: Maximum number of points to accumulate (prevents memory overflow)
        """
        self.output_path = output_path
        self.max_points = max_points
        self.all_points = []
        self.all_intensities = []
        self.point_count = 0
        
    async def accumulate(
        self,
        pcl: Annotated[In[PointCloud], "pointclouds"],
    ):
        """Accumulate point clouds and write to PLY on completion."""
        z_values = []  # Track Z values to verify 3D structure
        
        async for cloud in pcl:
            if self.point_count >= self.max_points:
                print(f"⚠️  Reached max points ({self.max_points}), stopping accumulation")
                break
                
            # Add points from this cloud
            self.all_points.append(cloud.points)
            self.all_intensities.append(cloud.intensities)
            self.point_count += len(cloud.points)
            
            # Track Z range
            z_values.extend(cloud.points[:, 2])
            
            if self.point_count % 10000 == 0:
                z_min, z_max = np.min(z_values), np.max(z_values)
                print(f"📊 Accumulated {self.point_count} points, Z range: [{z_min:.3f}, {z_max:.3f}]")
        
        # Final stats
        if z_values:
            z_min, z_max = np.min(z_values), np.max(z_values)
            print(f"📊 Final: {self.point_count} points, Z range: [{z_min:.3f}, {z_max:.3f}]")
        
        # Write PLY file when done
        self._write_ply()
    
    def _write_ply(self):
        """Write accumulated points to PLY file."""
        if not self.all_points:
            print("⚠️  No points to write")
            return
        
        # Concatenate all points
        points = np.vstack(self.all_points)
        intensities = np.hstack(self.all_intensities)
        
        # Write PLY file
        with open(self.output_path, 'w') as f:
            # Write header - use RGB colors for better viewer compatibility
            # Most PLY viewers display RGB colors but may ignore custom 'intensity' property
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # Write points with intensity as grayscale RGB
            for i, (x, y, z) in enumerate(points):
                intensity = int(intensities[i])
                f.write(f"{x} {y} {z} {intensity} {intensity} {intensity}\n")
        
        print(f"✅ Wrote {len(points)} points to {self.output_path}")


def create_l2_to_ply_pipeline(output_ply: str = "l2_scan.ply", duration: float = 10.0):
    """Create pipeline that captures L2 data and saves to PLY file.
    
    Args:
        output_ply: Output PLY file path
        duration: How long to capture (seconds)
    
    Usage:
        tinman run examples.l2_decoder:create_l2_to_ply_pipeline
    """
    from examples.udp_sensor import UdpSensor
    
    sensor = UdpSensor(port=6201, duration=duration)
    
    # Unified decoder outputs both lidar and IMU to different channels
    async def decoder(
        input: Annotated[In[UdpPacket], "udp"],
        lidar_output: Annotated[Out[PointCloud], "pointclouds", PointCloudCodec()],
        imu_output: Annotated[Out[ImuData], "imu", ImuDataCodec()],
    ):
        await l2_decoder(input, lidar_output, imu_output)
    
    # Create PLY writer
    ply_writer = PlyWriter(output_path=output_ply)
    
    return [decoder, ply_writer.accumulate]
