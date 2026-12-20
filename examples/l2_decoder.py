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
import struct
from dataclasses import dataclass
from typing import Annotated

import numpy as np

# Import from other examples
from examples.udp_sensor import UdpPacket
from examples.unitree_l2_lidar import PointCloud, PointCloudCodec
from tinman import In, Out

# L2 packet constants
MAGIC = b"\x55\xaa\x05\x0a"
POINTCLOUD_TYPE = 0x66  # 102 - 3D point cloud packet type
IMU_TYPE = 0x68  # 104 - IMU packet type
MAX_POINTS = 300

# Track which packet types we've warned about (to avoid spamming logs)
_warned_packet_types: set[int] = set()


# =============================================================================
# Calibration (measured on this unit, Dec 2026; see tools/l2/)
# =============================================================================


@dataclass(frozen=True)
class L2Calibration:
    """Corrections applied to what the L2 reports. All were measured from captures.

    clock_scale: the device clock runs at half speed (99 s of wall time reads as 49.5 s),
        so stamps are doubled. `time_increment` is already in real seconds and is left alone:
        a packet's 300 returns span about 2.3 ms, half the 4.6 ms between packets.
    range_offset_m: every range reads long by a constant (fits give 0.11-0.14 m). A constant
        offset keeps an ordinary room self-consistent; it shows as thin two-sided structures
        (a beam, a partition) coming out too thin and as flat surfaces bowing.
    imu_to_lidar_deg: rotation vector (degrees) taking IMU axes to lidar axes. The IMU sits
        about 2 degrees off, mostly about z. Gyro, accelerometer and quaternion are all
        re-expressed in the lidar frame.
    drop_angle_glitch: while the unit is handled the slow axis now and then reports a
        horizontal step about 7x too large for one revolution (~54 packets), which misplaces
        whole scan lines by up to ~50 degrees. Those packets are dropped (tools/l2/export_scans.py
        can repair them offline).
    """

    clock_scale: float = 2.0
    range_offset_m: float = 0.11
    imu_to_lidar_deg: tuple[float, float, float] = (-0.45, 0.6, -1.9)
    drop_angle_glitch: bool = True
    glitch_tol: float = 0.04

    def imu_rotation(self) -> np.ndarray:
        """3x3 matrix taking a vector in IMU axes to lidar axes."""
        v = np.radians(np.asarray(self.imu_to_lidar_deg, dtype=np.float64))
        angle = float(np.linalg.norm(v))
        if angle < 1e-12:
            return np.eye(3)
        k = v / angle
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    def imu_quaternion(self) -> np.ndarray:
        """The same rotation as an [x, y, z, w] quaternion."""
        v = np.radians(np.asarray(self.imu_to_lidar_deg, dtype=np.float64))
        angle = float(np.linalg.norm(v))
        if angle < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0])
        return np.r_[v / angle * np.sin(angle / 2), np.cos(angle / 2)]


L2_CALIBRATION = L2Calibration()
L2_RAW = L2Calibration(clock_scale=1.0, range_offset_m=0.0, imu_to_lidar_deg=(0.0, 0.0, 0.0),
                       drop_angle_glitch=False)


class AngleGlitchFilter:
    """Spots point-cloud packets whose horizontal step is off the unit's usual one.

    The usual step is the median of recently accepted packets. The motor's speed does wander
    by a few percent, so a run of rejected packets that agree with each other and sit near
    the usual step is taken as the new normal (a glitch reads 1.16x or about 7x, never that).
    """

    def __init__(self, tol: float = 0.04, history: int = 201, relearn: int = 40):
        self.tol = tol
        self.history = history
        self.relearn = relearn
        self._steps: list[float] = []
        self._rejected: list[float] = []
        self.dropped = 0

    def ok(self, h_angle_step: float) -> bool:
        if len(self._steps) < 20:  # not enough to judge yet: accept and learn
            self._steps.append(h_angle_step)
            return True
        nominal = float(np.median(self._steps))
        if nominal != 0 and abs(h_angle_step / nominal - 1) > self.tol:
            near = abs(h_angle_step / nominal - 1) < 0.10
            self._rejected = (self._rejected + [h_angle_step]) if near else []
            r = self._rejected
            if len(r) >= self.relearn and (max(r) - min(r)) < 0.02 * abs(nominal):
                self._steps, self._rejected = r[-self.history:], []  # the motor changed speed
                return True
            self.dropped += 1
            return False
        self._rejected = []
        self._steps.append(h_angle_step)
        if len(self._steps) > self.history:
            del self._steps[0]
        return True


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
    ranges_mm: np.ndarray  # uint16[point_num]
    intensities: np.ndarray  # uint8[point_num]

    # CRC validation
    crc_ok: bool


@dataclass
class L2ImuPacket:
    """Parsed L2 IMU packet (type 0x68).

    Contains the semantic content from an IMU packet.
    """

    timestamp_ns: int
    seq: int
    quaternion: np.ndarray  # float32[4] - [x, y, z, w]
    angular_velocity: np.ndarray  # float32[3] - rad/s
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
    quaternion: np.ndarray  # [x, y, z, w]
    angular_velocity: np.ndarray  # [x, y, z] rad/s
    linear_acceleration: np.ndarray  # [x, y, z] m/s²


def ImuDataCodec():
    """Create a codec for ImuData dataclass.

    Uses DataclassCodec with NumpyArrayCodec for efficient array handling.
    """
    from tinman.codecs import DataclassCodec, IntCodec, NumpyArrayCodec

    return DataclassCodec(
        ImuData,
        {
            "timestamp_ns": IntCodec(),
            "seq": IntCodec(),
            "quaternion": NumpyArrayCodec(),
            "angular_velocity": NumpyArrayCodec(),
            "linear_acceleration": NumpyArrayCodec(),
        },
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
    calib = L2_CALIBRATION
    glitch = AngleGlitchFilter(calib.glitch_tol)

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
                        print(
                            f"⚠️  Packet size mismatch for type {packet_type} (0x{packet_type:02x}): "
                            f"header says {packet_size}, remaining {remaining}"
                        )
                    break

                # Extract this packet
                packet = data[offset : offset + packet_size]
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

                    if calib.drop_angle_glitch and not glitch.ok(parsed.h_angle_step):
                        continue

                    # Extract and transform point cloud
                    point_cloud = _transform_pointcloud(parsed, calib)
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
                    imu_data = _calibrated_imu(parsed_imu, calib)

                    await imu_output.publish(imu_data)
                    imu_count += 1

                    if imu_count == 1:
                        print(
                            f"🔍 First IMU: quat=[{imu_data.quaternion[0]:.3f}, {imu_data.quaternion[1]:.3f}, "
                            f"{imu_data.quaternion[2]:.3f}, {imu_data.quaternion[3]:.3f}] "
                            f"accel=[{imu_data.linear_acceleration[0]:.2f}, {imu_data.linear_acceleration[1]:.2f}, "
                            f"{imu_data.linear_acceleration[2]:.2f}]"
                        )

                else:
                    # Unknown packet type - warn once per type
                    if packet_type not in _warned_packet_types:
                        _warned_packet_types.add(packet_type)
                        print(
                            f"⚠️  Unknown packet type: {packet_type} (0x{packet_type:02x}), size={packet_size}"
                        )

        except ValueError as e:
            decode_errors += 1
            if decode_errors % 10 == 1:
                print(f"⚠️  Decode error: {e}")
            continue

    print(
        f"🔧 L2 decoder stopped: {pointcloud_count} point clouds, {imu_count} IMU, "
        f"{decode_errors} errors, {crc_errors} CRC errors, {glitch.dropped} angle-glitch packets dropped"
    )


def _transform_pointcloud(
    pkt: L2PointCloudPacket, calib: L2Calibration | None = None
) -> PointCloud | None:
    """Transform parsed packet data into a PointCloud (vectorized).

    With `calib`, the range offset and clock scale are applied; without it the packet is
    taken as reported (offline tools that apply their own corrections rely on that).
    """
    calib = calib or L2_RAW
    point_num = len(pkt.ranges_mm)
    if point_num == 0:
        return None

    # Precompute rotation constants
    sin_beta = np.sin(pkt.beta_angle)
    cos_beta = np.cos(pkt.beta_angle)
    sin_xi = np.sin(pkt.xi_angle)
    cos_xi = np.cos(pkt.xi_angle)
    cos_beta_sin_xi = cos_beta * sin_xi
    sin_beta_cos_xi = sin_beta * cos_xi
    sin_beta_sin_xi = sin_beta * sin_xi
    cos_beta_cos_xi = cos_beta * cos_xi

    # Vectorized angle arrays
    idx = np.arange(point_num, dtype=np.float32)
    alpha = pkt.angle_min + pkt.alpha_angle_bias + idx * pkt.angle_increment
    theta = pkt.h_angle_start + pkt.theta_angle_bias + idx * pkt.h_angle_step

    # Vectorized range with masking for invalid points
    raw_r = pkt.ranges_mm.astype(np.float32)
    valid = raw_r >= 1
    r = pkt.range_scale * (raw_r + pkt.range_bias) - calib.range_offset_m

    # Vectorized trig
    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)

    # Vectorized coordinate computation
    A = (-cos_beta_sin_xi + sin_beta_cos_xi * sin_a) * r + pkt.b_axis_dist
    B = cos_a * cos_xi * r
    C = (sin_beta_sin_xi + cos_beta_cos_xi * sin_a) * r

    x_coords = cos_t * A - sin_t * B
    y_coords = sin_t * A + cos_t * B
    z_coords = C + pkt.a_axis_dist

    # Zero out invalid points
    x_coords = np.where(valid, x_coords, 0).astype(np.float32)
    y_coords = np.where(valid, y_coords, 0).astype(np.float32)
    z_coords = np.where(valid, z_coords, 0).astype(np.float32)

    points = np.stack([x_coords, y_coords, z_coords], axis=1)

    # Note: range_scale converts raw values to meters, so points are already in meters
    # ranges_mm is actually in raw units, convert to meters for the output
    return PointCloud(
        timestamp_ns=int(round(pkt.timestamp_ns * calib.clock_scale)),
        seq=pkt.seq,
        points=points,
        intensities=pkt.intensities,
        ranges=raw_r * pkt.range_scale,  # Convert to meters
        angles=theta,
        time_increment=pkt.time_increment,  # seconds between points
    )


def _calibrated_imu(pkt: "L2ImuPacket", calib: L2Calibration | None = None) -> ImuData:
    """IMU sample with the device clock corrected and its axes turned to the lidar's."""
    calib = calib or L2_RAW
    R = calib.imu_rotation()
    # body (IMU axes) -> world becomes body (lidar axes) -> world: q * C^-1
    c = calib.imu_quaternion()
    q = _quaternion_multiply(np.asarray(pkt.quaternion, dtype=np.float64), _quaternion_inverse(c))
    return ImuData(
        timestamp_ns=int(round(pkt.timestamp_ns * calib.clock_scale)),
        seq=pkt.seq,
        quaternion=q.astype(np.asarray(pkt.quaternion).dtype),
        angular_velocity=(R @ np.asarray(pkt.angular_velocity, dtype=np.float64)).astype(
            np.asarray(pkt.angular_velocity).dtype
        ),
        linear_acceleration=(R @ np.asarray(pkt.linear_acceleration, dtype=np.float64)).astype(
            np.asarray(pkt.linear_acceleration).dtype
        ),
    )


def _debug_first_pointcloud(pkt: L2PointCloudPacket, cloud: PointCloud) -> None:
    """Print debug info for first point cloud."""
    print(
        f"🔍 Calibration: a_axis={pkt.a_axis_dist}, b_axis={pkt.b_axis_dist}, "
        f"beta={pkt.beta_angle:.4f}, xi={pkt.xi_angle:.4f}"
    )
    print(
        f"🔍 Geometry: h_start={pkt.h_angle_start:.4f}, h_step={pkt.h_angle_step:.6f}, "
        f"angle_min={pkt.angle_min:.4f}, increment={pkt.angle_increment:.6f}"
    )
    valid = cloud.ranges > 0.001
    if np.any(valid):
        print(
            f"🔍 3D (valid points): X=[{cloud.points[valid, 0].min():.2f}, {cloud.points[valid, 0].max():.2f}] "
            f"Y=[{cloud.points[valid, 1].min():.2f}, {cloud.points[valid, 1].max():.2f}] "
            f"Z=[{cloud.points[valid, 2].min():.2f}, {cloud.points[valid, 2].max():.2f}] m"
        )


def _parse_l2_imu_packet(packet: bytes) -> L2ImuPacket | None:
    """Parse a raw L2 IMU packet.

    Returns:
        L2ImuPacket with parsed data, or None if not an IMU packet.
    """
    if len(packet) < 24:
        raise ValueError(f"Packet too short, got {len(packet)} bytes")

    magic, packet_type, packet_size = struct.unpack_from("<4sII", packet, 0)
    if magic != MAGIC:
        hex_dump = " ".join(f"{b:02x}" for b in packet[:16])
        raise ValueError(f"Bad magic: {magic!r}. First 16 bytes: {hex_dump}")

    if packet_type != IMU_TYPE:
        return None

    if len(packet) != packet_size:
        raise ValueError(f"Packet size mismatch: header says {packet_size}, actual {len(packet)}")

    # DataInfo (16 B at offset 12)
    seq, payload_size, sec, nsec = struct.unpack_from("<IIII", packet, 12)

    # IMU data at offset 28
    # L2 sends quaternion as [w, x, y, z], we convert to [x, y, z, w]
    quat_wxyz = struct.unpack_from("<4f", packet, 28)
    quaternion = (quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0])  # [x, y, z, w]
    angular_velocity = struct.unpack_from("<3f", packet, 44)
    linear_acceleration = struct.unpack_from("<3f", packet, 56)

    # CRC check - covers data only (excludes 12-byte FrameHeader)
    tail_off = packet_size - 12
    (crc32_recv,) = struct.unpack_from("<I", packet, tail_off)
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
        hex_dump = " ".join(f"{b:02x}" for b in packet[:16])
        raise ValueError(f"Bad magic: {magic!r}, expected {MAGIC!r}. First 16 bytes: {hex_dump}")

    # Skip IMU packets (type 0x68)
    if packet_type == IMU_TYPE:
        return None

    if packet_type != POINTCLOUD_TYPE:
        raise ValueError(
            f"Unexpected packet_type: {packet_type:#x} (expected {POINTCLOUD_TYPE:#x})"
        )

    if len(packet) != packet_size:
        raise ValueError(f"Packet size mismatch: header says {packet_size}, actual {len(packet)}")

    # DataInfo (16 B at offset 12)
    seq, payload_size, sec, nsec = struct.unpack_from("<IIII", packet, 12)

    # Skip InsideState (36 B at offset 28) - not needed for semantic content

    # Calibration params (32 B at offset 64)
    (
        a_axis_dist,
        b_axis_dist,
        theta_angle_bias,
        alpha_angle_bias,
        beta_angle,
        xi_angle,
        range_bias,
        range_scale,
    ) = struct.unpack_from("<ffffffff", packet, 64)

    # Scan geometry and timing (32 B at offset 96)
    (
        h_angle_start,
        h_angle_step,
        scan_period,
        range_min,
        range_max,
        angle_min,
        angle_increment,
        time_increment,
    ) = struct.unpack_from("<ffffffff", packet, 96)

    # Point data begins at offset 128
    (point_num,) = struct.unpack_from("<I", packet, 128)
    if point_num > MAX_POINTS:
        raise ValueError(f"point_num {point_num} exceeds max {MAX_POINTS}")

    # Fixed-size arrays of 300, but only use point_num
    ranges = struct.unpack_from("<300H", packet, 132)
    intensities = struct.unpack_from("<300B", packet, 732)

    # CRC check - covers data only (excludes 12-byte FrameHeader)
    tail_off = packet_size - 12
    (crc32_recv,) = struct.unpack_from("<I", packet, tail_off)
    crc_computed = binascii.crc32(packet[12:tail_off]) & 0xFFFFFFFF  # data only
    crc_ok = crc32_recv == crc_computed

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
# Motion Compensation / Deskew
# =============================================================================


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions.

    Args:
        q0: Start quaternion [x, y, z, w]
        q1: End quaternion [x, y, z, w]
        t: Interpolation factor (0 = q0, 1 = q1)

    Returns:
        Interpolated quaternion [x, y, z, w]
    """
    # Normalize inputs (IMU may return slightly non-unit quaternions)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    # Compute dot product
    dot = np.dot(q0, q1)

    # If negative dot, negate one quaternion to take shorter path
    if dot < 0:
        q1 = -q1
        dot = -dot

    # If quaternions are very close, use linear interpolation
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)

    # Compute spherical interpolation
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t

    q2 = q1 - q0 * dot
    q2 = q2 / np.linalg.norm(q2)

    return q0 * np.cos(theta) + q2 * np.sin(theta)


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized spherical linear interpolation.

    Args:
        q0: Start quaternions [N, 4] - [x, y, z, w]
        q1: End quaternions [N, 4] - [x, y, z, w]
        t: Interpolation factors [N] (0 = q0, 1 = q1)

    Returns:
        Interpolated quaternions [N, 4]
    """
    # Normalize inputs
    q0 = q0 / np.linalg.norm(q0, axis=1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=1, keepdims=True)

    # Compute dot products
    dot = np.sum(q0 * q1, axis=1)

    # Flip q1 where dot < 0 to take shorter path
    flip_mask = dot < 0
    q1 = np.where(flip_mask[:, None], -q1, q1)
    dot = np.abs(dot)

    # For very close quaternions, use linear interpolation
    close_mask = dot > 0.9995

    # Spherical interpolation
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t

    # q2 = normalize(q1 - q0 * dot)
    q2 = q1 - q0 * dot[:, None]
    q2_norm = np.linalg.norm(q2, axis=1, keepdims=True)
    # Avoid divide by zero for very close quaternions
    q2_norm = np.where(q2_norm < 1e-10, 1.0, q2_norm)
    q2 = q2 / q2_norm

    result_slerp = q0 * np.cos(theta)[:, None] + q2 * np.sin(theta)[:, None]

    # Linear interpolation for close quaternions
    result_lerp = q0 + t[:, None] * (q1 - q0)
    result_lerp = result_lerp / np.linalg.norm(result_lerp, axis=1, keepdims=True)

    # Choose based on closeness
    result = np.where(close_mask[:, None], result_lerp, result_slerp)
    return result.astype(np.float32)


def _quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 3x3 rotation matrix."""
    x, y, z, w = q

    # Normalize quaternion
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float32,
    )


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )


def _quaternion_inverse(q: np.ndarray) -> np.ndarray:
    """Compute inverse of quaternion [x, y, z, w]."""
    x, y, z, w = q
    norm_sq = x * x + y * y + z * z + w * w
    return np.array([-x / norm_sq, -y / norm_sq, -z / norm_sq, w / norm_sq], dtype=np.float32)


class PointCloudDeskewer:
    """Motion compensation for point clouds using IMU data.

    Buffers IMU data and uses it to correct point cloud distortion
    caused by sensor motion during each scan.

    The deskewing process:
    1. For each point, compute its timestamp within the scan
    2. Interpolate IMU orientation at that timestamp
    3. Compute relative rotation from scan reference time
    4. Apply inverse rotation to "undo" the motion

    Note: This uses a combined node that receives both IMU and point clouds
    to ensure proper synchronization between the two data streams.

    Example:
        deskewer = PointCloudDeskewer()
        graph = Graph.of(l2_decoder, deskewer.deskew)
    """

    def __init__(self, buffer_duration_s: float = 0.1):
        """Initialize deskewer.

        Args:
            buffer_duration_s: How much IMU history to keep (seconds)
        """
        self.buffer_duration_ns = int(buffer_duration_s * 1e9)
        self.imu_buffer: list[ImuData] = []
        self._first_cloud = True
        self._stats_interval = 100
        self._clouds_processed = 0
        self._total_rotation_deg = 0.0
        self._pending_clouds: list[PointCloud] = []

    def _add_imu(self, imu: ImuData) -> None:
        """Add IMU sample to buffer."""
        self.imu_buffer.append(imu)

        # Trim old data (keep more than buffer_duration to handle pending clouds)
        if len(self.imu_buffer) > 1000:  # Hard limit
            cutoff = imu.timestamp_ns - self.buffer_duration_ns * 2
            while self.imu_buffer and self.imu_buffer[0].timestamp_ns < cutoff:
                self.imu_buffer.pop(0)

    def _has_imu_coverage(self, start_ns: int, end_ns: int) -> bool:
        """Check if IMU buffer covers the given time range."""
        if len(self.imu_buffer) < 2:
            return False
        return (
            self.imu_buffer[0].timestamp_ns <= start_ns
            and self.imu_buffer[-1].timestamp_ns >= end_ns
        )

    def _find_imu_orientation(self, timestamp_ns: int) -> np.ndarray | None:
        """Find interpolated IMU orientation at given timestamp.

        Returns:
            Quaternion [x, y, z, w] or None if no data available.
        """
        if len(self.imu_buffer) < 2:
            return None

        # Find bracketing IMU samples
        for i in range(len(self.imu_buffer) - 1):
            t0 = self.imu_buffer[i].timestamp_ns
            t1 = self.imu_buffer[i + 1].timestamp_ns

            if t0 <= timestamp_ns <= t1:
                # Interpolate
                if t1 == t0:
                    return self.imu_buffer[i].quaternion.copy()

                alpha = (timestamp_ns - t0) / (t1 - t0)
                return _slerp(
                    self.imu_buffer[i].quaternion, self.imu_buffer[i + 1].quaternion, alpha
                )

        # Timestamp outside buffer range - return None (don't extrapolate)
        return None

    def _deskew_cloud(self, cloud: PointCloud) -> tuple[PointCloud, float]:
        """Deskew a single point cloud (fully vectorized).

        Returns (deskewed_cloud, max_angle_deg).
        """
        # Get reference orientation at scan start
        ref_quat = self._find_imu_orientation(cloud.timestamp_ns)

        if ref_quat is None:
            return cloud, 0.0

        num_points = len(cloud.points)
        ref_quat_inv = _quaternion_inverse(ref_quat)

        # Compute all point timestamps at once
        point_times_ns = cloud.timestamp_ns + (
            np.arange(num_points) * cloud.time_increment * 1e9
        ).astype(np.int64)

        # Fully vectorized IMU interpolation
        if len(self.imu_buffer) < 2:
            return cloud, 0.0

        imu_times = np.array([imu.timestamp_ns for imu in self.imu_buffer], dtype=np.int64)
        imu_quats = np.array([imu.quaternion for imu in self.imu_buffer], dtype=np.float32)

        # Find insertion indices (where each point_time would go in sorted imu_times)
        indices = np.searchsorted(imu_times, point_times_ns)

        # Clamp indices to valid range for interpolation
        idx_lo = np.clip(indices - 1, 0, len(imu_times) - 2)
        idx_hi = idx_lo + 1

        # Mark invalid points (outside IMU coverage)
        valid_mask = (indices > 0) & (indices < len(imu_times))

        # Get bracketing quaternions and times
        t0 = imu_times[idx_lo]
        t1 = imu_times[idx_hi]
        q0 = imu_quats[idx_lo]
        q1 = imu_quats[idx_hi]

        # Compute interpolation alphas (avoid div by zero)
        dt = (t1 - t0).astype(np.float64)
        dt = np.where(dt == 0, 1.0, dt)
        alpha = ((point_times_ns - t0) / dt).astype(np.float32)
        alpha = np.clip(alpha, 0.0, 1.0)

        # Vectorized slerp for all points at once
        point_quats = _slerp_batch(q0, q1, alpha)

        # For invalid points, use reference quaternion
        point_quats = np.where(valid_mask[:, None], point_quats, ref_quat)

        # Vectorized quaternion multiply: q_rel = point_quat * ref_quat_inv
        # q_rel[i] = _quaternion_multiply(point_quats[i], ref_quat_inv)
        x1, y1, z1, w1 = point_quats.T
        x2, y2, z2, w2 = ref_quat_inv

        q_rel = np.stack(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            axis=1,
        ).astype(np.float32)

        # Compute max angle (vectorized)
        angles = 2 * np.arccos(np.clip(np.abs(q_rel[:, 3]), 0, 1))
        max_angle = np.max(angles[valid_mask]) if np.any(valid_mask) else 0.0

        # Vectorized rotation matrix application
        # For each point, compute R.T @ point where R is from q_rel
        x, y, z, w = q_rel.T
        norm = np.sqrt(x * x + y * y + z * z + w * w)
        x, y, z, w = x / norm, y / norm, z / norm, w / norm

        # Rotation matrix elements (transposed, since we want R.T @ p)
        # R.T = R^-1 for rotation matrices
        r00 = 1 - 2 * y * y - 2 * z * z
        r01 = 2 * x * y + 2 * z * w  # Note: swapped sign for transpose
        r02 = 2 * x * z - 2 * y * w
        r10 = 2 * x * y - 2 * z * w
        r11 = 1 - 2 * x * x - 2 * z * z
        r12 = 2 * y * z + 2 * x * w
        r20 = 2 * x * z + 2 * y * w
        r21 = 2 * y * z - 2 * x * w
        r22 = 1 - 2 * x * x - 2 * y * y

        # Apply rotation to all points
        px, py, pz = cloud.points.T
        deskewed_x = r00 * px + r01 * py + r02 * pz
        deskewed_y = r10 * px + r11 * py + r12 * pz
        deskewed_z = r20 * px + r21 * py + r22 * pz

        deskewed_points = np.stack([deskewed_x, deskewed_y, deskewed_z], axis=1).astype(np.float32)

        deskewed = PointCloud(
            timestamp_ns=cloud.timestamp_ns,
            seq=cloud.seq,
            points=deskewed_points,
            intensities=cloud.intensities,
            ranges=cloud.ranges,
            angles=cloud.angles,
            time_increment=cloud.time_increment,
        )
        return deskewed, np.degrees(max_angle)

    async def buffer_imu(
        self,
        imu_in: Annotated[In[ImuData], "imu"],
    ) -> None:
        """Buffer IMU data for deskewing.

        This node just accumulates IMU samples. Run alongside deskew().
        """
        async for imu in imu_in:
            self._add_imu(imu)

    async def deskew(
        self,
        pcl_in: Annotated[In[PointCloud], "pointclouds"],
        pcl_out: Annotated[Out[PointCloud], "pointclouds_deskewed", PointCloudCodec()],
    ) -> None:
        """Apply motion compensation to point clouds.

        Uses IMU data buffered by buffer_imu(). Both nodes must run together.

        Example:
            deskewer = PointCloudDeskewer()
            graph = Graph.of(l2_decoder, deskewer.buffer_imu, deskewer.deskew, consumer)
        """
        print("🔄 Deskewer started")
        skipped = 0

        async for cloud in pcl_in:
            scan_end = cloud.timestamp_ns + int(
                (len(cloud.points) - 1) * cloud.time_increment * 1e9
            )

            # Check if we have IMU coverage
            if not self._has_imu_coverage(cloud.timestamp_ns, scan_end):
                # No coverage, pass through unchanged
                await pcl_out.publish(cloud)
                skipped += 1
                continue

            # Deskew
            deskewed, max_angle = self._deskew_cloud(cloud)
            await pcl_out.publish(deskewed)

            self._clouds_processed += 1
            self._total_rotation_deg += max_angle

            if self._first_cloud:
                print(
                    f"🔄 First deskew: {len(cloud.points)} pts, "
                    f"max rot {max_angle:.4f}° (skipped {skipped} without IMU)"
                )
                self._first_cloud = False

            if self._clouds_processed % self._stats_interval == 0:
                avg_rot = self._total_rotation_deg / self._clouds_processed
                print(f"🔄 Deskewed {self._clouds_processed} clouds, avg max rot {avg_rot:.4f}°")

        print(f"🔄 Deskewer stopped: {self._clouds_processed} deskewed, {skipped} skipped")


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
                print(
                    f"📊 Accumulated {self.point_count} points, Z range: [{z_min:.3f}, {z_max:.3f}]"
                )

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
        with open(self.output_path, "w") as f:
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


async def l2_decoder_with_deskew(
    input: Annotated[In[UdpPacket], "udp"],
    pcl_output: Annotated[Out[PointCloud], "pointclouds", PointCloudCodec()],
    imu_output: Annotated[Out[ImuData], "imu", ImuDataCodec()],
) -> None:
    """L2 decoder with motion compensation (deskewing).

    This wraps l2_decoder and applies deskewing using IMU data.
    Slower than the basic decoder due to per-point rotation compensation.

    Usage:
        tinman playback examples.l2_decoder:l2_decoder_with_deskew --stats --from lidar-cap
    """
    print("🔧 L2 decoder+deskew started")

    deskewer = PointCloudDeskewer()
    calib = L2_CALIBRATION
    glitch = AngleGlitchFilter(calib.glitch_tol)
    pointcloud_count = 0
    imu_count = 0
    deskewed_count = 0
    decode_errors = 0
    crc_errors = 0

    # Buffer point clouds that need deskewing
    pending_clouds: list[PointCloud] = []

    async def try_deskew_pending():
        """Try to deskew any pending clouds that now have IMU coverage."""
        nonlocal deskewed_count
        still_pending = []
        for cloud in pending_clouds:
            num_pts = len(cloud.points)
            scan_end = cloud.timestamp_ns + int((num_pts - 1) * cloud.time_increment * 1e9)
            if deskewer._has_imu_coverage(cloud.timestamp_ns, scan_end):
                deskewed, _ = deskewer._deskew_cloud(cloud)
                await pcl_output.publish(deskewed)
                deskewed_count += 1
            else:
                still_pending.append(cloud)
        pending_clouds.clear()
        pending_clouds.extend(still_pending)

    async for udp_packet in input:
        try:
            data = udp_packet.data
            offset = 0

            while offset < len(data):
                remaining = len(data) - offset
                if remaining < 24:
                    break

                magic, packet_type, packet_size = struct.unpack_from("<4sII", data, offset)
                if magic != MAGIC:
                    break

                if packet_size > remaining:
                    break

                packet = data[offset : offset + packet_size]
                offset += packet_size

                if packet_type == POINTCLOUD_TYPE:
                    parsed = _parse_l2_packet(packet)
                    if parsed is None:
                        continue

                    if not parsed.crc_ok:
                        crc_errors += 1
                        continue

                    if calib.drop_angle_glitch and not glitch.ok(parsed.h_angle_step):
                        continue

                    cloud = _transform_pointcloud(parsed, calib)
                    if cloud is not None:
                        pending_clouds.append(cloud)
                        pointcloud_count += 1

                elif packet_type == IMU_TYPE:
                    parsed_imu = _parse_l2_imu_packet(packet)
                    if parsed_imu is None:
                        continue

                    if not parsed_imu.crc_ok:
                        crc_errors += 1
                        continue

                    imu_data = _calibrated_imu(parsed_imu, calib)

                    # Feed to deskewer and also output
                    deskewer._add_imu(imu_data)
                    await imu_output.publish(imu_data)
                    imu_count += 1

                    # Try to process pending clouds
                    await try_deskew_pending()

        except ValueError:
            decode_errors += 1
            continue

    # Flush any remaining pending clouds without deskewing
    for cloud in pending_clouds:
        await pcl_output.publish(cloud)

    print(
        f"🔧 L2 decoder+deskew stopped: {pointcloud_count} clouds ({deskewed_count} deskewed), "
        f"{imu_count} IMU, {decode_errors} errors"
    )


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
