"""The L2 decoder's calibration: clock, range offset, IMU axes, angle-glitch drop."""

import numpy as np

from examples.l2_decoder import (
    L2_CALIBRATION,
    AngleGlitchFilter,
    L2Calibration,
    L2ImuPacket,
    L2PointCloudPacket,
    _calibrated_imu,
    _quaternion_to_rotation_matrix,
    _transform_pointcloud,
)


def packet(**kw) -> L2PointCloudPacket:
    base = dict(
        timestamp_ns=1_000_000_000, seq=1, a_axis_dist=0.0, b_axis_dist=0.0,
        theta_angle_bias=0.0, alpha_angle_bias=0.0, beta_angle=0.0, xi_angle=0.0,
        range_bias=0.0, range_scale=0.001, h_angle_start=0.3, h_angle_step=0.0058,
        angle_min=-0.5, angle_increment=0.01, time_increment=7.7e-6,
        ranges_mm=np.array([2000, 3000, 0, 5000], dtype=np.uint16),
        intensities=np.array([10, 20, 0, 40], dtype=np.uint8), crc_ok=True,
    )
    return L2PointCloudPacket(**{**base, **kw})


def test_uncalibrated_transform_is_what_the_device_reports():
    c = _transform_pointcloud(packet())
    assert c.timestamp_ns == 1_000_000_000
    np.testing.assert_allclose(np.linalg.norm(c.points, axis=1), [2.0, 3.0, 0.0, 5.0], atol=1e-5)


def test_calibration_shortens_ranges_and_doubles_the_clock():
    c = _transform_pointcloud(packet(), L2_CALIBRATION)
    off = L2_CALIBRATION.range_offset_m
    np.testing.assert_allclose(np.linalg.norm(c.points, axis=1), [2.0 - off, 3.0 - off, 0.0, 5.0 - off], atol=1e-5)
    assert c.timestamp_ns == 2_000_000_000
    assert c.time_increment == 7.7e-6  # already real seconds


def test_calibrated_points_keep_their_direction():
    raw = _transform_pointcloud(packet()).points
    cal = _transform_pointcloud(packet(), L2_CALIBRATION).points
    for a, b in zip(raw[[0, 1, 3]], cal[[0, 1, 3]]):
        np.testing.assert_allclose(a / np.linalg.norm(a), b / np.linalg.norm(b), atol=1e-5)


def test_imu_is_turned_into_lidar_axes():
    calib = L2Calibration(imu_to_lidar_deg=(0.0, 0.0, 90.0))
    pkt = L2ImuPacket(timestamp_ns=500, seq=3, quaternion=np.array([0, 0, 0, 1], np.float32),
                      angular_velocity=np.array([1, 0, 0], np.float32),
                      linear_acceleration=np.array([0, 2, 9.8], np.float32), crc_ok=True)
    imu = _calibrated_imu(pkt, calib)
    assert imu.timestamp_ns == 1000
    np.testing.assert_allclose(imu.angular_velocity, [0, 1, 0], atol=1e-6)      # IMU x is lidar y
    np.testing.assert_allclose(imu.linear_acceleration, [-2, 0, 9.8], atol=1e-5)
    # the quaternion still takes a body vector to the same world vector: R_new @ (C v) == R_old @ v
    v = np.array([0.3, -0.2, 0.9])
    np.testing.assert_allclose(_quaternion_to_rotation_matrix(imu.quaternion) @ (calib.imu_rotation() @ v), v, atol=1e-5)


def test_imu_rotation_matrix_and_quaternion_agree():
    np.testing.assert_allclose(_quaternion_to_rotation_matrix(L2_CALIBRATION.imu_quaternion()),
                               L2_CALIBRATION.imu_rotation(), atol=1e-6)


def test_uncalibrated_imu_is_unchanged():
    pkt = L2ImuPacket(timestamp_ns=500, seq=3, quaternion=np.array([0.1, 0.2, 0.3, 0.927], np.float32),
                      angular_velocity=np.array([1, 2, 3], np.float32),
                      linear_acceleration=np.array([4, 5, 6], np.float32), crc_ok=True)
    imu = _calibrated_imu(pkt)
    assert imu.timestamp_ns == 500
    np.testing.assert_allclose(imu.quaternion, pkt.quaternion, atol=1e-6)
    np.testing.assert_allclose(imu.angular_velocity, pkt.angular_velocity)


def test_glitch_filter_drops_a_burst_and_recovers():
    f = AngleGlitchFilter(tol=0.04)
    assert all(f.ok(0.0058 * (1 + 0.005 * (i % 3 - 1))) for i in range(100))
    assert not any(f.ok(0.0058 * 7) for _ in range(54))   # the burst
    assert not f.ok(0.0058 * 1.16)                          # the stretched turn before it
    assert all(f.ok(0.0058) for _ in range(50))
    assert f.dropped == 55


def test_glitch_filter_follows_a_real_change_of_motor_speed():
    f = AngleGlitchFilter(tol=0.04)
    assert all(f.ok(0.0058 * 0.96) for _ in range(300))
    results = [f.ok(0.0058 * 1.012) for _ in range(300)]   # the motor speeds up by 5%
    assert sum(not r for r in results) < 45 and all(results[45:])
