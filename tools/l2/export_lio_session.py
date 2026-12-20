"""Export a LIO-registered capture as a planemap session (moving capture).

Each LIO scan gives points in the LIO world frame plus the sensor origin for that scan;
the session keeps that origin per point, so planemap can orient normals and trace rays
from where each point was actually measured. The LIO world frame is gravity-aligned (z up).

The source is either a raw udp.blog (LIO runs inline, scan by scan: much faster than
tinman playback, whose LIO node republishes the whole map at 10 Hz of log time), or a
log dir holding world_points.blog from a tinman.lio.node:lio_node run.

    PYTHONPATH=. uv run python tools/l2/export_lio_session.py barn-cap/udp.blog SESSION.npz
"""

import argparse
from pathlib import Path

import numpy as np

import struct
import time

import examples.udp_sensor  # noqa: F401  registers UdpPacketCodec
import tinman.lio.node  # noqa: F401  registers the WorldPoints codec
from examples.l2_decoder import (IMU_TYPE, L2_CALIBRATION, L2_RAW, MAGIC, POINTCLOUD_TYPE,
                                 AngleGlitchFilter, _calibrated_imu, _parse_l2_imu_packet,
                                 _parse_l2_packet, _transform_pointcloud)
from tinman.lio.node import LioProcessor
from tinman.oblog import ObLogReader

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path, help="raw udp.blog, or a log dir with world_points.blog")
ap.add_argument("out", type=Path, help="session .npz to write")
ap.add_argument("--max-residual", type=float, default=None,
                help="drop points whose LIO point-to-plane residual exceeds this (m)")
ap.add_argument("--skip", type=int, default=0, help="drop the first N scans (LIO settling)")
ap.add_argument("--raw", action="store_true",
                help="take the packets as the device reports them (no clock, range, IMU-axis or glitch correction)")
ap.add_argument("--poses", type=Path, default=None,
                help="also write the LIO pose after every scan: t (s since the first packet), x, y, z, qx, qy, qz, qw")
args = ap.parse_args()



POSES: list = []


def from_udp(path: Path):
    """Decode L2 packets in arrival order and run LIO on them; yield WorldPoints."""
    lio = LioProcessor()
    t0, scans = time.time(), 0
    calib = L2_RAW if args.raw else L2_CALIBRATION
    glitch = AngleGlitchFilter(calib.glitch_tol)
    first_ns = None
    with ObLogReader(path) as r:
        for _, u in r:
            data, off = u.data, 0
            while len(data) - off >= 24:
                magic, ptype, size = struct.unpack_from("<4sII", data, off)
                if magic != MAGIC or size > len(data) - off:
                    break
                pkt = data[off:off + size]
                off += size
                if ptype == IMU_TYPE:
                    q = _parse_l2_imu_packet(pkt)
                    if q is not None and q.crc_ok:
                        imu = _calibrated_imu(q, calib)
                        first_ns = imu.timestamp_ns if first_ns is None else first_ns
                        lio.process_imu(imu)
                elif ptype == POINTCLOUD_TYPE:
                    p = _parse_l2_packet(pkt)
                    if p is None or not p.crc_ok:
                        continue
                    if calib.drop_angle_glitch and not glitch.ok(p.h_angle_step):
                        continue
                    c = _transform_pointcloud(p, calib)
                    if c is None:
                        continue
                    first_ns = c.timestamp_ns if first_ns is None else first_ns
                    _, w = lio.process_pointcloud(c)
                    scans += 1
                    if lio.eskf.initialized:
                        st = lio.eskf.state
                        POSES.append([(c.timestamp_ns - first_ns) / 1e9, *st.position, *st.orientation])
                    if scans % 2000 == 0:
                        print(f"  {scans} scans, {time.time() - t0:.0f}s", flush=True)
                    if w is not None:
                        yield w
    if glitch.dropped:
        print(f"  {glitch.dropped} angle-glitch packets dropped")


def from_log(path: Path):
    with ObLogReader(path / "world_points.blog") as r:
        for _, w in r:
            yield w


pts, org, inten = [], [], []
n = 0
for w in (from_udp(args.src) if args.src.is_file() else from_log(args.src)):
    n += 1
    if n <= args.skip:
        continue
    p = np.asarray(w.points, np.float32)
    keep = np.ones(len(p), bool)
    if args.max_residual is not None and w.residuals is not None:
        keep &= np.abs(np.asarray(w.residuals)) <= args.max_residual
    p = p[keep]
    pts.append(p)
    org.append(np.broadcast_to(np.asarray(w.origin, np.float32), p.shape))
    inten.append(np.asarray(w.intensities, np.uint8)[keep] if w.intensities is not None
                 else np.zeros(len(p), np.uint8))
P, O, I = np.concatenate(pts), np.concatenate(org), np.concatenate(inten)
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, points=P, intensities=I, origins=O,
                    gravity=np.array([0.0, 0.0, 9.81]))  # LIO world frame: z up
print(f"{n} scans, {len(P):,} points; sensor moved within bbox {O.min(0).round(2)}..{O.max(0).round(2)}")
print("points bbox", P.min(0).round(2), P.max(0).round(2))
if args.poses is not None and POSES:
    np.savetxt(args.poses, np.array(POSES), delimiter=",", fmt="%.7f")
    print(f"{len(POSES)} poses -> {args.poses}")
