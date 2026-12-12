"""Export a stationary L2 capture as a planemap session.

Re-decodes the raw udp.blog (works even when the pointclouds/imu channels were
written with codecs that no longer load) and writes one combined sensor-frame cloud:
points (N,3) float32, intensities (N,) uint8, gravity (3,) = mean IMU accel.

    PYTHONPATH=. uv run python tools/l2/export_session.py lidar-cap/udp.blog out.npz
"""
import argparse
import struct
from pathlib import Path
import numpy as np
import examples.udp_sensor  # registers UdpPacketCodec
from examples.l2_decoder import MAGIC, POINTCLOUD_TYPE, IMU_TYPE, _parse_l2_packet, _parse_l2_imu_packet, _transform_pointcloud
from tinman.oblog import ObLogReader

ap = argparse.ArgumentParser()
ap.add_argument("udp", type=Path, help="raw udp.blog from a stationary capture")
ap.add_argument("out", type=Path, help="session .npz to write")
args = ap.parse_args()
src, out = args.udp, args.out
pts, inten, accs = [], [], []
n_pkt = crc = 0
with ObLogReader(src) as r:
    for _, u in r:
        data, off = u.data, 0
        while len(data) - off >= 24:
            magic, ptype, size = struct.unpack_from("<4sII", data, off)
            if magic != MAGIC or size > len(data) - off: break
            pkt = data[off:off+size]; off += size
            if ptype == POINTCLOUD_TYPE:
                p = _parse_l2_packet(pkt)
                if p is None: continue
                if not p.crc_ok: crc += 1; continue
                c = _transform_pointcloud(p)
                if c is None: continue
                m = c.ranges > 0.1
                pts.append(c.points[m]); inten.append(c.intensities[m]); n_pkt += 1
            elif ptype == IMU_TYPE:
                q = _parse_l2_imu_packet(pkt)
                if q is not None and q.crc_ok: accs.append(q.linear_acceleration)
P = np.concatenate(pts); I = np.concatenate(inten)
g = np.mean(accs, axis=0) if accs else None
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, points=P, intensities=I, gravity=g)
print(f"{n_pkt} packets, {crc} crc errors, {len(P):,} points, imu={len(accs)}, mean accel={g}")
print("bbox min", P.min(0), "max", P.max(0))
