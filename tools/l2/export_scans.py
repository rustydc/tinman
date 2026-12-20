"""Export a raw L2 capture as sensor-frame points with per-point times, plus the IMU stream.

For offline estimators (e.g. planemap's GTSAM localizer spike): no LIO, no deskewing,
nothing registered. Points are in the lidar frame as the decoder produces them, which is
the body frame tinman's LIO uses (it applies no lidar-IMU extrinsic).

    PYTHONPATH=. uv run python tools/l2/export_scans.py living-moving-cap/udp.blog SCANS.npz

The .npz holds:
    points      float32 (N, 3)  sensor frame, metres; invalid returns dropped
    t           float64 (N,)    point time, seconds since the first packet
    intensities uint8 (N,)
    packet      int32 (N,)      packet index of each point
    imu_t       float64 (M,)    seconds, same time base
    gyro        float64 (M, 3)  rad/s
    acc         float64 (M, 3)  m/s^2
    quat        float64 (M, 3)  device orientation [x, y, z, w]

Horizontal-angle glitch. Now and then (seen only while the unit is being handled) the L2
mis-measures one turn of its slow axis: `com_rotation_period` reads ~33 ms instead of ~229 ms,
`h_angle_step` comes out ~7x too big and `h_angle_start` saw-tooths, for about one revolution
(~54 packets). The few packets before it are referenced to a spurious index pulse and the
revolution after can carry a wrong step too. The motor itself keeps turning, so the returns are
real but their directions are wrong by up to ~50 degrees about the spin axis. Such packets are
recognised by a step more than --glitch-tol off the capture's median.

What the firmware does, worked out from the reported angles: the slow axis has an index and 64
encoder ticks per turn. Between ticks the angle is extrapolated at 2*pi / com_rotation_period and
at each tick it snaps to the tick's angle. The glitch is a spurious index at tick 55: the turn
before it is taken to be 55/64 as long as it was (step 1.16x), and the 9 ticks from there to the
real index are taken for a whole turn (step ~7x) until the next index. So inside a burst the
reported angle is `tick + k * (true - tick)`, in a frame that starts at the spurious index for
the first stretch and at the real one after. `--glitch invert` (the default) undoes exactly
that, following the rotation from the last good packet to choose the tick; it leaves about
0.3 degrees of scatter. `--glitch repair` is the cruder version (start angle interpolated between
the good packets either side, good to a few degrees), `drop` leaves the packets out and `keep`
exports them as reported.
"""

import argparse
import dataclasses
import struct
from pathlib import Path

import numpy as np

import examples.udp_sensor  # noqa: F401  registers UdpPacketCodec
from examples.l2_decoder import (IMU_TYPE, MAGIC, POINTCLOUD_TYPE, _parse_l2_imu_packet,
                                 _parse_l2_packet, _transform_pointcloud)
from tinman.oblog import ObLogReader


TICKS = 64            # encoder ticks per turn of the slow axis
TICK_PHASE = -0.0075  # rad, tick positions relative to the index (measured)

def invert_glitch(start, step, stamp, tol=0.04):
    """Undo the L2's horizontal-angle glitch. Returns (start, step, glitch mask, report)."""
    start = np.asarray(start, np.float64).copy(); step = np.asarray(step, np.float64).copy()
    nominal = float(np.median(step)); glitch = np.abs(step / nominal - 1) > tol
    if not glitch.any():
        return start, step, glitch, []
    delta = 2 * np.pi / TICKS
    wrap = lambda a: np.mod(a + np.pi, 2 * np.pi) - np.pi
    good = np.flatnonzero(~glitch); adj = np.diff(good) == 1
    rate = float(np.median(wrap(np.diff(start[good])[adj]) / np.diff(stamp[good])[adj]))
    edges = np.flatnonzero(np.diff(np.r_[0, glitch.astype(int), 0])).reshape(-1, 2)
    report = []
    for a, b in edges:
        if a == 0 or b >= len(start):
            continue
        k = step[a:b] / nominal
        cuts = np.r_[0, np.flatnonzero(np.abs(np.diff(np.log(k))) > 0.2) + 1, b - a]
        th, tp, res = start[a - 1], stamp[a - 1], []
        for s0, s1 in zip(cuts[:-1], cuts[1:]):
            frame = None if np.median(k[s0:s1]) < 2 else 0.0   # the fast stretch starts at a true index
            for i in range(a + s0, a + s1):
                ki = step[i] / nominal; pred = th + rate * (stamp[i] - tp); best = None
                frames = [frame] if frame is not None else [m * delta for m in range(TICKS)]
                for f0 in frames:
                    pp = pred - f0; j0 = int(np.floor((pp - TICK_PHASE) / delta))
                    for j in range(j0 - 1, j0 + 2):
                        tick = TICK_PHASE + j * delta; f = wrap(start[i] - tick) / ki
                        if -0.05 * delta <= f < 1.05 * delta:
                            c = tick + f + f0
                            if best is None or abs(c - pred) < abs(best[0] - pred):
                                best = (c, f0)
                if best is None:
                    best = (pred, frame)
                if frame is None:
                    frame = best[1]
                else:
                    res.append(best[0] - pred)
                th, tp = best[0], stamp[i]; start[i] = np.mod(th, 2 * np.pi)
        step[a:b] = nominal
        report.append((float(stamp[a]), b - a, float(np.sqrt(np.mean(np.square(res)))) if res else 0.0,
                       float(wrap(start[b] - (th + rate * (stamp[b] - tp))))))
    return start, step, glitch, report


ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path, help="raw udp.blog")
ap.add_argument("out", type=Path, help=".npz to write")
ap.add_argument("--min-range", type=float, default=0.3)
ap.add_argument("--glitch", choices=("invert", "repair", "drop", "keep"), default="invert",
                help="packets with a bad horizontal angle (see above)")
ap.add_argument("--time-scale", type=float, default=0.5, help="scale time_increment within each packet (0.5 if it is in real seconds while stamps run at half speed)")
ap.add_argument("--range-offset", type=float, default=0.0,
                help="metres to subtract from every range (this L2 reads ~0.11 m long: thin structures seen "
                     "from both sides come out too thin, and walls bow with incidence)")
ap.add_argument("--step-scale", type=float, default=1.0, help="diagnostic: scale h_angle_step within each packet")
ap.add_argument("--glitch-tol", type=float, default=0.04, help="relative h_angle_step error that marks a packet")
args = ap.parse_args()

P, T, I, K = [], [], [], []
imu = []
t0 = None
npkt = 0
packets = []
with ObLogReader(args.src) as r:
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
                    t0 = q.timestamp_ns if t0 is None else t0
                    imu.append((q.timestamp_ns, *q.angular_velocity, *q.linear_acceleration,
                                *q.quaternion))
            elif ptype == POINTCLOUD_TYPE:
                p = _parse_l2_packet(pkt)
                if p is None or not p.crc_ok:
                    continue
                if len(p.ranges_mm) == 0:
                    continue
                t0 = p.timestamp_ns if t0 is None else t0
                packets.append(p)

# ---------------------------------------------------------------- horizontal-angle glitch
step = np.array([p.h_angle_step for p in packets])
start = np.array([p.h_angle_start for p in packets], np.float64)
stamp = np.array([p.timestamp_ns for p in packets], np.float64) / 1e9
nominal = float(np.median(step))
glitch = np.abs(step / nominal - 1) > args.glitch_tol
if glitch.any() and args.glitch == "repair":
    good = np.flatnonzero(~glitch)
    adj = np.diff(good) == 1
    wrap = lambda a: np.mod(a + np.pi, 2 * np.pi) - np.pi
    rate = float(np.median(wrap(np.diff(start[good])[adj]) / np.diff(stamp[good])[adj]))  # rad per device second
    un = np.empty(len(good))
    un[0] = start[good[0]]
    for i in range(1, len(good)):  # unwrap the good starts, coasting at the steady rate across the gaps
        pred = un[i - 1] + rate * (stamp[good[i]] - stamp[good[i - 1]])
        un[i] = start[good[i]] + 2 * np.pi * np.round((pred - start[good[i]]) / (2 * np.pi))
    start[glitch] = np.mod(np.interp(stamp[glitch], stamp[good], un), 2 * np.pi)
    packets = [dataclasses.replace(p, h_angle_start=float(start[i]), h_angle_step=nominal) if glitch[i] else p
               for i, p in enumerate(packets)]

report = []
if glitch.any() and args.glitch == "invert":
    s_inv, _, _, report = invert_glitch(start, step, stamp, args.glitch_tol)
    packets = [dataclasses.replace(p, h_angle_start=float(s_inv[i]), h_angle_step=nominal) if glitch[i] else p
               for i, p in enumerate(packets)]

AL, TH = [], []
for i, p in enumerate(packets):
    if glitch[i] and args.glitch == "drop":
        continue
    c = _transform_pointcloud(p if args.step_scale == 1.0 else dataclasses.replace(p, h_angle_step=p.h_angle_step * args.step_scale))
    rng = np.linalg.norm(c.points, axis=1)
    keep = rng >= args.min_range
    if args.range_offset:
        c.points[keep] *= ((rng[keep] - args.range_offset) / rng[keep])[:, None]
    n = len(c.points)
    tt = (c.timestamp_ns - t0) / 1e9 + np.arange(n) * float(c.time_increment) * args.time_scale
    P.append(c.points[keep])
    T.append(tt[keep])
    I.append(np.asarray(c.intensities, np.uint8)[keep])
    K.append(np.full(keep.sum(), i, np.int32))
    AL.append((p.angle_min + p.alpha_angle_bias + np.arange(n) * p.angle_increment)[keep].astype(np.float32))
    TH.append(np.asarray(c.angles, np.float32)[keep])
npkt = len(packets)

imu = np.array(imu, np.float64)
imu[:, 0] = (imu[:, 0] - t0) / 1e9
P, T = np.concatenate(P).astype(np.float32), np.concatenate(T)
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.out, points=P, t=T, intensities=np.concatenate(I), packet=np.concatenate(K),
         alpha=np.concatenate(AL), theta=np.concatenate(TH),  # fast-axis and horizontal beam angles (rad)
         glitched=glitch[np.concatenate(K)], imu_t=imu[:, 0], gyro=imu[:, 1:4], acc=imu[:, 4:7], quat=imu[:, 7:11])
order_ok = bool(np.all(np.diff(T) > -0.05))
runs = int(np.sum(np.diff(np.r_[0, glitch.astype(int)]) == 1))
print(f"horizontal-angle glitch: {int(glitch.sum())} of {npkt} packets ({glitch.mean():.1%}) in {runs} runs -> {args.glitch}"
      + (f"; step-to-step scatter {np.degrees(np.median([r[2] for r in report])):.2f} deg, mismatch at the far end "
         f"{np.degrees(np.sqrt(np.mean([r[3] ** 2 for r in report]))):.2f} deg rms" if report else ""))
print(f"{npkt} packets, {len(P):,} points over {T.max():.1f}s; {len(imu)} IMU samples "
      f"({len(imu) / (imu[-1, 0] - imu[0, 0]):.0f} Hz); |acc| at rest {np.linalg.norm(imu[:200, 4:7], axis=1).mean():.2f}; "
      f"point times monotone(ish): {order_ok}")
