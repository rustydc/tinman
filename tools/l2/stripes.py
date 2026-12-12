"""Diagnose L2 stripe misalignment: per-point residuals to fitted planes, grouped by
scan attributes (fast-axis sweep direction, packet, angles, range, time).

Needs a session exported by export_session.py and planemap's extract output for it:
    PYTHONPATH=. uv run --with scipy python tools/l2/stripes.py lidar-cap/udp.blog \\
        SESSION.npz PLANEMAP_OUT_DIR [plane ids...]
"""
import argparse
import json
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import examples.udp_sensor  # noqa: F401
from examples.l2_decoder import MAGIC, POINTCLOUD_TYPE, _parse_l2_packet, _transform_pointcloud
from tinman.oblog import ObLogReader
sys.path.insert(0, str(Path(__file__).parent))
from common import gravity_rotation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("udp", type=Path)
ap.add_argument("session", type=Path)
ap.add_argument("planes_dir", type=Path)
ap.add_argument("plane_ids", nargs="*", type=int)
args = ap.parse_args()
rows = []
with ObLogReader(args.udp) as r:
    pk = 0
    for _, u in r:
        d, o = u.data, 0
        while len(d) - o >= 24:
            m, t, s = struct.unpack_from("<4sII", d, o)
            if m != MAGIC or s > len(d) - o: break
            p = d[o:o + s]; o += s
            if t != POINTCLOUD_TYPE: continue
            pp = _parse_l2_packet(p)
            if not pp or not pp.crc_ok: continue
            c = _transform_pointcloud(pp)
            if c is None: continue
            n = len(c.points)
            idx = np.arange(n)
            alpha = pp.angle_min + pp.alpha_angle_bias + idx * pp.angle_increment
            rows.append(np.column_stack([c.points, c.ranges, alpha, c.angles,
                                         np.full(n, pk), idx, np.full(n, np.sign(pp.angle_increment)),
                                         np.full(n, (pp.timestamp_ns) / 1e9)]))
            pk += 1
A = np.concatenate(rows)
A = A[A[:, 3] > 0.3]
xyz, rng, alpha, theta, pkt, idx, sgn, ts = A[:, :3], A[:, 3], A[:, 4], A[:, 5], A[:, 6], A[:, 7], A[:, 8], A[:, 9]
g = np.load(args.session)["gravity"]
X = xyz @ gravity_rotation(np.asarray(g, float)).T
print(f"{len(X):,} points, {int(pkt.max())+1} packets; angle_increment signs:", np.unique(sgn, return_counts=True))
print("points/packet", np.median(np.bincount(pkt.astype(int))), " alpha range deg",
      np.degrees([alpha.min(), alpha.max()]).round(1), " theta range deg", np.degrees([theta.min(), theta.max()]).round(1))

J = {p["id"]: p for p in json.loads((args.planes_dir / "planes.json").read_text())["planes"]}
L = np.load(args.planes_dir / "labelled.npz")
ids = args.plane_ids or [p["id"] for p in sorted(J.values(), key=lambda p: -p["area_m2"])[:3]]
for pid in ids:
    P = J[pid]; nrm, dd = np.array(P["normal"]), P["d"]
    tree = cKDTree(L["points"][L["plane"] == pid])
    near = (np.abs(X @ nrm - dd) < 0.08) & (tree.query(X, distance_upper_bound=0.05)[0] < 0.05)
    res = X[near] @ nrm - dd
    print(f"\nplane {pid} ({P['kind']}, {P['area_m2']} m2): {near.sum():,} raw pts, residual std {res.std()*1000:.1f} mm")
    # Per-packet mean offset: a packet is one fast-axis line. Do adjacent lines disagree?
    pk_ = pkt[near].astype(int)
    ids, inv = np.unique(pk_, return_inverse=True)
    cnt = np.bincount(inv); mean = np.bincount(inv, res) / cnt
    ok = cnt >= 20
    print(f"  per-line mean offset: std {mean[ok].std()*1000:.1f} mm over {ok.sum()} lines "
          f"(vs {res.std()*1000/np.sqrt(np.median(cnt[ok])):.1f} mm expected from noise)")
    even = ids % 2 == 0
    print(f"  even vs odd packets: {mean[ok & even].mean()*1000:+.1f} / {mean[ok & ~even].mean()*1000:+.1f} mm")
    # fast-axis direction: alpha increasing or decreasing with time within packet?
    al = alpha[near]
    for lo, hi in [(-90, -30), (-30, 30), (30, 90), (90, 150), (150, 200)]:
        msk = (np.degrees(al) >= lo) & (np.degrees(al) < hi)
        if msk.sum() > 200:
            print(f"  alpha {lo:>4}..{hi:<4} deg: mean {res[msk].mean()*1000:+6.1f} mm  n={msk.sum()}")
    r_ = rng[near]
    for lo, hi in [(0, 2), (2, 3), (3, 4), (4, 6), (6, 12)]:
        msk = (r_ >= lo) & (r_ < hi)
        if msk.sum() > 200:
            print(f"  range {lo}-{hi} m: mean {res[msk].mean()*1000:+6.1f} mm, std {res[msk].std()*1000:.1f}  n={msk.sum()}")
    # time drift
    t_ = ts[near] - ts.min()
    for lo in range(0, 18, 4):
        msk = (t_ >= lo) & (t_ < lo + 4)
        if msk.sum() > 200:
            print(f"  t {lo:>2}-{lo+4:<2}s: mean {res[msk].mean()*1000:+6.1f} mm")
