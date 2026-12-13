"""Self-calibrate the Unitree L2's intrinsic geometry against extracted planes.

The packet carries calibration constants (alpha/beta/xi angles, axis offsets, range
bias). Small errors in them make the two passes of each fast-axis sweep (alpha near
0 and near 180 deg) disagree on a surface. With the sensor stationary, every point on
a physical plane must lie on one plane, so we solve for corrections that minimise
point-to-plane residuals, re-fitting each plane (PCA) inside the objective.

Observable here: alpha bias, alpha increment scale, beta, xi, b-axis offset, range
bias. Not observable from planes alone (gauge freedoms): theta bias (global yaw),
a-axis offset (global z shift) and, approximately, range scale (global scale).

Needs a session exported by export_session.py and planemap's extract output for it:
    PYTHONPATH=. uv run --with scipy python tools/l2/calib.py lidar-cap/udp.blog \\
        SESSION.npz PLANEMAP_OUT_DIR OUT_DIR [--free d_alpha_bias,d_beta,...]
Writes OUT_DIR/calib.json and OUT_DIR/session_cal.npz (corrected session).

Status (2026-12): fits only shave ~1 mm RMS / ~3 mm of the up-down pass gap and
give implausible values; not applied. See README.md.
"""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import examples.udp_sensor  # noqa: F401  (registers UdpPacketCodec)
from examples.l2_decoder import MAGIC, POINTCLOUD_TYPE, _parse_l2_packet
from tinman.oblog import ObLogReader

sys.path.insert(0, str(Path(__file__).parent))
from common import gravity_rotation, load_planemap  # noqa: E402

MIN_AREA = 0.8  # m^2, planes used for calibration
PER_PLANE = 4000  # points sampled per plane
ASSOC = 0.05  # m, point-to-plane distance for association
PARAMS = ["d_alpha_bias", "alpha_inc_scale", "d_beta", "d_xi", "d_b_axis", "d_range_bias_m"]
X_SCALE = np.array([1e-3, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3])


@dataclass
class Raw:
    raw_r: np.ndarray  # raw range units
    idx: np.ndarray  # point index within packet
    h0: np.ndarray  # packet h_angle_start, per point
    hstep: np.ndarray  # packet h_angle_step, per point
    pkt: np.ndarray
    intens: np.ndarray
    cal: dict  # constant calibration fields


def load_raw(path: Path) -> Raw:
    cols = {k: [] for k in ["raw_r", "idx", "h0", "hstep", "pkt", "intens"]}
    cal = None
    pk = 0
    with ObLogReader(path) as r:
        for _, u in r:
            d, o = u.data, 0
            while len(d) - o >= 24:
                m, t, s = struct.unpack_from("<4sII", d, o)
                if m != MAGIC or s > len(d) - o:
                    break
                p = d[o:o + s]
                o += s
                if t != POINTCLOUD_TYPE:
                    continue
                pp = _parse_l2_packet(p)
                if not pp or not pp.crc_ok:
                    continue
                if cal is None:
                    cal = {f: float(getattr(pp, f)) for f in [
                        "a_axis_dist", "b_axis_dist", "theta_angle_bias", "alpha_angle_bias",
                        "beta_angle", "xi_angle", "range_bias", "range_scale",
                        "angle_min", "angle_increment"]}
                n = len(pp.ranges_mm)
                cols["raw_r"].append(pp.ranges_mm.astype(np.float64))
                cols["idx"].append(np.arange(n, dtype=np.float64))
                cols["h0"].append(np.full(n, pp.h_angle_start))
                cols["hstep"].append(np.full(n, pp.h_angle_step))
                cols["pkt"].append(np.full(n, pk))
                cols["intens"].append(pp.intensities)
                pk += 1
    return Raw(**{k: np.concatenate(v) for k, v in cols.items()}, cal=cal)


def transform(raw: Raw, x: np.ndarray, sel=slice(None)) -> np.ndarray:
    """Same model as examples.l2_decoder._transform_pointcloud, plus corrections x."""
    c = raw.cal
    d_ab, inc_s, d_beta, d_xi, d_b, d_rb = x
    beta, xi = c["beta_angle"] + d_beta, c["xi_angle"] + d_xi
    idx = raw.idx[sel]
    alpha = c["angle_min"] + c["alpha_angle_bias"] + d_ab + idx * c["angle_increment"] * (1 + inc_s)
    theta = raw.h0[sel] + c["theta_angle_bias"] + idx * raw.hstep[sel]
    r = c["range_scale"] * (raw.raw_r[sel] + c["range_bias"]) + d_rb
    sb, cb, sx, cx = np.sin(beta), np.cos(beta), np.sin(xi), np.cos(xi)
    sa, ca, st, ct = np.sin(alpha), np.cos(alpha), np.sin(theta), np.cos(theta)
    A = (-cb * sx + sb * cx * sa) * r + c["b_axis_dist"] + d_b
    B = ca * cx * r
    C = (sb * sx + cb * cx * sa) * r
    return np.stack([ct * A - st * B, st * A + ct * B, C + c["a_axis_dist"]], 1)


def plane_residuals(X: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = []
    for g in groups:
        q = X[g]
        c = q.mean(0)
        _, v = np.linalg.eigh((q - c).T @ (q - c))
        out.append((q - c) @ v[:, 0])
    return np.concatenate(out)


def associate(raw: Raw, x, R, valid, planes, plane_points, rng):
    """Raw point indices for each calibration plane, by distance to the plane and to
    that plane's labelled (downsampled) points."""
    X = transform(raw, x) @ R.T
    groups, ids = [], []
    for p in planes:
        n, d = np.array(p["normal"]), p["d"]
        tree = cKDTree(plane_points(p["id"]))
        cand = np.where(valid & (np.abs(X @ n - d) < ASSOC))[0]
        cand = cand[tree.query(X[cand], distance_upper_bound=0.05)[0] < 0.05]
        if len(cand) < 200:
            continue
        groups.append(rng.choice(cand, min(PER_PLANE, len(cand)), replace=False))
        ids.append(p["id"])
    return groups, ids


def pass_gap(raw: Raw, x, R, group: np.ndarray) -> float:
    """Mean offset between the up pass (alpha < 90 deg) and down pass of one plane."""
    X = transform(raw, x, group) @ R.T
    c = X.mean(0)
    _, v = np.linalg.eigh((X - c).T @ (X - c))
    res = (X - c) @ v[:, 0]
    alpha = raw.cal["angle_min"] + raw.cal["alpha_angle_bias"] + raw.idx[group] * raw.cal["angle_increment"]
    up = alpha < np.pi / 2
    if up.sum() < 50 or (~up).sum() < 50:
        return float("nan")
    return abs(res[up].mean() - res[~up].mean())


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("udp", type=Path)
    ap.add_argument("session", type=Path)
    ap.add_argument("model_json", type=Path)
    ap.add_argument("points_npz", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--free", default=",".join(PARAMS), help="comma-separated parameters to fit")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    raw = load_raw(args.udp)
    g = np.load(args.session)["gravity"]
    R = gravity_rotation(np.asarray(g, float))
    x0 = np.zeros(len(PARAMS))
    r0 = raw.cal["range_scale"] * (raw.raw_r + raw.cal["range_bias"])
    valid = (raw.raw_r >= 1) & (r0 > 0.3) & (r0 < 12)

    all_planes, plane_points = load_planemap(args.model_json, args.points_npz)
    planes = sorted((p for p in all_planes.values() if p["area_m2"] >= MIN_AREA),
                    key=lambda p: -p["area_m2"])
    groups, ids = associate(raw, x0, R, valid, planes, plane_points, rng)
    train = [i for i in range(len(groups)) if i % 2 == 0]
    test = [i for i in range(len(groups)) if i % 2 == 1]
    print(f"{len(groups)} planes ({sum(len(g) for g in groups):,} pts): "
          f"train {[ids[i] for i in train]}, test {[ids[i] for i in test]}")

    def report(x, label):
        rows = []
        for i, gi in enumerate(groups):
            res = plane_residuals(transform(raw, x, gi) @ R.T, [np.arange(len(gi))])
            rows.append((ids[i], "train" if i in train else "test", res.std() * 1000,
                         pass_gap(raw, x, R, gi) * 1000))
        tr = [r[2] for r in rows if r[1] == "train"]
        te = [r[2] for r in rows if r[1] == "test"]
        gaps = [r[3] for r in rows if not np.isnan(r[3])]
        print(f"{label}: rms train {np.mean(tr):.1f} mm, test {np.mean(te):.1f} mm; "
              f"up/down pass gap median {np.median(gaps):.1f} mm")
        return rows

    before = report(x0, "before")

    free = [PARAMS.index(p) for p in args.free.split(",")]
    print("free parameters:", [PARAMS[i] for i in free])

    def full(xf):
        x_ = np.zeros(len(PARAMS))
        x_[free] = xf
        return x_

    def fun(xf, which):
        x = full(xf)
        sel = [groups[i] for i in which]
        allg = np.concatenate(sel)
        X = transform(raw, x, allg) @ R.T
        offs = np.cumsum([0] + [len(s) for s in sel])
        return plane_residuals(X, [np.arange(offs[k], offs[k + 1]) for k in range(len(sel))])

    x = x0
    for it in range(2):  # fit, re-associate with the new geometry, fit again
        sol = least_squares(fun, x[free], args=(train,), x_scale=X_SCALE[free], loss="soft_l1", f_scale=0.03)
        x = full(sol.x)
        print(f"iteration {it+1}: " + ", ".join(f"{k}={v:+.5f}" for k, v in zip(PARAMS, x)))
        if it == 0:
            groups_new, ids_new = associate(raw, x, R, valid, planes, plane_points, rng)
            if ids_new == ids:
                groups = groups_new
    after = report(x, "after ")

    print(f"\n{'plane':>12} {'set':5} {'rms before':>10} {'after':>6} {'gap before':>10} {'after':>6}")
    for b, a in zip(before, after):
        print(f"{b[0]:>12} {b[1]:5} {b[2]:>10.1f} {a[2]:>6.1f} {b[3]:>10.1f} {a[3]:>6.1f}")

    deg = {"d_alpha_bias": np.degrees(x[0]), "d_beta": np.degrees(x[2]), "d_xi": np.degrees(x[3])}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "calib.json").write_text(json.dumps(dict(
        params=dict(zip(PARAMS, x.tolist())), degrees=deg, base=raw.cal,
        note="corrections added to the packet calibration; see calib.py transform()"), indent=1))
    Xc = transform(raw, x)[valid]
    np.savez_compressed(args.out_dir / "session_cal.npz", points=Xc.astype(np.float32),
                        intensities=raw.intens[valid], gravity=g)
    print("\nangles (deg): " + ", ".join(f"{k}={v:+.4f}" for k, v in deg.items()))
    print(f"wrote {args.out_dir/'calib.json'}, {args.out_dir/'session_cal.npz'}")


if __name__ == "__main__":
    main()
