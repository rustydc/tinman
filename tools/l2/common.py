"""Shared helpers for the L2 tools."""

import numpy as np


def gravity_rotation(g: np.ndarray) -> np.ndarray:
    """Rotation taking the measured specific force (points up) to +z."""
    a = g / np.linalg.norm(g)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s, c = np.linalg.norm(v), a @ z
    if s < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def load_planemap(model_json, points_npz):
    """Read a planemap export (`planemap export MODEL OUT.json --points OUT.npz`).

    Returns (planes by id, function plane_id -> (M,3) supporting points)."""
    import json
    from pathlib import Path

    planes = {p["id"]: p for p in json.loads(Path(model_json).read_text())["planes"]}
    z = np.load(points_npz)
    pts, lab, ids = z["points"], z["plane"], [str(s) for s in z["plane_ids"]]
    index = {pid: k for k, pid in enumerate(ids)}
    return planes, lambda pid: pts[lab == index[pid]]
