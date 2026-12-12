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
