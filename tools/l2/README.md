# Unitree L2 tools

Tools for getting L2 captures out of tinman logs and checking the sensor's geometry.
The plane model these feed lives in the separate `planemap` repo.

```bash
# 1. Export a stationary capture as a planemap session (points, intensities, gravity)
PYTHONPATH=. uv run python tools/l2/export_session.py lidar-cap/udp.blog ../planemap/data/living-room.npz

# 2. In planemap: import it into a model, then export planes + labelled points
(cd ../planemap && uv run planemap import out/living-room.db data/living-room.npz \
    && uv run planemap export out/living-room.db out/living-room.json --points out/living-room-points.npz)

# 3. Diagnose scan-line misalignment against those planes
PYTHONPATH=. uv run --with scipy python tools/l2/stripes.py lidar-cap/udp.blog \
    ../planemap/data/living-room.npz ../planemap/out/living-room.json ../planemap/out/living-room-points.npz

# 4. Fit calibration corrections (parked, see below)
PYTHONPATH=. uv run --with scipy python tools/l2/calib.py lidar-cap/udp.blog \
    ../planemap/data/living-room.npz ../planemap/out/living-room.json \
    ../planemap/out/living-room-points.npz out/l2-calib --free d_alpha_bias
```

`export_session.py` decodes the raw `udp.blog` again rather than reading `pointclouds.blog`.
Older captures such as `lidar-cap` were written with pickled codec classes that no longer load.

## Stripe misalignment (parked, 2026-12)

Each L2 packet is one fast-axis sweep, with α running from about −5° to 187°. So a surface is hit twice: on the up pass (α ≈ 0°) and the down pass (α ≈ 180°).

On `lidar-cap` (living room, stationary):
- **Size:** the two passes disagree by a median of about 9 mm on walls. Whole scan lines sit 9–14 mm off their plane, against 3–5 mm expected from noise.
- **Not motion:** the IMU shows under 0.04° of rotation over the whole capture.
- **Not the decoder:** `_transform_pointcloud` matches `parseFromPacketPointCloud3D` in the vendor SDK.
- **Not encoder jitter:** per-packet head-angle jitter doesn't correlate with the line offsets.

`calib.py` fits corrections to the packet calibration (α bias and increment, β, ξ, b-axis offset, range bias), validated on held-out planes. It cuts the gap only to about 6–7 mm and held-out RMS by about 1 mm, and the fitted values are implausible: β and ξ go to zero, the b-axis offset flips sign, and with range bias free it adds −15 cm. None of it has been applied.

Next step if this matters: capture a large plain wall at 1–3 m with the sensor on something solid. That would separate range error that depends on intensity or incidence angle from surface clutter.
