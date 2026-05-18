"""
Livox Mid-360 point cloud → 72×6 voxel grid converter.
Confirmed specs from CAD analysis (2026-05-06).
"""

import numpy as np

# [PARAM] voxel grid resolution
H_BINS = 72      # horizontal bins (5° spacing)
V_LAYERS = 6     # vertical layers

# [PARAM] sensor range limits
MAX_RANGE = 40.0  # m (indoor)
MIN_RANGE = 0.5   # m — self-reflection filter (drone arm ~0.85m)

# Vertical layer boundaries (degrees): -7° to +52°, 6 non-uniform layers
V_BOUNDARIES = [-7, -2, 8, 20, 32, 44, 52]


def pointcloud_to_voxel_grid(points_xyz: np.ndarray) -> np.ndarray:
    """
    points_xyz: (N, 3) in drone-relative coordinates (m)
    Returns (432,) normalized distances [0, 1], 1.0 = clear / max range.
    """
    grid = np.ones((V_LAYERS, H_BINS), dtype=np.float32)

    if len(points_xyz) == 0:
        return grid.flatten()

    x = points_xyz[:, 0]
    y = points_xyz[:, 1]
    z = points_xyz[:, 2]

    dist_horiz = np.sqrt(x ** 2 + y ** 2)
    dist_3d = np.sqrt(x ** 2 + y ** 2 + z ** 2)

    azimuth_deg = np.degrees(np.arctan2(y, x)) % 360.0
    elevation_deg = np.degrees(np.arctan2(z, dist_horiz + 1e-8))

    valid = dist_3d > MIN_RANGE

    for i in range(len(points_xyz)):
        if not valid[i]:
            continue

        h_idx = int(azimuth_deg[i] / (360.0 / H_BINS)) % H_BINS

        v_idx = None
        for v in range(V_LAYERS):
            if V_BOUNDARIES[v] <= elevation_deg[i] < V_BOUNDARIES[v + 1]:
                v_idx = v
                break
        if v_idx is None:
            continue

        norm_dist = min(dist_3d[i] / MAX_RANGE, 1.0)
        if norm_dist < grid[v_idx, h_idx]:
            grid[v_idx, h_idx] = norm_dist

    return grid.flatten()  # (432,)
