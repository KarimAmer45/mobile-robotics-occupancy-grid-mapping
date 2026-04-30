# Occupancy Grid Mapping

Occupancy grid mapping with known robot poses and range measurements. The solution uses log-odds updates, Bresenham ray tracing, and an inverse sensor model to recover a grid map from laser scans.

## Run

```bash
python - <<'PY'
import numpy as np
import mobile_robotics_occupancy_grid_mapping as occupancy_grid_mapping

map_size = 100
map_res = 0.25
prior = 0.5
prob_free = 0.4
prob_occ = 0.85

poses = np.loadtxt("poses.data", delimiter=",")
ranges = np.loadtxt("ranges.data", delimiter=",")
grid = occupancy_grid_mapping.init_gridmap(map_size, map_res) + prior
grid = occupancy_grid_mapping.grid_mapping_with_known_poses(poses, ranges, map_res, grid, prior, prob_free, prob_occ)
print(grid.shape, grid.min(), grid.max())
occupancy_grid_mapping.plot_gridmap(grid)
PY
```

## Result screenshots

![mobile-robotics-occupancy-grid-mapping result screenshot](docs/results/result-screenshot.png)

Occupancy grid recovered from known robot poses and range scans.


## What this demonstrates

- Log-odds occupancy updates with Bresenham ray tracing.
- Inverse sensor modeling from range measurements and known poses.
- A compact mapping pipeline for probabilistic robotics fundamentals.


## Limitations and next steps

- The mapping assumes known poses rather than solving SLAM jointly.
- Sensor parameters are fixed for the included dataset.
- Next steps: add pose uncertainty and compare map quality under different inverse sensor models.

