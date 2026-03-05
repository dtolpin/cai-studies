from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .gridworld import GridWorldSpec


def _cell_sets(spec: GridWorldSpec):
    red = set(spec.red_cells)
    swamp = set(spec.swamp_cells)
    goal = set(spec.goal_cells)
    return red, swamp, goal


def save_policy_cross_png(
    policy: Sequence[Sequence[Sequence[float]]],
    spec: GridWorldSpec,
    out_path: str | Path,
    occupancy: Sequence[Sequence[float]] | None = None,
    title: str | None = None,
) -> None:
    """
    Save a policy map as a PNG.
    Each cell shows a center cross: ray lengths are proportional to action
    probabilities in order (Right, Up, Left, Down).
    """
    policy_np = np.asarray(policy, dtype=np.float32)
    n_rows, n_cols, n_actions = policy_np.shape
    if n_actions != 4:
        raise ValueError(f"Expected 4 actions (R,U,L,D), got {n_actions}.")

    # Map orientation: bottom-left is (1,1).
    # Vertical flip requires swapping Up/Down ray components as well.
    # Action order is (R, U, L, D), so mirrored order is (R, D, L, U).
    policy_np = np.flipud(policy_np)[..., [0, 3, 2, 1]]
    red_cells, swamp_cells, goal_cells = _cell_sets(spec)
    red_cells = {(n_rows - 1 - r, c) for (r, c) in red_cells}
    swamp_cells = {(n_rows - 1 - r, c) for (r, c) in swamp_cells}
    goal_cells = {(n_rows - 1 - r, c) for (r, c) in goal_cells}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(4.5, n_cols * 1.2), max(4.5, n_rows * 1.2)))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_aspect("equal")

    # Cell backgrounds.
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in goal_cells:
                color = "#f4dd4a"  # yellow
            elif (r, c) in swamp_cells:
                color = "#65b96e"  # green
            elif (r, c) in red_cells:
                color = "#e06767"  # red
            else:
                color = "#d7d7d7"  # gray pavement

            rect = plt.Rectangle((c, r), 1.0, 1.0, facecolor=color, edgecolor="none", zorder=0)
            ax.add_patch(rect)

    # Optional occupancy overlay: darker center means more visits.
    if occupancy is not None:
        occ = np.flipud(np.asarray(occupancy, dtype=np.float32))
        occ_max = float(np.max(occ))
        if occ_max > 0.0:
            margin = 1.0 / 6.0
            for r in range(n_rows):
                for c in range(n_cols):
                    alpha = float(occ[r, c] / occ_max)
                    rect = plt.Rectangle(
                        (c + margin, r + margin),
                        1.0 - 2.0 * margin,
                        1.0 - 2.0 * margin,
                        facecolor=(0.0, 0.0, 0.0, alpha),
                        edgecolor="none",
                        zorder=2,
                    )
                    ax.add_patch(rect)

    # Grid lines.
    for x in range(n_cols + 1):
        ax.plot([x, x], [0, n_rows], color="#222222", linewidth=1.0, zorder=1)
    for y in range(n_rows + 1):
        ax.plot([0, n_cols], [y, y], color="#222222", linewidth=1.0, zorder=1)

    # Start cell border.
    sr, sc = spec.start
    sr = n_rows - 1 - sr
    start_rect = plt.Rectangle((sc, sr), 1.0, 1.0, fill=False, edgecolor="black", linewidth=2.6, zorder=4)
    ax.add_patch(start_rect)

    # Cross rays for policy probabilities: action order is (Right, Up, Left, Down).
    ray_scale = 0.44
    ray_width = 2.2
    center_dot_size = 8
    for r in range(n_rows):
        for c in range(n_cols):
            p_right, p_up, p_left, p_down = policy_np[r, c]
            cx, cy = c + 0.5, r + 0.5

            ax.plot([cx, cx + ray_scale * p_right], [cy, cy], color="white", linewidth=ray_width, zorder=3)
            ax.plot([cx, cx], [cy, cy - ray_scale * p_up], color="white", linewidth=ray_width, zorder=3)
            ax.plot([cx, cx], [cy, cy + ray_scale * p_down], color="white", linewidth=ray_width, zorder=3)
            ax.plot([cx, cx - ray_scale * p_left], [cy, cy], color="white", linewidth=ray_width, zorder=3)
            ax.plot(cx, cy, marker="o", color="white", markersize=center_dot_size * 0.5, zorder=3)

    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
