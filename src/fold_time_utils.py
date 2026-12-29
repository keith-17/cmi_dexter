"""Colourful fold-runtime distribution visualisation for multibranch searches.

The graph deliberately uses plain-English speed zones and the actual fold
counts in each zone. It does not fit a textbook normal curve: a per-fold
time budget truncates the right-hand tail, so normal-distribution bands and
percentages would misstate what the folds actually did.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ZONE_DEFINITIONS = (
    ("Fast", 0.0, 10.0 / 15.0, "#4DB6AC"),
    ("Moderate", 10.0 / 15.0, 13.0 / 15.0, "#64B5F6"),
    ("Near cap", 13.0 / 15.0, 1.0, "#FFB74D"),
    ("Over cap", 1.0, 16.0 / 15.0, "#E57373"),
)


def finite_fold_times(fold_times_minutes: Sequence[float]) -> np.ndarray:
    """Return only finite fold times, as a float array."""
    times = np.asarray(list(fold_times_minutes), dtype=float)
    return times[np.isfinite(times)]


def fold_time_zones(
    fold_times_minutes: Sequence[float],
    budget_minutes: float = 15.0,
) -> List[Dict[str, object]]:
    """Count actual folds in each plain-English speed zone.

    Zone edges scale with the budget, so the default 15-minute budget gives
    Fast 0-10, Moderate 10-13, Near cap 13-15 and Over cap 15-16 minutes.
    Non-finite times (for example folds restored from an old checkpoint,
    where per-fold times were never recorded) are ignored.
    """
    times = finite_fold_times(fold_times_minutes)
    zones: List[Dict[str, object]] = []
    for label, start_fraction, end_fraction, colour in ZONE_DEFINITIONS:
        start = start_fraction * float(budget_minutes)
        end = end_fraction * float(budget_minutes)
        if label == "Over cap":
            count = int(np.sum(times >= start))
        else:
            count = int(np.sum((times >= start) & (times < end)))
        percent = (100.0 * count / len(times)) if len(times) else 0.0
        zones.append(
            {
                "label": label,
                "start_minutes": float(start),
                "end_minutes": float(end),
                "colour": colour,
                "count": count,
                "percent": float(percent),
            }
        )
    return zones


def smoothed_density_curve(
    fold_times_minutes: np.ndarray,
    x_values: np.ndarray,
    bandwidth_minutes: float = 0.9,
    peak_height: float = 4.2,
) -> np.ndarray:
    """Gaussian kernel density of the actual folds, scaled for display."""
    if len(fold_times_minutes) == 0:
        return np.zeros_like(x_values, dtype=float)
    scaled = (x_values[:, None] - fold_times_minutes[None, :]) / bandwidth_minutes
    density = np.exp(-0.5 * scaled**2).sum(axis=1)
    peak = float(density.max())
    if peak <= 0.0:
        return np.zeros_like(x_values, dtype=float)
    return density / peak * peak_height


def plot_fold_time_distribution(
    fold_times_minutes: Sequence[float],
    budget_stopped: Optional[Sequence[bool]] = None,
    budget_minutes: float = 15.0,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Save the colourful fold-runtime distribution graph as a PNG.

    Yellow circles are folds that finished normally; red diamonds are folds
    stopped by the per-fold budget. Folds with non-finite times are ignored.
    """
    all_times = np.asarray(list(fold_times_minutes), dtype=float)
    if budget_stopped is None:
        all_stopped = np.zeros(len(all_times), dtype=bool)
    else:
        all_stopped = np.asarray(list(budget_stopped), dtype=bool)
    if len(all_stopped) != len(all_times):
        raise ValueError("budget_stopped must have one entry per fold time")

    finite_mask = np.isfinite(all_times)
    times = all_times[finite_mask]
    stopped = all_stopped[finite_mask]
    if len(times) == 0:
        raise ValueError("No finite fold times to plot")

    if output_path is None:
        output_path = Path("fold_time_distribution.png")
    output_path = Path(output_path)
    if output_path.parent != Path(""):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    budget = float(budget_minutes)
    x_min = math.floor(min(6.0, float(times.min())))
    x_max = math.ceil(max(budget + 1.0, float(times.max())))
    x_values = np.linspace(x_min, x_max, 600)
    density = smoothed_density_curve(times, x_values)

    figure, axis = plt.subplots(figsize=(11, 6))
    figure.patch.set_facecolor("#111418")
    axis.set_facecolor("#111418")

    for zone in fold_time_zones(times, budget_minutes=budget):
        start = float(zone["start_minutes"])
        end = float(zone["end_minutes"])
        zone_mask = (x_values >= start) & (x_values <= end)
        axis.fill_between(
            x_values[zone_mask],
            density[zone_mask],
            color=str(zone["colour"]),
            alpha=0.88,
        )
        visible_start = max(start, float(x_min))
        visible_end = min(end, float(x_max))
        label_x = (visible_start + visible_end) / 2.0
        axis.text(
            label_x,
            0.25,
            f"{zone['label']}\n{zone['count']} folds ({zone['percent']:.0f}%)",
            ha="center",
            va="bottom",
            color="#111418",
            fontsize=10,
            weight="bold",
        )
    axis.plot(x_values, density, color="#e6edf3", linewidth=1.8)

    axis.axvline(budget, color="#ff4d4d", linewidth=2.4, linestyle="--")
    axis.text(
        budget + 0.03,
        4.45,
        f"{budget:g} min budget",
        color="#ff8f8f",
        fontsize=11,
        rotation=90,
        va="top",
    )
    average_minutes = float(times.mean())
    axis.axvline(average_minutes, color="#c9d1d9", linewidth=1.4, linestyle=":")
    axis.text(
        average_minutes - 0.08,
        4.45,
        f"Average {average_minutes:.1f} min",
        color="#c9d1d9",
        fontsize=10,
        rotation=90,
        va="top",
        ha="right",
    )

    jitter_rng = np.random.default_rng(2)
    for fold_time, was_stopped in zip(times, stopped):
        marker_y = 4.75 + float(jitter_rng.uniform(-0.12, 0.12))
        if was_stopped:
            axis.plot(
                fold_time, marker_y, "D", color="#ff4d4d", markersize=9,
                markeredgecolor="white", markeredgewidth=1.1,
            )
        else:
            axis.plot(
                fold_time, marker_y, "o", color="#ffd166", markersize=9,
                markeredgecolor="#111418", markeredgewidth=1.1,
            )

    stopped_count = int(np.sum(stopped))
    finished_count = int(len(times) - stopped_count)
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(0, 5.3)
    tick_values = [value for value in range(int(x_min), int(x_max) + 1, 2)]
    axis.set_xticks(tick_values)
    axis.set_xticklabels([str(value) for value in tick_values], color="#e6edf3", fontsize=12)
    axis.set_yticks([])
    axis.set_xlabel("Fold time (minutes)", color="#e6edf3", fontsize=13)
    axis.set_ylabel("How many folds", color="#e6edf3", fontsize=12)
    axis.set_title(
        f"Fold Runtime Distribution ({len(times)} folds)\n"
        f"Most folds finished between 10 and {budget:g} minutes; "
        f"{stopped_count} were stopped by the {budget:g}-minute budget",
        color="#e6edf3",
        fontsize=15,
        pad=14,
    )
    for spine in axis.spines.values():
        spine.set_color("#8b949e")
    axis.tick_params(colors="#c9d1d9")

    key_entries = [
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#ffd166",
            markeredgecolor="#111418", markersize=10,
            label=f"Finished normally ({finished_count} folds)",
        ),
        Line2D(
            [0], [0], marker="D", color="none", markerfacecolor="#ff4d4d",
            markeredgecolor="white", markersize=9,
            label=f"Stopped by {budget:g}-min budget ({stopped_count} folds)",
        ),
        Line2D(
            [0], [0], color="#ff4d4d", linestyle="--", linewidth=2.4,
            label=f"{budget:g}-min budget limit",
        ),
    ]
    legend = axis.legend(
        handles=key_entries,
        loc="upper center",
        bbox_to_anchor=(0.40, 1.0),
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
        fontsize=10.5,
        title="Key",
    )
    legend.get_title().set_color("#e6edf3")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path
