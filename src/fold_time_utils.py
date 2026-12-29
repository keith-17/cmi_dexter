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

def plot_time_distribution(times_seconds, cap_seconds=150.0, title="Time per candidate", x_label="Time", stopped=None, output_path=None):
    """Colourful plain-English distribution in seconds, cap line, no mu/sigma."""
    all_times=np.asarray(list(times_seconds),dtype=np.float32)
    finite=np.isfinite(all_times)
    times=all_times[finite].astype(float)
    if len(times)==0: raise ValueError("No finite times to plot")
    flags=np.zeros(len(all_times),dtype=bool) if stopped is None else np.asarray(list(stopped),dtype=bool)
    if len(flags)!=len(all_times): raise ValueError("stopped must have one entry per time")
    flags=flags[finite]
    cap=float(cap_seconds)
    output_path=Path(output_path or "time_distribution.png")
    output_path.parent.mkdir(parents=True,exist_ok=True)
    x_min=0.0; x_max=max(cap*1.08,float(times.max())*1.05,cap+1)
    x=np.linspace(x_min,x_max,600,dtype=np.float32)
    bandwidth=max(cap/18.0,1.0)
    density=smoothed_density_curve(times,x.astype(float),bandwidth_minutes=bandwidth)
    fig,ax=plt.subplots(figsize=(11,6)); fig.patch.set_facecolor("#111418"); ax.set_facecolor("#111418")
    zones=(("Fast",0,.66,"#4DB6AC"),("Moderate",.66,.86,"#64B5F6"),("Near cap",.86,1.0,"#FFB74D"),("Over cap",1.0,x_max/cap,"#E57373"))
    for label,start_fraction,end_fraction,colour in zones:
        start=start_fraction*cap; end=min(end_fraction*cap,x_max)
        mask=(x>=start)&(x<=end)
        count=int(np.sum(times>=cap)) if label=="Over cap" else int(np.sum((times>=start)&(times<end)))
        ax.fill_between(x[mask],density[mask],color=colour,alpha=.88)
        if end>start:
            ax.text((start+end)/2,.25,f"{label}\n{count} candidates",ha="center",va="bottom",color="#111418",fontsize=10,weight="bold")
    ax.plot(x,density,color="#e6edf3",linewidth=1.8)
    ax.axvline(cap,color="#ff4d4d",linewidth=2.4,linestyle="--")
    ax.text(cap+cap*.01,4.45,f"{cap:g}s cap",color="#ff8f8f",fontsize=11,rotation=90,va="top")
    average=float(times.mean()); ax.axvline(average,color="#c9d1d9",linewidth=1.4,linestyle=":")
    ax.text(average-cap*.01,4.45,f"Average {average:.1f}s",color="#c9d1d9",fontsize=10,rotation=90,va="top",ha="right")
    rng=np.random.default_rng(2)
    for value,was_stopped in zip(times,flags):
        y=4.75+float(rng.uniform(-.12,.12))
        ax.plot(value,y,"D" if was_stopped else "o",color="#ff4d4d" if was_stopped else "#ffd166",markersize=9,markeredgecolor="white" if was_stopped else "#111418")
    ax.set_xlim(x_min,x_max); ax.set_ylim(0,5.3); ax.set_yticks([])
    ax.set_xlabel(f"{x_label} (seconds)",color="#e6edf3",fontsize=13)
    ax.set_ylabel("How many candidates",color="#e6edf3",fontsize=12)
    ax.set_title(f"{title} ({len(times)} candidates)",color="#e6edf3",fontsize=15,pad=14)
    ax.tick_params(colors="#c9d1d9")
    for spine in ax.spines.values(): spine.set_color("#8b949e")
    legend=ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor="#ffd166",label="Finished"),Line2D([0],[0],marker="D",color="none",markerfacecolor="#ff4d4d",label="Stopped by cap"),Line2D([0],[0],color="#ff4d4d",linestyle="--",label=f"{cap:g}s cap")],loc="upper center",facecolor="#161b22",edgecolor="#30363d",labelcolor="#e6edf3",title="Key")
    legend.get_title().set_color("#e6edf3")
    fig.tight_layout(); fig.savefig(output_path,dpi=200,facecolor=fig.get_facecolor()); plt.close(fig)
    return output_path

def plot_candidate_time_distributions(extraction_seconds,fit_seconds,total_seconds,extraction_stopped=None,fit_stopped=None,output_dir="."):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    return {
      "extraction":plot_time_distribution(extraction_seconds,150,"Extraction time per candidate","Extraction time",extraction_stopped,output_dir/"extraction_time_distribution.png"),
      "fit":plot_time_distribution(fit_seconds,150,"Fit time per candidate","Fit time",fit_stopped,output_dir/"fit_time_distribution.png"),
      "total":plot_time_distribution(total_seconds,300,"Total time per candidate","Total time (extraction + training)",None,output_dir/"total_time_distribution.png"),
    }

def _flatten_candidate_values(values):
    flattened=[]
    for value in values or []:
        if isinstance(value,(list,tuple,np.ndarray)): flattened.extend(list(value))
        else: flattened.append(value)
    return flattened

def collect_candidate_time_series(cv_results):
    results=cv_results or {}
    total=_flatten_candidate_values(results.get("candidate_total_times"))
    if not total: total=_flatten_candidate_values(results.get("fold_times"))
    return {
      "extraction_seconds":_flatten_candidate_values(results.get("candidate_extraction_times")),
      "fit_seconds":_flatten_candidate_values(results.get("candidate_fit_times")),
      "total_seconds":total,
      "extraction_stopped":_flatten_candidate_values(results.get("candidate_extraction_stopped")),
      "fit_stopped":_flatten_candidate_values(results.get("candidate_fit_stopped")),
    }
