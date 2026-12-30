"""Post-training population analysis plots for evolution and Bayes searches.

The same four-panel view is used for both searches: every candidate score,
best and mean progress, elite or top-candidate scores with holdout, and
architecture means. Failed error-score candidates are shown separately from
scored candidates. Cached evolution duplicates stay visible in the population
but do not double-count in architecture means.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BACKGROUND_COLOUR = "#111827"
TEXT_COLOUR = "#e6edf3"
SCORED_COLOUR = "#38bdf8"
BEST_COLOUR = "#facc15"
FAILED_COLOUR = "#f87171"
ELITE_COLOUR = "#22c55e"
HOLDOUT_COLOUR = "#fb923c"


def _sequence_value(values: Any, index: int, default: Any = None) -> Any:
    """Return one sequence value, or a default when unavailable."""
    if values is None:
        return default
    try:
        return values[index]
    except (IndexError, KeyError, TypeError):
        return default


def _any_true(value: Any) -> bool:
    """Return whether a scalar or nested flag collection contains True."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return any(_any_true(item) for item in value)
    return bool(value)


def _architecture_name(params: Mapping[str, Any]) -> str:
    """Read the architecture name from candidate parameters."""
    for key in ("estimator__arch", "arch", "estimator__architecture", "architecture"):
        value = params.get(key)
        if value is not None:
            return str(value)
    return "unknown"


def _failure_reason(failed: bool, extraction_stopped: bool, fit_stopped: bool) -> str:
    """Name the recorded reason a candidate failed or stopped."""
    if extraction_stopped:
        return "extraction timeout"
    if fit_stopped:
        return "fit timeout"
    if failed:
        return "error score"
    return ""


def collect_search_candidate_records(
    cv_results: Mapping[str, Any],
    search_mode: str,
    error_score: float = -1.0,
) -> List[Dict[str, Any]]:
    """Collect candidate records from search ``cv_results_``.

    Evolution records use recorded generation and position when present.
    Bayes and grid records use one-based candidate order as iteration.
    Exact duplicate parameters after their first occurrence are labelled
    cached when explicit cached flags were not recorded.
    """
    results = cv_results or {}
    params_value = results.get("params")
    params_list = list(params_value) if params_value is not None else []
    scores_value = results.get("mean_test_score")
    scores = list(scores_value) if scores_value is not None else []
    candidate_count = max(len(params_list), len(scores))
    records: List[Dict[str, Any]] = []
    seen_parameter_keys = set()
    for index in range(candidate_count):
        params = _sequence_value(params_list, index, {}) or {}
        score_value = _sequence_value(scores, index, np.nan)
        score = float(score_value) if score_value is not None else float("nan")
        parameter_key = json.dumps(params, sort_keys=True, default=str)
        explicit_cached = _sequence_value(results.get("candidate_cached"), index, None)
        cached = bool(explicit_cached) if explicit_cached is not None else parameter_key in seen_parameter_keys
        seen_parameter_keys.add(parameter_key)
        generation = _sequence_value(results.get("candidate_generation"), index, None)
        group = int(generation) if generation is not None else index + 1
        position = _sequence_value(results.get("candidate_position"), index, index + 1)
        extraction_stopped = _any_true(
            _sequence_value(results.get("candidate_extraction_stopped"), index, False)
        )
        fit_stopped = _any_true(
            _sequence_value(results.get("candidate_fit_stopped"), index, False)
        )
        failed = not np.isfinite(score) or score <= float(error_score)
        records.append(
            {
                "candidate_index": index,
                "candidate_number": index + 1,
                "group": group,
                "position": int(position),
                "score": score,
                "architecture": _architecture_name(params),
                "params": dict(params),
                "failed": bool(failed),
                "cached": cached,
                "extraction_stopped": extraction_stopped,
                "fit_stopped": fit_stopped,
                "failure_reason": _failure_reason(failed, extraction_stopped, fit_stopped),
            }
        )
    return records


def _architecture_summary(records: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Summarise scored unique candidates by architecture."""
    grouped_scores: Dict[str, List[float]] = {}
    for record in records:
        if record["failed"] or record["cached"]:
            continue
        grouped_scores.setdefault(str(record["architecture"]), []).append(float(record["score"]))
    summary: Dict[str, Dict[str, float]] = {}
    for architecture, scores in grouped_scores.items():
        summary[architecture] = {
            "count": len(scores),
            "mean": float(np.mean(scores)),
            "best": float(np.max(scores)),
        }
    return summary


def summarize_search_population(
    records: Sequence[Mapping[str, Any]], search_mode: str
) -> Dict[str, Any]:
    """Return plain counts and best score for a search population."""
    scored_records = [record for record in records if not record["failed"]]
    unique_scored = [record for record in scored_records if not record["cached"]]
    best_score = max((float(record["score"]) for record in scored_records), default=float("nan"))
    return {
        "search_mode": search_mode,
        "candidate_count": len(records),
        "scored_count": len(scored_records),
        "unique_scored_count": len(unique_scored),
        "failed_count": sum(1 for record in records if record["failed"]),
        "cached_count": sum(1 for record in records if record["cached"]),
        "best_score": float(best_score),
        "architecture": _architecture_summary(records),
    }


def _style_axis(axis: Any) -> None:
    """Apply the dark plain-label style to one plot panel."""
    axis.set_facecolor(BACKGROUND_COLOUR)
    axis.tick_params(colors=TEXT_COLOUR)
    axis.xaxis.label.set_color(TEXT_COLOUR)
    axis.yaxis.label.set_color(TEXT_COLOUR)
    axis.title.set_color(TEXT_COLOUR)
    axis.grid(alpha=0.25)
    for spine in axis.spines.values():
        spine.set_color("#9ca3af")


def _group_label(search_mode: str) -> str:
    """Return the x-axis label for evolution generations or Bayes iterations."""
    return "Generation" if search_mode == "evo" else "Iteration"


def _plot_candidate_scores(axis: Any, records: Sequence[Mapping[str, Any]], search_mode: str) -> None:
    """Plot every candidate, with failed and cached candidates distinct."""
    scored = [record for record in records if not record["failed"]]
    failed = [record for record in records if record["failed"]]
    fresh = [record for record in scored if not record["cached"]]
    cached = [record for record in scored if record["cached"]]
    axis.scatter(
        [record["group"] for record in fresh],
        [record["score"] for record in fresh],
        s=55,
        color=SCORED_COLOUR,
        alpha=0.88,
        label="scored",
    )
    if cached:
        axis.scatter(
            [record["group"] for record in cached],
            [record["score"] for record in cached],
            s=95,
            marker="s",
            facecolors="none",
            edgecolors=BEST_COLOUR,
            linewidths=1.4,
            label="cached duplicate",
        )
    groups = sorted(set(int(record["group"]) for record in records))
    for group in groups:
        group_scores = [
            float(record["score"])
            for record in scored
            if int(record["group"]) == group
        ]
        if group_scores:
            axis.plot(group, max(group_scores), "o", color=BEST_COLOUR, markersize=10)
    if scored and failed:
        score_floor = min(float(record["score"]) for record in scored)
        score_span = max(float(record["score"]) for record in scored) - score_floor
        failed_y = score_floor - max(0.02, score_span * 0.12)
        axis.scatter(
            [record["group"] for record in failed],
            [failed_y] * len(failed),
            marker="x",
            s=100,
            color=FAILED_COLOUR,
            label="failed",
        )
    axis.set_xlabel(_group_label(search_mode))
    axis.set_ylabel("CV score")
    axis.set_title("Candidate scores, yellow best, red x failed")
    axis.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=TEXT_COLOUR)


def _progress_rows(records: Sequence[Mapping[str, Any]], search_mode: str) -> List[Dict[str, float]]:
    """Build best, mean and failed-count rows by generation or iteration."""
    groups = sorted(set(int(record["group"]) for record in records))
    rows: List[Dict[str, float]] = []
    running_scores: List[float] = []
    for group in groups:
        group_records = [record for record in records if int(record["group"]) == group]
        scored = [float(record["score"]) for record in group_records if not record["failed"]]
        running_scores.extend(scored)
        progress_scores = scored if search_mode == "evo" else running_scores
        rows.append(
            {
                "group": float(group),
                "best": max(progress_scores) if progress_scores else float("nan"),
                "mean": float(np.mean(progress_scores)) if progress_scores else float("nan"),
                "failed": float(sum(1 for record in group_records if record["failed"])),
            }
        )
    return rows


def _plot_progress(axis: Any, records: Sequence[Mapping[str, Any]], search_mode: str) -> None:
    """Plot best and mean progress with failed counts behind."""
    rows = _progress_rows(records, search_mode)
    groups = [row["group"] for row in rows]
    failed_axis = axis.twinx()
    failed_axis.bar(groups, [row["failed"] for row in rows], color=FAILED_COLOUR, alpha=0.32)
    failed_axis.set_ylabel("failed candidates", color=TEXT_COLOUR)
    failed_axis.tick_params(colors=TEXT_COLOUR)
    axis.plot(groups, [row["best"] for row in rows], marker="o", color=BEST_COLOUR, label="best")
    mean_label = "mean scored" if search_mode == "evo" else "running mean scored"
    axis.plot(groups, [row["mean"] for row in rows], marker="o", color=SCORED_COLOUR, label=mean_label)
    axis.set_xlabel(_group_label(search_mode))
    axis.set_ylabel("CV score")
    axis.set_title("Best and mean by " + _group_label(search_mode).lower())
    axis.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=TEXT_COLOUR)


def _elite_bar_rows(
    records: Sequence[Mapping[str, Any]],
    elite_results: Optional[Sequence[Mapping[str, Any]]],
    holdout_score: Optional[float],
) -> List[Dict[str, Any]]:
    """Build elite, top-candidate and holdout bars from available results."""
    rows: List[Dict[str, Any]] = []
    for elite in elite_results or []:
        candidate_number = int(elite.get("candidate_index", 0)) + 1
        rows.append({"label": f"{candidate_number} search", "score": float(elite["search_score"]), "colour": SCORED_COLOUR})
        rows.append({"label": f"{candidate_number} elite", "score": float(elite["elite_mean_score"]), "colour": ELITE_COLOUR})
    if not rows:
        scored = [record for record in records if not record["failed"] and not record["cached"]]
        top_records = sorted(scored, key=_record_score, reverse=True)[:5]
        for record in top_records:
            rows.append(
                {
                    "label": f"candidate {record['candidate_number']}",
                    "score": float(record["score"]),
                    "colour": SCORED_COLOUR,
                }
            )
    if holdout_score is not None and np.isfinite(float(holdout_score)):
        rows.append({"label": "holdout", "score": float(holdout_score), "colour": HOLDOUT_COLOUR})
    return rows


def _record_score(record: Mapping[str, Any]) -> float:
    """Return a candidate score for sorting."""
    return float(record["score"])


def _plot_elite_and_holdout(
    axis: Any,
    records: Sequence[Mapping[str, Any]],
    elite_results: Optional[Sequence[Mapping[str, Any]]],
    holdout_score: Optional[float],
) -> None:
    """Plot elite re-evaluation or top candidates, plus holdout when present."""
    rows = _elite_bar_rows(records, elite_results, holdout_score)
    labels = [str(row["label"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    colours = [str(row["colour"]) for row in rows]
    axis.bar(labels, scores, color=colours)
    axis.axhline(0.0, color=TEXT_COLOUR, linewidth=1.2)
    for index, score in enumerate(scores):
        label_y = score + 0.02 if score >= 0 else score - 0.02
        vertical_alignment = "bottom" if score >= 0 else "top"
        axis.text(index, label_y, f"{score:.4f}", ha="center", va=vertical_alignment, color=TEXT_COLOUR)
    axis.set_ylabel("Score")
    axis.set_title("Elite re-evaluation and holdout" if elite_results else "Top candidates and holdout")
    axis.tick_params(axis="x", rotation=25)


def _plot_architecture_means(axis: Any, records: Sequence[Mapping[str, Any]]) -> None:
    """Plot architecture means for scored unique candidates only."""
    summary = _architecture_summary(records)
    architectures = sorted(summary, key=_architecture_sort_key(summary))
    labels = [f"{name} n={int(summary[name]['count'])}" for name in architectures]
    means = [float(summary[name]["mean"]) for name in architectures]
    axis.barh(labels, means, color=SCORED_COLOUR)
    for index, architecture in enumerate(architectures):
        mean_score = float(summary[architecture]["mean"])
        best_score = float(summary[architecture]["best"])
        axis.text(mean_score + 0.003, index, f"{mean_score:.4f} max {best_score:.4f}", va="center", color=TEXT_COLOUR)
    if means:
        axis.set_xlim(max(0.0, min(means) - 0.07), max(means) + 0.07)
    axis.set_xlabel("Mean scored CV")
    axis.set_title("Architecture mean, scored unique candidates only")


def _architecture_sort_key(summary: Mapping[str, Mapping[str, float]]) -> Any:
    """Return a named sort key function for architecture means."""
    return _ArchitectureMeanKey(summary)


class _ArchitectureMeanKey:
    """Callable architecture sort key without a lambda."""

    def __init__(self, summary: Mapping[str, Mapping[str, float]]) -> None:
        self.summary = summary

    def __call__(self, architecture: str) -> float:
        return float(self.summary[architecture]["mean"])


def plot_search_population_analysis(
    records: Sequence[Mapping[str, Any]],
    search_mode: str,
    elite_results: Optional[Sequence[Mapping[str, Any]]] = None,
    holdout_score: Optional[float] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Save the four-panel evolution or Bayes population analysis PNG."""
    if not records:
        raise ValueError("No candidate records to plot")
    if output_path is None:
        output_path = Path(f"{search_mode}_population_analysis.png")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_search_population(records, search_mode)
    search_label = "evolution" if search_mode == "evo" else "Bayes"
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    figure.patch.set_facecolor(BACKGROUND_COLOUR)
    figure.suptitle(
        f"CMI {search_label} population: {summary['candidate_count']} candidates, "
        f"{summary['failed_count']} failed, {summary['cached_count']} cached duplicates",
        color=TEXT_COLOUR,
        fontsize=18,
    )
    _plot_candidate_scores(axes[0, 0], records, search_mode)
    _plot_progress(axes[0, 1], records, search_mode)
    _plot_elite_and_holdout(axes[1, 0], records, elite_results, holdout_score)
    _plot_architecture_means(axes[1, 1], records)
    for axis in axes.flat:
        _style_axis(axis)
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    figure.savefig(output_path, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path
