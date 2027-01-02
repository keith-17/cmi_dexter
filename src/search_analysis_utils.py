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

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    nx = None
    NETWORKX_AVAILABLE = False
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    sns = None
    SEABORN_AVAILABLE = False
try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    go = None
    PLOTLY_AVAILABLE = False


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



SIZE_MARKERS = {0: "^", 1: "o", 2: "h"}  # triangle small, circle medium, hexagon large
ISLAND_COLOURS = ["#38bdf8", "#f472b6", "#a3e635", "#facc15", "#fb923c"]


def _param_value(params: Mapping[str, Any], suffix: str, default: Any = None) -> Any:
    for key in (f"estimator__{suffix}", suffix):
        if key in params:
            return params[key]
    return default


def _size_proxy(params: Mapping[str, Any]) -> float:
    total = 0.0
    for suffix in ("branch_units", "fusion_units", "dense_units",
                   "static_units", "branch_filters"):
        value = _param_value(params, suffix)
        if value is not None:
            try:
                total += float(np.log1p(max(0.0, float(value))))
            except (TypeError, ValueError):
                pass
    return total


def _sensor_completeness(params: Mapping[str, Any]) -> str:
    modalities = str(_param_value(params, "extractor__modalities", "all") or "all")
    if modalities in ("imu_only", "imu"):
        return "imu_only"
    if modalities == "imu_rot":
        return "no_tof_thm"
    tof_modes = _param_value(params, "extractor__tof_modes")
    thm_modes = _param_value(params, "extractor__thm_modes")
    if tof_modes is None and thm_modes is None:
        return "imu_only"
    if tof_modes is None:
        return "no_tof"
    if thm_modes is None:
        return "no_thm"
    return "full"


def _trait_glyphs(params: Mapping[str, Any], augmentation_tercile: int,
                  dropout_tercile: int) -> List[str]:
    """Rule-book trait glyphs, max 2, rarest/most important first."""
    acc_modes = str(_param_value(params, "extractor__acc_modes", "") or "")
    rotation_modes = str(_param_value(params, "extractor__rotation_modes", "") or "")
    glyphs: List[str] = []
    if "linear" in acc_modes:
        glyphs.append("L")
    if "velocity" in acc_modes or "displacement" in acc_modes:
        glyphs.append("V")
    if "jerk" in acc_modes:
        glyphs.append("J")
    if acc_modes == "raw" and rotation_modes in ("raw", "quaternion", ""):
        glyphs.append("R")
    if str(_param_value(params, "extractor__linear_acc_mode", "")) == "quaternion" \
            or bool(_param_value(params, "extractor__world_frame_acc", False)):
        glyphs.append("G")
    if "quaternion" in rotation_modes or "angular" in rotation_modes:
        glyphs.append("Q")
    if bool(_param_value(params, "extractor__tof_spatial_features", False)) \
            or _param_value(params, "extractor__tof_modes") is not None:
        glyphs.append("T")
    if bool(_param_value(params, "extractor__thermal_features", False)) \
            or _param_value(params, "extractor__thm_modes") is not None:
        glyphs.append("H")
    if _param_value(params, "extractor__signal_descriptors__signal") is not None:
        glyphs.append("S")
    if augmentation_tercile == 2:
        glyphs.append("A")
    if dropout_tercile == 2:
        glyphs.append("D")  # heavy dropout tercile
    return glyphs[:2]


def _augmentation_strength(params: Mapping[str, Any]) -> float:
    total = 0.0
    for suffix in ("augmentor__prob", "augmentor__per_aug_prob",
                   "augmentor__jitter_sigma", "augmentor__noise_std",
                   "augmentor__scaling_sigma", "augmentor__warp_sigma",
                   "augmentor__channel_drop_prob", "augmentor__sensor_drop_prob",
                   "augmentor__mixup_alpha"):
        value = _param_value(params, suffix)
        if value is not None:
            try:
                total += float(value)
            except (TypeError, ValueError):
                pass
    return total


def _dropout_strength(params: Mapping[str, Any]) -> float:
    total = 0.0
    for suffix in ("dropout", "branch_dropout", "conv_dropout",
                   "static_dropout", "fusion_dropout", "spectrogram_dropout"):
        value = _param_value(params, suffix)
        if value is not None:
            try:
                total += float(value)
            except (TypeError, ValueError):
                pass
    weight_decay = _param_value(params, "weight_decay")
    if weight_decay is not None:
        try:
            total += float(np.log10(max(float(weight_decay), 1e-12)) + 12.0) / 12.0
        except (TypeError, ValueError):
            pass
    return total


def _terciles(values: Sequence[float]) -> List[int]:
    numeric = np.asarray(values, dtype=float)
    if numeric.size == 0 or float(np.max(numeric)) <= float(np.min(numeric)):
        return [1] * len(values)
    edges = np.quantile(numeric, [1.0 / 3.0, 2.0 / 3.0])
    return [int(v) for v in np.digitize(numeric, edges)]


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
        metadata = _sequence_value(results.get("candidate_metadata"), index, {}) or {}
        time_value = _sequence_value(results.get("mean_fit_time"), index, np.nan)
        std_value = _sequence_value(results.get("std_test_score"), index, np.nan)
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
                "time_seconds": float(time_value) if time_value is not None else float("nan"),
                "score_std": float(std_value) if std_value is not None else float("nan"),
                "fidelity": str(metadata.get("fidelity", "full")) if isinstance(metadata, Mapping) else "full",
            }
        )
    size_terciles = _terciles([_size_proxy(r["params"]) for r in records])
    augmentation_terciles = _terciles(
        [_augmentation_strength(r["params"]) for r in records])
    dropout_terciles = _terciles([_dropout_strength(r["params"]) for r in records])
    for index, record in enumerate(records):
        params = record["params"]
        metadata = _sequence_value(results.get("candidate_metadata"), index, {}) or {}
        details = _sequence_value(results.get("candidate_details"), index, []) or []
        first_detail = details[0] if details and isinstance(details[0], Mapping) else {}
        record["size_proxy"] = _size_proxy(params)
        record["size_tercile"] = size_terciles[index]
        record["augmentation_tercile"] = augmentation_terciles[index]
        record["dropout_tercile"] = dropout_terciles[index]
        record["dropout_strength"] = _dropout_strength(params)
        record["aux_on"] = bool(
            _param_value(params, "use_auxiliary_heads", False)
            or _param_value(params, "use_gesture_auxiliary_head", False)
            or _param_value(params, "use_orientation_auxiliary_head", False)
            or _param_value(params, "use_phase_auxiliary_head", False))
        record["phase_aux_on"] = bool(
            _param_value(params, "use_phase_auxiliary_head", False))
        record["spectrogram_on"] = bool(
            _param_value(params, "use_spectrogram_branch", False))
        record["sensor_completeness"] = _sensor_completeness(params)
        record["trait_glyphs"] = _trait_glyphs(
            params, augmentation_terciles[index], dropout_terciles[index])
        record["candidate_id"] = metadata.get("candidate_id")
        record["parent_ids"] = list(metadata.get("parent_ids") or [])
        record["island_id"] = metadata.get("island_id")
        record["species"] = (f"{metadata.get('species_architecture')}|"
                             f"{metadata.get('species_extractor_family')}"
                             if metadata.get("species_architecture") else record["architecture"])
        record["novelty_score"] = metadata.get("novelty_score")
        record["blended_score"] = metadata.get("blended_score")
        record["operator"] = metadata.get("operator")
        record["status"] = metadata.get("status", "failed" if record["failed"] else "scored")
        record["imu_only_score"] = first_detail.get("imu_only_score")
        record["subject_score_std"] = first_detail.get("subject_score_std")
        record["calibration_ece"] = first_detail.get("calibration_ece")
        record["trainable_params"] = first_detail.get("trainable_params")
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

ARCHITECTURE_COLOURS = {
    "coord_temp_cnn_mhsa": "#f72585",
    "modernbert_seq": "#4cc9f0",
    "Conv1d": "#ffd166",
    "bigru_attention": "#06d6a0",
    "se_resnet_bigru": "#80ed99",
    "transformer_gru": "#b388ff",
    "unknown": "#9ca3af",
}


def _architecture_colour(architecture: str) -> str:
    """Return a stable architecture colour."""
    return ARCHITECTURE_COLOURS.get(str(architecture), "#f97316")


def _save_figure_png_pdf(figure: Any, output_stem: Path) -> Dict[str, Path]:
    """Save one figure as PNG and PDF on the dark background."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {"png": output_stem.with_suffix(".png"), "pdf": output_stem.with_suffix(".pdf")}
    figure.savefig(paths["png"], dpi=180, facecolor=figure.get_facecolor())
    figure.savefig(paths["pdf"], facecolor=figure.get_facecolor())
    plt.close(figure)
    return paths


def _marker_style(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Rule-book marker: colour architecture, shape size, fill spectrogram,
    border aux (dashed when phase head on)."""
    colour = _architecture_colour(str(record["architecture"]))
    spectrogram_on = bool(record.get("spectrogram_on"))
    aux_on = bool(record.get("aux_on"))
    return {
        "marker": SIZE_MARKERS.get(int(record.get("size_tercile", 1)), "o"),
        "facecolors": colour if spectrogram_on else "none",
        "edgecolors": "#000000" if aux_on else colour,
        "linewidths": 2.4 if aux_on else 1.4,
        "linestyles": (0, (3, 1.5)) if record.get("phase_aux_on") else "solid",
    }


def plot_evolution_pedigree(records: Sequence[Mapping[str, Any]], output_stem: Union[str, Path]) -> Dict[str, Path]:
    """Rule-book pedigree: every candidate, genes/family traits visible.

    Colour architecture, shape size tercile (triangle/circle/hexagon),
    area score within generation, gold outline generation best, filled
    spectrogram on / hollow off, thick border aux on (dashed phase),
    white inner dot IMU-only/no-ToF, trait glyphs beside markers,
    arrows real logged parents coloured by island, island background bands.
    """
    generations = sorted(set(int(record["group"]) for record in records))
    max_position = max(int(record["position"]) for record in records)
    figure, axis = plt.subplots(
        figsize=(max(12, len(generations) * 1.9), max(8, max_position * 0.5)))
    figure.patch.set_facecolor(BACKGROUND_COLOUR)
    # Y grouped by island then species then position, per generation.
    coordinates: Dict[Any, Any] = {}
    island_bands: Dict[int, List[float]] = {}
    for generation in generations:
        generation_records = [r for r in records if int(r["group"]) == generation]
        ordered = sorted(generation_records, key=lambda r: (
            int(r["island_id"]) if r.get("island_id") is not None else 0,
            str(r.get("species", "")), int(r["position"])))
        for rank, record in enumerate(ordered, start=1):
            coordinates[id(record)] = (generation, rank)
            if record.get("island_id") is not None:
                island_bands.setdefault(int(record["island_id"]), []).append(rank)
    for island_id, ranks in sorted(island_bands.items()):
        axis.axhspan(min(ranks) - 0.5, max(ranks) + 0.5,
                     color=ISLAND_COLOURS[island_id % len(ISLAND_COLOURS)],
                     alpha=0.07, zorder=0)
        axis.text(min(generations) - 0.45, float(np.mean(ranks)),
                  f"island {island_id}", color=TEXT_COLOUR, fontsize=8,
                  ha="right", va="center", rotation=90)
    by_candidate_id = {str(r["candidate_id"]): r for r in records if r.get("candidate_id")}
    for record in records:
        child_x, child_y = coordinates[id(record)]
        island_id = int(record["island_id"]) if record.get("island_id") is not None else 0
        arrow_colour = ISLAND_COLOURS[island_id % len(ISLAND_COLOURS)]
        for parent_id in record.get("parent_ids") or []:
            parent = by_candidate_id.get(str(parent_id))
            if parent is None:
                continue
            parent_x, parent_y = coordinates[id(parent)]
            axis.annotate("", xy=(child_x - 0.18, child_y),
                          xytext=(parent_x + 0.18, parent_y),
                          arrowprops={"arrowstyle": "->", "color": arrow_colour,
                                      "alpha": 0.45, "linewidth": 0.9,
                                      "linestyle": "-" if len(record.get("parent_ids") or []) > 1 else (0, (2, 2))},
                          zorder=1)
    generation_best: Dict[int, float] = {}
    for generation in generations:
        scored = [float(r["score"]) for r in records
                  if int(r["group"]) == generation and not r["failed"]
                  and np.isfinite(float(r["score"]))]
        generation_best[generation] = max(scored) if scored else float("nan")
    for record in records:
        generation, rank = coordinates[id(record)]
        score = float(record["score"])
        if record["failed"] or not np.isfinite(score):
            axis.scatter(generation, rank, s=420, marker="x",
                         color=FAILED_COLOUR, linewidths=2, zorder=3)
            continue
        generation_scores = [float(r["score"]) for r in records
                             if int(r["group"]) == generation and not r["failed"]
                             and np.isfinite(float(r["score"]))]
        score_low = min(generation_scores) if generation_scores else 0.0
        score_high = max(generation_scores) if generation_scores else 1.0
        area = 260.0 + 700.0 * ((score - score_low) / max(1e-9, score_high - score_low))
        style = _marker_style(record)
        is_best = score >= generation_best.get(generation, float("inf")) - 1e-12
        axis.scatter(generation, rank, s=area, zorder=3, **style)
        if is_best:
            axis.scatter(generation, rank, s=area * 1.55, marker=style["marker"],
                         facecolors="none", edgecolors=BEST_COLOUR,
                         linewidths=2.6, zorder=4)
        if record.get("sensor_completeness") in ("imu_only", "no_tof", "no_tof_thm"):
            axis.scatter(generation, rank, s=55, marker="o", color="#ffffff",
                         edgecolors="#111827", linewidths=0.8, zorder=5)
        elif record.get("sensor_completeness") == "no_thm":
            axis.scatter(generation, rank, s=55, marker="D", color="#ffffff",
                         edgecolors="#111827", linewidths=0.8, zorder=5)
        axis.text(generation, rank, f"{score:.3f}", ha="center", va="center",
                  fontsize=6.5, color="#111827" if record.get("spectrogram_on") else TEXT_COLOUR,
                  weight="bold", zorder=6)
        glyphs = "".join(record.get("trait_glyphs") or [])
        if glyphs:
            axis.text(generation + 0.34, rank, glyphs, ha="left", va="center",
                      fontsize=7, color=TEXT_COLOUR, weight="bold", zorder=6)
    axis.set_xticks(generations)
    axis.set_xlabel("Generation")
    axis.set_yticks(range(1, max_position + 1))
    axis.invert_yaxis()
    axis.set_ylabel("Candidate in generation (grouped by island/species)")
    axis.set_title(
        "Evolution pedigree: colour architecture, shape size tercile, area score, "
        "gold generation best, filled spectrogram, border aux (dashed phase), "
        "white dot IMU-only/no-ToF, glyphs traits, arrows parents by island",
        color=TEXT_COLOUR, fontsize=10)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colour,
                          markersize=10, label=name)
               for name, colour in ARCHITECTURE_COLOURS.items()
               if any(str(r["architecture"]) == name for r in records)]
    handles += [
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=TEXT_COLOUR,
                   markersize=10, label="small"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEXT_COLOUR,
                   markersize=10, label="medium"),
        plt.Line2D([0], [0], marker="h", color="w", markerfacecolor=TEXT_COLOUR,
                   markersize=11, label="large"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                   markeredgecolor=TEXT_COLOUR, markersize=10, label="spectrogram off (hollow)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEXT_COLOUR,
                   markeredgecolor="#000000", markeredgewidth=2.4,
                   markersize=10, label="aux on (thick border)"),
    ]
    axis.legend(handles=handles, title="Architecture / size / traits",
                facecolor="#161b22", edgecolor="#30363d",
                labelcolor=TEXT_COLOUR, loc="best", fontsize=8)
    _style_axis(axis)
    figure.tight_layout()
    return _save_figure_png_pdf(figure, Path(output_stem))


def plot_evolution_diversity_takeover(records: Sequence[Mapping[str, Any]], output_stem: Union[str, Path]) -> Dict[str, Path]:
    """Architecture share, diversity entropy, and best/mean by generation."""
    generations = sorted(set(int(record["group"]) for record in records))
    architectures = sorted(set(str(record["architecture"]) for record in records))
    shares = {name: [] for name in architectures}
    entropy = []
    best_scores = []
    mean_scores = []
    for generation in generations:
        generation_records = [r for r in records if int(r["group"]) == generation]
        total = max(1, len(generation_records))
        probabilities = []
        for name in architectures:
            share = sum(1 for r in generation_records if str(r["architecture"]) == name) / total
            shares[name].append(share)
            if share > 0:
                probabilities.append(share)
        entropy.append(float(-sum(p * np.log(p) for p in probabilities)))
        scored = [float(r["score"]) for r in generation_records if not r["failed"]]
        best_scores.append(max(scored) if scored else np.nan)
        mean_scores.append(float(np.mean(scored)) if scored else np.nan)
    figure, axes = plt.subplots(1, 3, figsize=(17, 6))
    figure.patch.set_facecolor(BACKGROUND_COLOUR)
    bottom = np.zeros(len(generations))
    for name in architectures:
        values = np.asarray(shares[name], dtype=float)
        axes[0].bar(generations, values, bottom=bottom, color=_architecture_colour(name), label=name)
        bottom += values
    axes[0].set_title("Architecture takeover share", color=TEXT_COLOUR)
    axes[0].set_xlabel("Generation"); axes[0].set_ylabel("Population share")
    axes[0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=TEXT_COLOUR, fontsize=8)
    axes[1].plot(generations, entropy, marker="o", color=SCORED_COLOUR)
    axes[1].set_title("Architecture diversity entropy", color=TEXT_COLOUR)
    axes[1].set_xlabel("Generation"); axes[1].set_ylabel("Entropy")
    axes[2].plot(generations, best_scores, marker="o", color=BEST_COLOUR, label="best")
    axes[2].plot(generations, mean_scores, marker="o", color=SCORED_COLOUR, label="mean")
    axes[2].set_title("Best and mean score", color=TEXT_COLOUR)
    axes[2].set_xlabel("Generation"); axes[2].set_ylabel("Score")
    axes[2].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=TEXT_COLOUR)
    for axis in axes:
        _style_axis(axis)
    figure.tight_layout()
    return _save_figure_png_pdf(figure, Path(output_stem))


def _pareto_record_indices(records: Sequence[Mapping[str, Any]]) -> List[int]:
    """Non-dominated indices: maximise score, minimise time and score std."""
    indices = []
    for index, record in enumerate(records):
        dominated = False
        for other_index, other in enumerate(records):
            if index == other_index:
                continue
            no_worse = (float(other["score"]) >= float(record["score"])
                        and float(other.get("time_seconds", np.nan)) <= float(record.get("time_seconds", np.nan))
                        and float(other.get("score_std", 0.0)) <= float(record.get("score_std", 0.0)))
            strictly_better = (float(other["score"]) > float(record["score"])
                               or float(other.get("time_seconds", np.nan)) < float(record.get("time_seconds", np.nan))
                               or float(other.get("score_std", 0.0)) < float(record.get("score_std", 0.0)))
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            indices.append(index)
    return indices


def plot_evolution_pareto_times(records: Sequence[Mapping[str, Any]], output_stem: Union[str, Path]) -> Dict[str, Path]:
    """Score/time Pareto, candidate times by generation, score/variance."""
    usable = [r for r in records if not r["failed"] and np.isfinite(float(r.get("time_seconds", np.nan)))]
    figure, axes = plt.subplots(1, 3, figsize=(17, 6))
    figure.patch.set_facecolor(BACKGROUND_COLOUR)
    for record in usable:
        axes[0].scatter(float(record["time_seconds"]) / 60.0, float(record["score"]),
                        s=150, alpha=0.9, **_marker_style(record))
    pareto = [usable[index] for index in _pareto_record_indices(usable)] if usable else []
    pareto = sorted(pareto, key=lambda r: float(r["time_seconds"]))
    if pareto:
        axes[0].plot([float(r["time_seconds"]) / 60.0 for r in pareto],
                     [float(r["score"]) for r in pareto], color=BEST_COLOUR, marker="o", label="Pareto")
        axes[0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor=TEXT_COLOUR)
    axes[0].set_title("Pareto: score vs candidate time", color=TEXT_COLOUR)
    axes[0].set_xlabel("Candidate minutes"); axes[0].set_ylabel("Score")
    generations = sorted(set(int(r["group"]) for r in usable))
    time_groups = [[float(r["time_seconds"]) / 60.0 for r in usable if int(r["group"]) == g] for g in generations]
    if time_groups and SEABORN_AVAILABLE:
        sns.boxplot(data=time_groups, ax=axes[1])
        axes[1].set_xticklabels(generations)
    elif time_groups:
        axes[1].boxplot(time_groups, tick_labels=generations)
    axes[1].set_title("Candidate times by generation", color=TEXT_COLOUR)
    axes[1].set_xlabel("Generation"); axes[1].set_ylabel("Minutes")
    for record in usable:
        subject_std = record.get("subject_score_std")
        variance_value = (float(subject_std) if subject_std is not None
                          and np.isfinite(float(subject_std))
                          else float(record.get("score_std", 0.0) or 0.0))
        axes[2].scatter(variance_value, float(record["score"]),
                        s=150, alpha=0.9, **_marker_style(record))
    axes[2].set_title("Score vs per-subject score std", color=TEXT_COLOUR)
    axes[2].set_xlabel("Per-subject score std"); axes[2].set_ylabel("Score")
    for axis in axes:
        _style_axis(axis)
    figure.tight_layout()
    return _save_figure_png_pdf(figure, Path(output_stem))



def _trait_value(record: Mapping[str, Any], trait: str) -> str:
    params = record["params"]
    if trait == "architecture":
        return str(record["architecture"])
    if trait == "size_tercile":
        return ("small", "medium", "large")[int(record.get("size_tercile", 1))]
    if trait == "aux_on":
        return "aux on" if record.get("aux_on") else "aux off"
    if trait == "spectrogram_on":
        return "spectrogram on" if record.get("spectrogram_on") else "spectrogram off"
    if trait == "sensor_completeness":
        return str(record.get("sensor_completeness", "full"))
    if trait == "extractor_transform":
        return str(_param_value(params, "extractor__acc_modes", "unknown"))
    if trait == "augmentation_tercile":
        return ("low", "medium", "high")[int(record.get("augmentation_tercile", 1))]
    if trait == "dropout_tercile":
        return ("low dropout", "medium dropout", "heavy dropout D")[
            int(record.get("dropout_tercile", 1))]
    if trait == "lr_batch":
        learning_rate = _param_value(params, "learning_rate", 0) or 0
        batch_size = _param_value(params, "batch_size", 0) or 0
        return f"lr {float(learning_rate):.0e} x batch {int(batch_size)}"
    return "unknown"


def plot_evolution_trait_panels(records: Sequence[Mapping[str, Any]],
                                output_stem: Union[str, Path]) -> Dict[str, Path]:
    """Small multiples: trait survival per generation + carrier mean score.

    Panels: architecture, size, aux, spectrogram, sensor completeness,
    extractor transform, augmentation tercile, dropout/regularisation
    tercile (heavy dropout visible), learning-rate x batch band.
    """
    traits = ["architecture", "size_tercile", "aux_on", "spectrogram_on",
              "sensor_completeness", "extractor_transform",
              "augmentation_tercile", "dropout_tercile", "lr_batch"]
    generations = sorted(set(int(r["group"]) for r in records))
    figure, axes = plt.subplots(3, 3, figsize=(19, 14))
    figure.patch.set_facecolor(BACKGROUND_COLOUR)
    for axis, trait in zip(axes.flat, traits):
        values = sorted(set(_trait_value(r, trait) for r in records))
        for value_index, value in enumerate(values):
            shares = []
            carrier_means = []
            for generation in generations:
                generation_records = [r for r in records if int(r["group"]) == generation]
                carriers = [r for r in generation_records
                            if _trait_value(r, trait) == value]
                shares.append(len(carriers) / max(1, len(generation_records)))
                scored = [float(r["score"]) for r in carriers
                          if not r["failed"] and np.isfinite(float(r["score"]))]
                carrier_means.append(float(np.mean(scored)) if scored else np.nan)
            colour = ISLAND_COLOURS[value_index % len(ISLAND_COLOURS)] \
                if trait != "architecture" else _architecture_colour(value)
            axis.plot(generations, shares, marker="o", color=colour,
                      label=f"{value} share")
            twin = axis.twinx()
            twin.plot(generations, carrier_means, marker="s", linestyle="--",
                      color=colour, alpha=0.75)
            twin.set_ylim(0.55, 0.85)
            twin.tick_params(colors=TEXT_COLOUR, labelsize=7)
        axis.set_title(f"{trait}: survival share (solid) + carrier mean score (dashed)",
                       color=TEXT_COLOUR, fontsize=9)
        axis.set_xlabel("Generation")
        axis.set_ylabel("Population share")
        axis.set_ylim(-0.03, 1.03)
        axis.legend(facecolor="#161b22", edgecolor="#30363d",
                    labelcolor=TEXT_COLOUR, fontsize=7, loc="best")
        _style_axis(axis)
    figure.suptitle("Trait panels: did the trait survive, and did carriers score better?",
                    color=TEXT_COLOUR, fontsize=13)
    figure.tight_layout()
    return _save_figure_png_pdf(figure, Path(output_stem))


def plot_evolution_visualisations(records: Sequence[Mapping[str, Any]],
                                  output_directory: Union[str, Path] = ".") -> Dict[str, Dict[str, Path]]:
    """Save pedigree, diversity/takeover and Pareto/time PNG+PDF figures."""
    if not records:
        raise ValueError("No candidate records to plot")
    directory = Path(output_directory)
    pedigree_paths = plot_evolution_pedigree(records, directory / "evolution_pedigree")
    if PLOTLY_AVAILABLE:
        figure = go.Figure(data=[go.Scatter(
            x=[int(r["group"]) for r in records],
            y=[int(r["position"]) for r in records],
            mode="markers+text",
            text=[f"{r['architecture']} {float(r['score']):.3f}" for r in records],
            marker={"size": 18, "color": [_architecture_colour(str(r["architecture"])) for r in records]},
        )])
        figure.update_layout(title="Evolution pedigree", xaxis_title="Generation",
                             yaxis_title="Individual", template="plotly_dark")
        html_path = directory / "evolution_pedigree_interactive.html"
        figure.write_html(str(html_path))
        pedigree_paths["html"] = html_path
    return {
        "pedigree": pedigree_paths,
        "trait_panels": plot_evolution_trait_panels(
            records, directory / "evolution_trait_panels"),
        "diversity_takeover": plot_evolution_diversity_takeover(records, directory / "evolution_diversity_takeover"),
        "pareto_times": plot_evolution_pareto_times(records, directory / "evolution_pareto_times"),
    }
