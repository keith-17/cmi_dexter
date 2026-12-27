"""Build good/bad candidate parameter tables and render them as a PDF."""

import json
from collections import Counter
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

DEFAULT_BAD_THRESHOLD = 0.71
ROWS_PER_PAGE = 18


PRUNING_PLAN = {
    "fix_upside_down_orientation": "2 -> 1: True only",
    "filter_mode": "7 -> 3: median, wavelet, median_lowpass",
    "rotation_modes": "12 -> 3: quaternion, euler|angular_velocity, None",
    "thm_modes": "11 -> 3: centered, centered_diff, centered|diff|centered_diff",
    "tof_modes": "12 -> 3: raw|pooled_stats|sensor_stats, sensor_stats, pooled_stats|sensor_stats",
    "acc_modes": "7 -> 3: raw|jerk, linear, raw|linear",
    "arch": "3 -> 2: modernbert_seq, transformer_gru",
    "branch_units": "5 -> 3: 300, 600, 800",
    "dense_units": "5 -> 2: 300, 400",
    "fusion_type": "2 -> 1: attention",
    "dense_layers": "2 -> 1: 2",
    "learning_rate": "range -> 5e-7 to 6e-5",
}


def pruning_for_parameter(parameter: str, distinct_values: int) -> str:
    short_name = parameter.split("__")[-1]
    if short_name in PRUNING_PLAN:
        return PRUNING_PLAN[short_name]
    return f"{distinct_values} -> {distinct_values}: keep open / unpruned"


def wrap_cell_text(value: object) -> str:
    text = str(value) if str(value) else "-"
    return "\n".join(textwrap.wrap(text, width=42)) or "-"


def load_checkpoint(checkpoint_path: Path) -> dict:
    return json.loads(Path(checkpoint_path).read_text())


def format_value(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def aggregate_values(values: list) -> str:
    counts = Counter(format_value(value) for value in values)
    parts = [f"{value} x{count}" for value, count in sorted(counts.items())]
    return ", ".join(parts)


def mean_score_by_value(values: list, scores: list) -> dict:
    frame = pd.DataFrame({"value": [format_value(v) for v in values], "score": scores})
    return frame.groupby("value")["score"].mean().to_dict()


def boolean_verdict(values: list, scores: list, bad_threshold: float) -> str:
    bad_values = {format_value(v) for v, s in zip(values, scores) if s < bad_threshold}
    good_values = {format_value(v) for v, s in zip(values, scores) if s >= bad_threshold}
    if bad_values == {"True", "False"} and good_values == {"True", "False"}:
        return "Keep open - inclusive (True or False)"
    return ""


def verdict_for_parameter(values: list, scores: list, bad_threshold: float) -> str:
    boolean_text = boolean_verdict(values, scores, bad_threshold)
    if boolean_text:
        return boolean_text
    means = mean_score_by_value(values, scores)
    best_value = max(means, key=means.get)
    return f"Prune towards {best_value}"


def build_parameter_row(parameter: str, checkpoint: dict, bad_threshold: float) -> dict:
    values = [params.get(parameter) for params in checkpoint["params"]]
    scores = [abs(score) for score in checkpoint["y_obs"]]
    bad_values = [v for v, s in zip(values, scores) if s < bad_threshold]
    good_values = [v for v, s in zip(values, scores) if s >= bad_threshold]
    means = mean_score_by_value(values, scores)
    best_index = scores.index(max(scores))
    return {
        "parameter": parameter,
        "best_candidate": format_value(values[best_index]),
        "bad_candidates": aggregate_values(bad_values),
        "bad_total": len(bad_values),
        "good_candidates": aggregate_values(good_values),
        "good_total": len(good_values),
        "best_mean": round(max(means.values()), 4),
        "worst_mean": round(min(means.values()), 4),
        "verdict": verdict_for_parameter(values, scores, bad_threshold),
        "distinct_values": len({format_value(value) for value in values}),
        "pruning_from_to": pruning_for_parameter(parameter, len({format_value(value) for value in values})),
    }


def build_parameter_rows(checkpoint_path: Path, bad_threshold: float = DEFAULT_BAD_THRESHOLD) -> pd.DataFrame:
    checkpoint = load_checkpoint(checkpoint_path)
    rows = [build_parameter_row(key, checkpoint, bad_threshold) for key in checkpoint["keys"]]
    return pd.DataFrame(rows)


def varied_parameter_rows(rows: pd.DataFrame) -> pd.DataFrame:
    varied = rows.loc[rows["distinct_values"] > 1]
    return varied.drop(columns=["distinct_values"]).reset_index(drop=True)


def draw_table_page(pdf: PdfPages, page_rows: pd.DataFrame, title: str) -> None:
    figure, axis = plt.subplots(figsize=(16.54, 11.69))
    axis.axis("off")
    axis.set_title(title, fontsize=13)
    table = axis.table(
        cellText=[[wrap_cell_text(value) for value in row] for row in page_rows.astype(str).to_numpy().tolist()],
        colLabels=list(page_rows.columns),
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1, 1.4)
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def write_parameter_report_pdf(
    checkpoint_path: Path,
    output_path: Path,
    bad_threshold: float = DEFAULT_BAD_THRESHOLD,
) -> Path:
    rows = varied_parameter_rows(build_parameter_rows(checkpoint_path, bad_threshold))
    with PdfPages(output_path) as pdf:
        for start in range(0, max(len(rows), 1), ROWS_PER_PAGE):
            page_rows = rows[start:start + ROWS_PER_PAGE]
            draw_table_page(pdf, page_rows, "Varied parameters: bad vs good candidates")
    return Path(output_path)
