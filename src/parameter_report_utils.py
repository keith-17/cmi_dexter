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
# Page budget in wrapped-text line units. Rows are paginated by their
# expanded height, not by a fixed row count, so a row carrying many
# candidates gets a taller record instead of clipped/overlapping text.
PAGE_HEIGHT_UNITS = 58.0
HEADER_HEIGHT_UNITS = 2.2
ROW_PADDING_UNITS = 0.7
COLUMN_WRAP_WIDTHS = {
    "parameter": 30,
    "best_candidate": 24,
    "bad_candidates": 40,
    "bad_total": 9,
    "good_candidates": 44,
    "good_total": 9,
    "best_mean": 11,
    "worst_mean": 11,
    "verdict": 32,
    "pruning_from_to": 36,
}
DEFAULT_WRAP_WIDTH = 32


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


def wrap_cell_text(value: object, width: int = DEFAULT_WRAP_WIDTH) -> str:
    text = str(value) if str(value) else "-"
    wrapped_lines = textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False)
    return "\n".join(wrapped_lines) or "-"


def wrap_row_cells(row: dict) -> list:
    return [wrap_cell_text(value, COLUMN_WRAP_WIDTHS.get(column, DEFAULT_WRAP_WIDTH)) for column, value in row.items()]


def cell_line_count(cell_text: str) -> int:
    return cell_text.count("\n") + 1


def row_height_units(wrapped_cells: list) -> float:
    tallest_cell_lines = max(cell_line_count(cell) for cell in wrapped_cells)
    return tallest_cell_lines + ROW_PADDING_UNITS


def wrapped_page_cells(page_rows: pd.DataFrame) -> list:
    return [wrap_row_cells(row) for row in page_rows.to_dict("records")]


def paginate_parameter_rows(rows: pd.DataFrame) -> list:
    pages = []
    current_page_start = 0
    current_page_height = HEADER_HEIGHT_UNITS
    wrapped_rows = wrapped_page_cells(rows)
    for row_index, wrapped_cells in enumerate(wrapped_rows):
        row_height = row_height_units(wrapped_cells)
        page_is_full = current_page_height + row_height > PAGE_HEIGHT_UNITS
        if page_is_full and row_index > current_page_start:
            pages.append(rows[current_page_start:row_index])
            current_page_start = row_index
            current_page_height = HEADER_HEIGHT_UNITS
        current_page_height += row_height
    pages.append(rows[current_page_start:])
    return pages


def column_width_fractions(columns: list) -> list:
    wrap_widths = [COLUMN_WRAP_WIDTHS.get(column, DEFAULT_WRAP_WIDTH) for column in columns]
    total_width = sum(wrap_widths)
    return [width / total_width for width in wrap_widths]


def set_table_row_heights(table, wrapped_rows: list, column_count: int) -> None:
    row_heights = [HEADER_HEIGHT_UNITS] + [row_height_units(cells) for cells in wrapped_rows]
    total_height = sum(row_heights)
    for row_index, row_height in enumerate(row_heights):
        for column_index in range(column_count):
            table[(row_index, column_index)].set_height(row_height / total_height)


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
    wrapped_rows = wrapped_page_cells(page_rows)
    table = axis.table(
        cellText=wrapped_rows,
        colLabels=[wrap_cell_text(column, COLUMN_WRAP_WIDTHS.get(column, DEFAULT_WRAP_WIDTH)) for column in page_rows.columns],
        colWidths=column_width_fractions(list(page_rows.columns)),
        bbox=[0, 0, 1, 1],
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    set_table_row_heights(table, wrapped_rows, len(page_rows.columns))
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def write_parameter_report_pdf(
    checkpoint_path: Path,
    output_path: Path,
    bad_threshold: float = DEFAULT_BAD_THRESHOLD,
) -> Path:
    rows = varied_parameter_rows(build_parameter_rows(checkpoint_path, bad_threshold))
    pages = paginate_parameter_rows(rows)
    with PdfPages(output_path) as pdf:
        for page_number, page_rows in enumerate(pages, start=1):
            title = f"Varied parameters: bad vs good candidates (page {page_number}/{len(pages)})"
            draw_table_page(pdf, page_rows, title)
    return Path(output_path)
