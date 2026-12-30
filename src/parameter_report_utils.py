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
    "elite_candidate": 24,
    "censored_total": 10,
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


def checkpoint_scores(checkpoint: dict) -> list:
    """Candidate scores from a Bayes or evolution checkpoint.

    Bayes checkpoints store y_obs as the negated score (skopt minimises);
    evolution checkpoints store scores directly. A score of -1 is the
    error/censoring penalty in both.
    """
    if "scores" in checkpoint:
        return [float(score) for score in checkpoint["scores"]]
    return [-float(value) for value in checkpoint["y_obs"]]


def checkpoint_keys(checkpoint: dict) -> list:
    """Parameter names in notebook order."""
    if checkpoint.get("keys"):
        return list(checkpoint["keys"])
    keys = []
    for params in checkpoint["params"]:
        for key in params:
            if key not in keys:
                keys.append(key)
    return keys


def censored_flags(checkpoint: dict, scores: list) -> list:
    """True where a candidate never scored (extraction cap / error -1)."""
    stopped = checkpoint.get("candidate_extraction_stopped") or []
    flags = []
    for index, score in enumerate(scores):
        extraction_stopped = False
        if index < len(stopped):
            value = stopped[index]
            extraction_stopped = any(value) if isinstance(value, (list, tuple)) else bool(value)
        flags.append(bool(extraction_stopped or score <= -1.0))
    return flags


def parameter_pool(parameter: str) -> str:
    if "__augmentor__" in parameter:
        return "Augmentor"
    if "__signal_descriptors__" in parameter:
        return "Extractor signal descriptors"
    if "__extractor__" in parameter:
        return "Extractor (excluding signal descriptors)"
    return "Estimator: architecture and training"


def boolean_verdict(values: list, scores: list, bad_threshold: float, censored: list = None) -> str:
    censored = censored or [False] * len(scores)
    scored = [(v, s) for v, s, c in zip(values, scores, censored) if not c]
    if {format_value(v) for v, _ in scored} != {"True", "False"}:
        return ""
    bad_values = {format_value(v) for v, s in scored if s < bad_threshold}
    good_values = {format_value(v) for v, s in scored if s >= bad_threshold}
    means = mean_score_by_value([v for v, _ in scored], [s for _, s in scored])
    lean = max(means, key=means.get)
    if bad_values == {"True", "False"} and good_values == {"True", "False"}:
        return f"Keep open - inclusive (True or False; leans {lean})"
    if len(good_values) == 1:
        return f"Keep {next(iter(good_values))} (only value in good pool)"
    return f"Keep open - inclusive (True or False; leans {lean})"


def verdict_for_parameter(values: list, scores: list, bad_threshold: float, censored: list = None) -> str:
    boolean_text = boolean_verdict(values, scores, bad_threshold, censored)
    if boolean_text:
        return boolean_text
    censored = censored or [False] * len(scores)
    scored_values = [v for v, c in zip(values, censored) if not c]
    scored_scores = [s for s, c in zip(scores, censored) if not c]
    means = mean_score_by_value(scored_values, scored_scores)
    counts = Counter(format_value(v) for v in scored_values)
    best_value = max(means, key=means.get)
    worst_value = min(means, key=means.get)
    if counts[best_value] < 3:
        return f"Weak - best mean is a near-singleton (n={counts[best_value]}), do not prune on it"
    if means[best_value] - means[worst_value] < 0.01:
        return "Weak/neutral - keep open"
    if counts[best_value] >= 10 and means[best_value] - means[worst_value] >= 0.02:
        return f"Keep {best_value}"
    return f"Lean {best_value} (n={counts[best_value]}), keep range open"


def build_parameter_row(parameter: str, checkpoint: dict, bad_threshold: float,
                        elite_params: dict = None) -> dict:
    values = [params.get(parameter) for params in checkpoint["params"]]
    scores = checkpoint_scores(checkpoint)
    censored = censored_flags(checkpoint, scores)
    bad_values = [v for v, s, c in zip(values, scores, censored) if not c and s < bad_threshold]
    good_values = [v for v, s, c in zip(values, scores, censored) if not c and s >= bad_threshold]
    scored_values = [v for v, c in zip(values, censored) if not c]
    scored_scores = [s for s, c in zip(scores, censored) if not c]
    means = mean_score_by_value(scored_values, scored_scores)
    counts = Counter(format_value(v) for v in scored_values)
    best_value = max(means, key=means.get)
    worst_value = min(means, key=means.get)
    best_index = max((i for i, c in enumerate(censored) if not c), key=lambda i: scores[i])
    elite_value = (elite_params or {}).get(parameter, values[best_index])
    return {
        "parameter": parameter,
        "best_candidate": format_value(values[best_index]),
        "elite_candidate": format_value(elite_value),
        "bad_candidates": aggregate_values(bad_values),
        "bad_total": len(bad_values),
        "good_candidates": aggregate_values(good_values),
        "good_total": len(good_values),
        "censored_total": sum(censored),
        "best_mean": f"{best_value} {means[best_value]:.3f} (n{counts[best_value]})",
        "worst_mean": f"{worst_value} {means[worst_value]:.3f} (n{counts[worst_value]})",
        "verdict": verdict_for_parameter(values, scores, bad_threshold, censored),
        "distinct_values": len({format_value(value) for value in values}),
        "pruning_from_to": pruning_for_parameter(parameter, len({format_value(value) for value in values})),
    }


def build_parameter_rows(checkpoint_path: Path, bad_threshold: float = DEFAULT_BAD_THRESHOLD,
                         elite_params: dict = None) -> pd.DataFrame:
    checkpoint = load_checkpoint(checkpoint_path)
    rows = [build_parameter_row(key, checkpoint, bad_threshold, elite_params)
            for key in checkpoint_keys(checkpoint)]
    return pd.DataFrame(rows)


def varied_parameter_rows(rows: pd.DataFrame) -> pd.DataFrame:
    varied = rows.loc[rows["distinct_values"] > 1]
    return varied.drop(columns=["distinct_values"]).reset_index(drop=True)


def report_summary_lines(checkpoint: dict, search_mode: str, bad_threshold: float) -> list:
    scores = checkpoint_scores(checkpoint)
    censored = censored_flags(checkpoint, scores)
    bad_count = sum(1 for s, c in zip(scores, censored) if not c and s < bad_threshold)
    good_count = sum(1 for s, c in zip(scores, censored) if not c and s >= bad_threshold)
    keys = checkpoint_keys(checkpoint)
    varied = [k for k in keys
              if len({format_value(params.get(k)) for params in checkpoint["params"]}) > 1]
    best_score = max(s for s, c in zip(scores, censored) if not c)
    lines = [
        f"Search mode: {search_mode}. Candidates: {len(scores)}. "
        f"Scored: {len(scores) - sum(censored)}. Bad (below {bad_threshold}): {bad_count}. "
        f"Good ({bad_threshold} or above): {good_count}. "
        f"Censored (-1, extraction cap or error, in neither pool): {sum(censored)}.",
        f"Best search score: {best_score:.4f}. Means are confounded, not causal: "
        "candidates share lineages/settings and short training budgets, so read "
        "repeated patterns, not singletons, and retest finalists at a minimum "
        "of 20 epochs before hard pruning.",
        "",
        "Parameter pools (total / varied / constant-untested):",
    ]
    for pool_name in ["Augmentor", "Extractor (excluding signal descriptors)",
                      "Extractor signal descriptors", "Estimator: architecture and training"]:
        pool_keys = [k for k in keys if parameter_pool(k) == pool_name]
        pool_varied = [k for k in pool_keys if k in varied]
        lines.append(f"- {pool_name}: {len(pool_keys)} / {len(pool_varied)} / "
                     f"{len(pool_keys) - len(pool_varied)}")
    lines.append(f"- Total: {len(keys)} / {len(varied)} / {len(keys) - len(varied)}")
    lines.append("")
    lines.append("Boolean rule: where both True and False appear in both the bad and "
                 "good pools, the verdict is Keep open - inclusive (True or False).")
    return lines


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


def draw_summary_page(pdf: PdfPages, title: str, lines: list) -> None:
    figure, axis = plt.subplots(figsize=(16.54, 11.69))
    axis.axis("off")
    axis.set_title(title, fontsize=15, loc="left")
    axis.text(0.01, 0.95, "\n".join(textwrap.fill(line, 150) if line else ""
                                    for line in lines),
              transform=axis.transAxes, fontsize=10, va="top", family="monospace")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def write_parameter_report(
    checkpoint_path: Path,
    output_dir: Path,
    search_mode: str = "evo",
    elite_params: dict = None,
    bad_threshold: float = DEFAULT_BAD_THRESHOLD,
) -> dict:
    """Write parameter_report.pdf and parameter_report.md into output_dir.

    Works for Bayes checkpoints (keys/params/y_obs) and evolution
    checkpoints (params/scores/candidate_extraction_stopped). Censored
    candidates (-1) are reported separately, never in bad/good pools.
    """
    checkpoint = load_checkpoint(checkpoint_path)
    rows = varied_parameter_rows(
        build_parameter_rows(checkpoint_path, bad_threshold, elite_params))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    title = f"CMI multibranch {search_mode} parameter report"
    summary_lines = report_summary_lines(checkpoint, search_mode, bad_threshold)

    pdf_path = output_dir / "parameter_report.pdf"
    pages = paginate_parameter_rows(rows)
    with PdfPages(pdf_path) as pdf:
        draw_summary_page(pdf, title, summary_lines)
        for page_number, page_rows in enumerate(pages, start=1):
            page_title = (f"Varied parameters in notebook order: bad vs good "
                          f"(page {page_number}/{len(pages)})")
            draw_table_page(pdf, page_rows, page_title)

    md_path = output_dir / "parameter_report.md"
    md_lines = [f"# {title}", ""] + summary_lines + ["",
                "## Varied parameters in notebook order", ""]
    columns = list(rows.columns)
    md_lines.append("| " + " | ".join(columns) + " |")
    md_lines.append("|" + "---|" * len(columns))
    for record in rows.to_dict("records"):
        md_lines.append("| " + " | ".join(
            str(record[column]).replace("|", "\\|") for column in columns) + " |")
    md_path.write_text("\n".join(md_lines) + "\n")
    return {"pdf": pdf_path, "md": md_path}


def write_parameter_report_pdf(
    checkpoint_path: Path,
    output_path: Path,
    bad_threshold: float = DEFAULT_BAD_THRESHOLD,
) -> Path:
    result = write_parameter_report(
        checkpoint_path, Path(output_path).parent, bad_threshold=bad_threshold)
    if result["pdf"] != Path(output_path):
        Path(output_path).write_bytes(result["pdf"].read_bytes())
    return Path(output_path)
