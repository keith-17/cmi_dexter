import json

from src.parameter_report_utils import (
    build_parameter_rows,
    paginate_parameter_rows,
    row_height_units,
    varied_parameter_rows,
    wrap_row_cells,
    write_parameter_report_pdf,
)


def write_checkpoint(path):
    checkpoint = {
        "keys": ["estimator__use_ema", "estimator__branch_units"],
        "params": [
            {"estimator__use_ema": True, "estimator__branch_units": 800},
            {"estimator__use_ema": False, "estimator__branch_units": 100},
            {"estimator__use_ema": True, "estimator__branch_units": 100},
            {"estimator__use_ema": False, "estimator__branch_units": 800},
        ],
        "y_obs": [-0.80, -0.50, -0.60, -0.75],
    }
    path.write_text(json.dumps(checkpoint))


def test_rows_aggregate_good_bad_and_boolean_keep_open(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json"
    write_checkpoint(checkpoint_path)
    rows = build_parameter_rows(checkpoint_path, bad_threshold=0.71)
    ema_row = rows.loc[rows["parameter"] == "estimator__use_ema"].to_dict("records")[0]
    assert ema_row["bad_total"] == 2
    assert ema_row["good_total"] == 2
    assert "Keep open" in ema_row["verdict"]


def test_row_height_expands_with_many_candidates():
    short_cells = wrap_row_cells({"parameter": "arch", "good_candidates": "a x2"})
    long_cells = wrap_row_cells(
        {"parameter": "rotation_modes", "good_candidates": ", ".join(f"value_{index} x3" for index in range(30))}
    )
    assert row_height_units(long_cells) > row_height_units(short_cells) * 3


def test_pagination_splits_tall_rows_across_pages(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json"
    write_checkpoint(checkpoint_path)
    rows = varied_parameter_rows(build_parameter_rows(checkpoint_path))
    pages = paginate_parameter_rows(rows)
    assert sum(len(page) for page in pages) == len(rows)


def test_pdf_written(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.json"
    output_path = tmp_path / "report.pdf"
    write_checkpoint(checkpoint_path)
    write_parameter_report_pdf(checkpoint_path, output_path)
    assert output_path.read_bytes()[:4] == b"%PDF"
