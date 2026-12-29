import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fold_time_utils import fold_time_zones, plot_fold_time_distribution


def test_fold_time_zones_count_actual_folds():
    zones = fold_time_zones([7.0, 11.0, 14.5, 15.2])
    assert [zone["count"] for zone in zones] == [1, 1, 1, 1]
    assert zones[0]["label"] == "Fast"
    assert zones[-1]["label"] == "Over cap"


def test_plot_fold_time_distribution_writes_png(tmp_path):
    output_path = tmp_path / "fold-times.png"
    result = plot_fold_time_distribution(
        fold_times_minutes=[7.0, 11.0, 14.5, 15.2],
        budget_stopped=[False, False, True, False],
        budget_minutes=15.0,
        output_path=output_path,
    )
    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
