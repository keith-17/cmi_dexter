import json
from pathlib import Path

import numpy as np

from src.search_analysis_utils import (
    collect_search_candidate_records,
    plot_search_population_analysis,
    summarize_search_population,
)


def evolution_results():
    return {
        "params": [
            {"estimator__arch": "Conv1d"},
            {"estimator__arch": "modernbert_seq"},
            {"estimator__arch": "Conv1d"},
            {"estimator__arch": "Conv1d"},
            {"estimator__arch": "se_resnet_bigru"},
        ],
        "mean_test_score": np.array([0.70, -1.0, 0.75, 0.75, 0.72]),
        "candidate_generation": [0, 0, 1, 2, 2],
        "candidate_position": [1, 2, 1, 1, 2],
        "candidate_cached": [False, False, False, True, False],
        "candidate_extraction_stopped": [[False], [True], [False], [False], [False]],
        "candidate_fit_stopped": [[False], [False], [True], [False], [False]],
    }


def test_collect_evolution_records_marks_failed_cached_and_timeouts():
    records = collect_search_candidate_records(evolution_results(), "evo")
    assert [record["group"] for record in records] == [0, 0, 1, 2, 2]
    assert records[1]["failed"] is True
    assert records[1]["failure_reason"] == "extraction timeout"
    assert records[2]["failure_reason"] == "fit timeout"
    assert records[3]["cached"] is True
    summary = summarize_search_population(records, "evo")
    assert summary["candidate_count"] == 5
    assert summary["failed_count"] == 1
    assert summary["cached_count"] == 1
    assert summary["unique_scored_count"] == 3
    assert summary["best_score"] == 0.75
    assert summary["architecture"]["Conv1d"]["count"] == 2


def test_plot_evolution_population_analysis_writes_png(tmp_path):
    records = collect_search_candidate_records(evolution_results(), "evo")
    output_path = tmp_path / "evolution_population_analysis.png"
    result = plot_search_population_analysis(
        records,
        search_mode="evo",
        elite_results=[
            {"candidate_index": 2, "search_score": 0.75, "elite_mean_score": 0.74},
            {"candidate_index": 4, "search_score": 0.72, "elite_mean_score": -0.41},
        ],
        holdout_score=0.73,
        output_path=output_path,
    )
    assert result == output_path
    assert output_path.stat().st_size > 0


def test_collect_and_plot_bayes_iterations(tmp_path):
    results = {
        "params": [
            {"estimator__arch": "Conv1d"},
            {"estimator__arch": "modernbert_seq"},
            {"estimator__arch": "Conv1d"},
        ],
        "mean_test_score": np.array([0.68, -1.0, 0.74]),
        "candidate_extraction_stopped": [[False], [True], [False]],
        "candidate_fit_stopped": [[False], [False], [False]],
    }
    records = collect_search_candidate_records(results, "bayes")
    assert [record["group"] for record in records] == [1, 2, 3]
    assert records[1]["failed"] is True
    output_path = tmp_path / "bayes_population_analysis.png"
    result = plot_search_population_analysis(
        records, search_mode="bayes", holdout_score=0.72, output_path=output_path
    )
    assert result == output_path
    assert output_path.stat().st_size > 0


def test_notebooks_wire_population_analysis():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "notebooks/multibranch.ipynb",
        "notebooks/evolution_chain/multibranch-evolution.ipynb",
    ):
        notebook = json.loads((root / relative).read_text())
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        assert "from search_analysis_utils import" in source
        assert "collect_search_candidate_records" in source
        assert "plot_search_population_analysis" in source
        assert "elite_reevaluation_results_" in source
        assert "population_analysis.png" in source


def test_evolution_visualisations_write_png_and_pdf(tmp_path):
    from src.search_analysis_utils import plot_evolution_visualisations

    results = evolution_results()
    results["mean_fit_time"] = np.array([100.0, 200.0, 150.0, 150.0, 300.0])
    results["std_test_score"] = np.array([0.01, 0.0, 0.02, 0.02, 0.03])
    records = collect_search_candidate_records(results, "evo")
    paths = plot_evolution_visualisations(records, tmp_path)
    assert set(paths) == {"pedigree", "diversity_takeover", "pareto_times"}
    for figure_paths in paths.values():
        assert figure_paths["png"].stat().st_size > 0
        assert figure_paths["pdf"].stat().st_size > 0
