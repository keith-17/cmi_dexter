"""Part A: two evolution caps (extraction 150s + training 150s), candidate
time distribution graphs, and per-candidate cache-stat logging.

Synthetic data only; no real training beyond a 1-epoch tiny fit.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fold_time_utils import (  # noqa: E402
    collect_candidate_time_series,
    plot_candidate_time_distributions,
    plot_time_distribution,
)
from src import utils  # noqa: E402
from src.utils import (  # noqa: E402
    ExtractionTimeoutError,
    MultiBranchTSAIClassifier,
    MultiModalSequenceExtractor,
    SignalDescriptorOptions,
    TabularMultiModalClassifier,
    check_extraction_deadline,
    extraction_deadline_context,
    format_speed_cache_delta,
    speed_cache_stats_delta,
    speed_cache_stats_snapshot,
    summarise_speed_cache_delta,
)


def make_extractor(**overrides):
    params = {
        "signal_descriptors": SignalDescriptorOptions(
            motion_stats="basic", power_branches="thm|tof"),
        "static_backend": None,
        "window_seconds": 0.5,
        "orientation_features": True,
        "thermal_features": True,
    }
    params.update(overrides)
    return MultiModalSequenceExtractor(**params)


def make_frame():
    return utils.make_synthetic_cmi_df(
        n_subjects=2, sequences_per_subject=2, n_timesteps=60)


def make_labels(frame):
    return frame[["sequence_id", "subject", "bfrb", "gesture"]].copy()


# ---------------------------------------------------------------------------
# Cooperative extraction deadline
# ---------------------------------------------------------------------------

def test_extraction_deadline_raises_dedicated_error_and_resets():
    with extraction_deadline_context(0.01):
        check_extraction_deadline("before sleep")
        time.sleep(0.03)
        with pytest.raises(ExtractionTimeoutError) as raised:
            check_extraction_deadline("after sleep")
    assert raised.value.cap_seconds == pytest.approx(0.01)
    assert raised.value.elapsed_seconds >= 0.01
    assert raised.value.stage == "after sleep"
    # Context cleared afterwards: no deadline, no raise.
    check_extraction_deadline("outside context")
    # None cap preserves Bayes/default semantics: never raises.
    with extraction_deadline_context(None):
        time.sleep(0.01)
        check_extraction_deadline("uncapped")


def test_extraction_deadline_nested_context_restores_outer():
    with extraction_deadline_context(60.0):
        with extraction_deadline_context(0.001):
            time.sleep(0.01)
            with pytest.raises(ExtractionTimeoutError):
                check_extraction_deadline("inner")
        check_extraction_deadline("outer restored")


def test_extractor_checks_deadline_between_raw_pieces(monkeypatch):
    frame = make_frame()
    original = MultiModalSequenceExtractor._compute_branch_entry

    def slow_branch(self, *args, **kwargs):
        time.sleep(0.03)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        MultiModalSequenceExtractor, "_compute_branch_entry", slow_branch)
    utils._clear_speed_cache()
    with extraction_deadline_context(0.01):
        with pytest.raises(ExtractionTimeoutError):
            make_extractor().raw_chunks(frame)
    utils._clear_speed_cache()


# ---------------------------------------------------------------------------
# Estimator caps: censored candidate, attributes, cache delta
# ---------------------------------------------------------------------------

def test_main_estimator_extraction_cap_censors_candidate(monkeypatch):
    frame = make_frame()
    original = MultiModalSequenceExtractor.raw_chunks

    def slow_raw(extractor, values):
        time.sleep(0.05)
        return original(extractor, values)

    monkeypatch.setattr(MultiModalSequenceExtractor, "raw_chunks", slow_raw)
    classifier = MultiBranchTSAIClassifier(
        extractor=make_extractor(),
        epochs=1,
        max_candidate_seconds=150,
        max_extraction_seconds=0.01,
        invalid_candidate_policy="penalize",
        invalid_candidate_score=-1.0,
        verbose=1,
    )
    classifier.fit(frame, make_labels(frame))
    assert classifier.fit_failed_
    assert classifier.extraction_timed_out_
    assert classifier.extraction_cap_seconds_ == pytest.approx(0.01)
    assert classifier.training_cap_seconds_ == 150
    assert classifier.extraction_seconds_ >= 0.01
    assert classifier.total_seconds_ >= classifier.extraction_seconds_
    assert "ExtractionTimeoutError" in classifier.fit_error_
    # Censored: score is the invalid score, below every completed score (>= 0).
    assert classifier.score(frame, make_labels(frame)) == -1.0
    assert isinstance(classifier.cache_stats_delta_, dict)
    utils._clear_speed_cache()


def test_main_estimator_extraction_cap_raise_policy(monkeypatch):
    frame = make_frame()
    original = MultiModalSequenceExtractor.raw_chunks

    def slow_raw(extractor, values):
        time.sleep(0.03)
        return original(extractor, values)

    monkeypatch.setattr(MultiModalSequenceExtractor, "raw_chunks", slow_raw)
    classifier = MultiBranchTSAIClassifier(
        extractor=make_extractor(),
        epochs=1,
        max_extraction_seconds=0.001,
        invalid_candidate_policy="raise",
    )
    with pytest.raises(ExtractionTimeoutError):
        classifier.fit(frame, make_labels(frame))
    assert classifier.extraction_timed_out_
    utils._clear_speed_cache()


def test_estimator_default_extraction_cap_is_none():
    classifier = MultiBranchTSAIClassifier()
    assert classifier.max_extraction_seconds is None
    assert classifier.get_params()["max_extraction_seconds"] is None
    classifier.set_params(max_extraction_seconds=150)
    assert classifier.max_extraction_seconds == 150
    tabular = TabularMultiModalClassifier()
    assert tabular.max_extraction_seconds is None
    tabular.set_params(max_extraction_seconds=150)
    assert tabular.max_extraction_seconds == 150


def test_tabular_extraction_cap_censors_candidate(monkeypatch):
    frame = make_frame()
    original = MultiModalSequenceExtractor.raw_chunks

    def slow_raw(extractor, values):
        time.sleep(0.05)
        return original(extractor, values)

    monkeypatch.setattr(MultiModalSequenceExtractor, "raw_chunks", slow_raw)
    classifier = TabularMultiModalClassifier(
        extractor=make_extractor(),
        estimator=DummyClassifier(strategy="prior"),
        max_candidate_seconds=150,
        max_extraction_seconds=0.01,
    )
    classifier.fit(frame, make_labels(frame))
    assert classifier.fit_failed_
    assert classifier.extraction_timed_out_
    assert classifier.extraction_cap_seconds_ == pytest.approx(0.01)
    assert classifier.score(frame, make_labels(frame)) == -1.0
    utils._clear_speed_cache()


def test_tabular_within_caps_records_times_and_cache_delta(capsys):
    frame = make_frame()
    utils._clear_speed_cache()
    classifier = TabularMultiModalClassifier(
        extractor=make_extractor(),
        estimator=DummyClassifier(strategy="prior"),
        max_candidate_seconds=150,
        max_extraction_seconds=150,
    )
    classifier.fit(frame, make_labels(frame))
    assert not classifier.fit_failed_
    assert not classifier.extraction_timed_out_
    assert classifier.extraction_seconds_ > 0
    assert classifier.fit_seconds_ >= 0
    assert classifier.total_seconds_ == pytest.approx(
        classifier.extraction_seconds_ + classifier.fit_seconds_)
    summary = summarise_speed_cache_delta(classifier.cache_stats_delta_)
    assert summary["misses"] > 0
    assert summary["hits"] >= 0
    assert "evictions" in summary and "bypassed_oversize" in summary
    utils._clear_speed_cache()


# ---------------------------------------------------------------------------
# Cache-stat helpers
# ---------------------------------------------------------------------------

def test_speed_cache_snapshot_delta_and_format():
    before = speed_cache_stats_snapshot()
    utils._cache_get("definitely-missing-key", "unit_probe")
    utils._cache_put("unit-probe-key", {"columns": {"a": np.zeros(3)}})
    utils._cache_get("unit-probe-key", "unit_probe")
    after = speed_cache_stats_snapshot()
    delta = speed_cache_stats_delta(before, after)
    assert delta["unit_probe_miss"] == 1
    assert delta["unit_probe_hit"] == 1
    summary = summarise_speed_cache_delta(delta)
    assert summary["hits"] == 1 and summary["misses"] == 1
    assert summary["by_kind"]["unit_probe"] == {"hit": 1, "miss": 1}
    text = format_speed_cache_delta(delta)
    assert "hits=1" in text and "misses=1" in text
    assert "evictions=" in text and "bypassed=" in text
    utils._clear_speed_cache()


# ---------------------------------------------------------------------------
# Fold evaluation: extraction timeout scores error_score, timing recorded
# ---------------------------------------------------------------------------

class _ExtractionTimeoutEstimator(ClassifierMixin, BaseEstimator):
    def __init__(self, quality=0):
        self.quality = quality

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fit_failed_ = True
        self.fit_error_ = "ExtractionTimeoutError: extraction exceeded cap"
        self.extraction_timed_out_ = True
        self.extraction_seconds_ = 151.0
        self.extraction_cap_seconds_ = 150.0
        self.training_budget_elapsed_seconds_ = 0.0
        self.training_cap_seconds_ = 150.0
        self.timed_out_ = False
        return self

    def score(self, X, y, sample_weight=None):
        return -1.0


def test_fold_extraction_timeout_is_error_score_not_zero(monkeypatch):
    monkeypatch.setattr(utils, "candidate_error", lambda *a, **k: None)
    X = pd.DataFrame({"value": np.arange(20, dtype=float)})
    y = pd.Series([0, 1] * 10)
    splits = [(np.arange(16), np.arange(16, 20))]
    scores, elapsed, fold_times, stopped, details = utils._evaluate_candidate_cv(
        _ExtractionTimeoutEstimator(), {}, X, y, None, None,
        lambda model, X_va, y_va: model.score(X_va, y_va),
        error_score=-1.0, fold_splits=splits)
    assert scores == [-1.0]
    assert stopped == [True]
    assert details[0]["extraction_timed_out"] is True
    assert details[0]["extraction_seconds"] == pytest.approx(151.0)
    assert details[0]["extraction_cap_seconds"] == pytest.approx(150.0)
    assert np.isnan(details[0]["fit_seconds"])
    assert details[0]["total_seconds"] == pytest.approx(151.0)
    assert "cache_stats_delta" in details[0]
    assert "speed_cache_bytes" in details[0]


# ---------------------------------------------------------------------------
# Distribution graphs
# ---------------------------------------------------------------------------

def test_plot_time_distribution_writes_png_seconds_and_minutes(tmp_path):
    seconds_path = tmp_path / "extraction.png"
    result = plot_time_distribution(
        [12.0, 40.0, 90.0, 149.0, 151.0],
        cap_seconds=150.0,
        title="Extraction time per candidate",
        x_label="Extraction time",
        stopped=[False, False, False, False, True],
        output_path=seconds_path,
    )
    assert result == seconds_path
    assert seconds_path.stat().st_size > 0

    minutes_path = tmp_path / "total.png"
    plot_time_distribution(
        [60.0, 180.0, 299.0, 305.0],
        cap_seconds=300.0,
        title="Total time per candidate",
        x_label="Total time (extraction + training)",
        output_path=minutes_path,
    )
    assert minutes_path.stat().st_size > 0

    with pytest.raises(ValueError):
        plot_time_distribution([], cap_seconds=150.0,
                               output_path=tmp_path / "empty.png")
    with pytest.raises(ValueError):
        plot_time_distribution([float("nan")], cap_seconds=150.0,
                               output_path=tmp_path / "nan.png")


def test_plot_candidate_time_distributions_writes_three_pngs(tmp_path):
    paths = plot_candidate_time_distributions(
        extraction_seconds=[10.0, 80.0, 151.0],
        fit_seconds=[20.0, 140.0, float("nan")],
        total_seconds=[30.0, 220.0, 151.0],
        extraction_stopped=[False, False, True],
        fit_stopped=[False, True, False],
        output_dir=tmp_path,
    )
    assert paths["extraction"].name == "extraction_time_distribution.png"
    assert paths["fit"].name == "fit_time_distribution.png"
    assert paths["total"].name == "total_time_distribution.png"
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0


def test_collect_candidate_time_series_from_cv_results():
    cv_results = {
        "candidate_extraction_times": [[10.0], [151.0], [float("nan")]],
        "candidate_fit_times": [[20.0], [float("nan")], [float("nan")]],
        "candidate_total_times": [[30.0], [151.0], [float("nan")]],
        "candidate_extraction_stopped": [[False], [True], [False]],
        "candidate_fit_stopped": [[False], [False], [False]],
        "fold_times": [[35.0], [160.0], [float("nan")]],
    }
    series = collect_candidate_time_series(cv_results)
    assert series["extraction_seconds"][:2] == [10.0, 151.0]
    assert series["fit_seconds"][0] == 20.0
    assert series["total_seconds"][:2] == [30.0, 151.0]
    assert series["extraction_stopped"][:2] == [False, True]
    # Old checkpoints without the new keys fall back to fold_times as total.
    legacy = collect_candidate_time_series({"fold_times": [[61.0], [122.0]]})
    assert legacy["total_seconds"] == [61.0, 122.0]
    assert legacy["extraction_seconds"] == []


# ---------------------------------------------------------------------------
# GA: timing in cv_results_/checkpoint, per-generation graphs, cache log
# ---------------------------------------------------------------------------

class _TimedTinyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, quality=0, max_candidate_seconds=150,
                 max_extraction_seconds=150):
        self.quality = quality
        self.max_candidate_seconds = max_candidate_seconds
        self.max_extraction_seconds = max_extraction_seconds

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fit_failed_ = False
        self.extraction_seconds_ = 10.0 + float(self.quality)
        self.extraction_cap_seconds_ = self.max_extraction_seconds
        self.extraction_timed_out_ = False
        self.training_budget_elapsed_seconds_ = 20.0
        self.training_cap_seconds_ = self.max_candidate_seconds
        self.timed_out_ = False
        utils._cache_get("ga-probe-missing", "ga_probe")
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_ga_records_candidate_times_and_generation_graphs(tmp_path, capsys):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"value": rng.normal(size=100)})
    y = pd.Series(rng.integers(0, 2, size=100))
    groups = pd.Series(np.repeat(np.arange(20), 5))
    checkpoint = tmp_path / "evolution_checkpoint.json"
    search = utils.HierarchicalGASearchCV(
        estimator=_TimedTinyClassifier(),
        param_grid={
            "quality": utils.ECat([0, 1, 2, 3]),
            "max_candidate_seconds": utils.ECat([150]),
            "max_extraction_seconds": utils.ECat([150]),
        },
        cv=GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        scoring=lambda model, X_va, y_va: float(model.quality),
        population_size=4,
        generations=1,
        tournament_size=2,
        mutation_probability=0.02,
        elitism=True,
        refit=True,
        verbose=1,
        n_jobs=1,
        checkpoint_path=str(checkpoint),
        candidate_time_plot_dir=str(tmp_path),
    )
    search.fit(X, y, groups=groups)
    results = search.cv_results_
    assert len(results["candidate_extraction_times"]) == len(results["params"])
    assert len(results["candidate_fit_times"]) == len(results["params"])
    assert len(results["candidate_total_times"]) == len(results["params"])
    assert results["candidate_fit_times"][0] == [20.0]
    saved = json.loads(checkpoint.read_text())
    assert "candidate_extraction_times" in saved
    assert "candidate_total_times" in saved
    for name in ("extraction_time_distribution.png",
                 "fit_time_distribution.png",
                 "total_time_distribution.png"):
        assert (tmp_path / name).exists(), name
    out = capsys.readouterr().out
    assert "[candidate time]" in out
    assert "t_extract=" in out and "cache hits=" in out
    assert "[GA gen 0 cache]" in out or "[GA gen 1 cache]" in out
    assert "peak" in out.lower() or "process_peak" in out


# ---------------------------------------------------------------------------
# Notebook wiring: evolution 150/150, Bayes 900/uncapped
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("relative", [
    "notebooks/multibranch.ipynb",
    "notebooks/evolution_chain/multibranch-evolution.ipynb",
])
def test_notebook_two_caps_wiring(relative):
    notebook = json.loads((ROOT / relative).read_text())
    cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]
             if cell.get("cell_type") == "code"]
    source = "\n".join(cells)
    assert "max_candidate_seconds = 900" in source
    assert "evolution_max_candidate_seconds = 150" in source
    assert "evolution_max_extraction_seconds = 150" in source
    assert "max_candidate_seconds = 300" not in source
    grid = next(cell for cell in cells if "GRID_PARAM_SPACE = {" in cell)
    bayes = next(cell for cell in cells if "BAYESIAN_PARAM_SPACE" in cell
                 and "Categorical([max_candidate_seconds])" in cell)
    evo = next(cell for cell in cells if "EVOLUTIONARY_PARAM_SPACE = {" in cell)
    assert "'estimator__max_candidate_seconds': [max_candidate_seconds]" in grid
    assert "'estimator__max_extraction_seconds': [None]" in grid
    assert "'estimator__max_candidate_seconds': Categorical([max_candidate_seconds])" in bayes
    assert "'estimator__max_extraction_seconds': Categorical([None])" in bayes
    assert "'estimator__max_candidate_seconds': ECat([evolution_max_candidate_seconds])" in evo
    assert "'estimator__max_extraction_seconds': ECat([evolution_max_extraction_seconds])" in evo
    # Final graphs wired from cv_results_, existing fold graph kept.
    assert "plot_fold_time_distribution" in source
    assert "plot_candidate_time_distributions" in source
    assert "collect_candidate_time_series" in source
    assert "candidate_time_plot_dir" in source
    # Notebook rules: no defs/lambdas introduced.
    assert "\ndef " not in source and "lambda" not in source
