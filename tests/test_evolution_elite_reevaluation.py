"""Elite re-evaluation: 1-fold evolution search, 3-fold elite final pick.

Run with a torch stub on PYTHONPATH where torch is unavailable; synthetic
100-row data only, no real training.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupShuffleSplit

from src.utils import ECat, HierarchicalGASearchCV


class TinyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, arch="modernbert_seq", quality=0):
        self.arch = arch
        self.quality = quality

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), int(self.quality) % 2, dtype=int)


def _score(model, X, y):
    return float(model.quality)


def test_elites_rescored_on_three_folds_and_drive_final_pick(capsys):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"value": rng.normal(size=100)})
    y = pd.Series(rng.integers(0, 2, size=100))
    groups = pd.Series(np.repeat(np.arange(20), 5))
    search = HierarchicalGASearchCV(
        estimator=TinyClassifier(),
        param_grid={"quality": ECat([0, 1, 2, 3])},
        cv=GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        scoring=_score,
        population_size=10,
        generations=1,
        tournament_size=2,
        mutation_probability=0.02,
        elitism=True,
        refit=True,
        verbose=1,
        n_jobs=1,
        elite_reevaluation_folds=3,
        elite_reevaluation_count=3,
    )
    search.fit(X, y, groups=groups)
    results = search.elite_reevaluation_results_
    assert 1 <= len(results) <= 3
    assert all(row["search_folds"] == 1 for row in results)
    assert all(row["elite_folds"] == 3 for row in results)
    assert all(len(row["elite_fold_scores"]) == 3 for row in results)
    # Final pick is the elite winner (highest quality gene), refit done.
    assert search.best_params_["quality"] == 3
    assert search.best_score_ == search.elite_best_score_ == 3.0
    assert hasattr(search, "best_estimator_")
    out = capsys.readouterr().out
    assert "[Elite re-evaluation" in out
    assert "final pick" in out


def test_notebook_evolution_config():
    root = Path(__file__).resolve().parents[1]
    for relative in ("notebooks/multibranch.ipynb",
                     "notebooks/evolution_chain/multibranch-evolution.ipynb"):
        notebook = json.loads((root / relative).read_text())
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        assert "population_size = 10" in source
        assert "generations = 12" in source
        assert "tournament_size = 2" in source
        assert "mutation_probability = 0.02" in source
        assert "n_splits = 1" in source
        assert "evolution_max_candidate_seconds = 150" in source
        assert "evolution_max_extraction_seconds = 150" in source
        assert "elite_reevaluation_folds = 3" in source
        assert "'estimator__early_stopping_patience': ECat([1])" in source
        assert "'estimator__epochs': ECat([50])" in source
        assert "'estimator__lr_scheduler_type': ECat(['cosine'])" in source
        expected_lr = ("EFloat(5e-6, 2.5e-4" if "evolution_chain" in relative
                       else "EFloat(1e-6, 1e-3")
        assert f"'estimator__learning_rate': {expected_lr}" in source
        # Bayes patience unchanged.
        assert "'estimator__early_stopping_patience': Categorical([5])" in source
