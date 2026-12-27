import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from src.utils import ECat, EFloat, HierarchicalGASearchCV


class TinyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, arch="modernbert_seq", learning_rate=1e-5, band=(0.5, 20)):
        self.arch = arch
        self.learning_rate = learning_rate
        self.band = band

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_seed_population_clipped_to_pruned_space():
    space = {
        "arch": ECat(["modernbert_seq", "transformer_gru"]),
        "learning_rate": EFloat(5e-7, 6e-5, prior="log-uniform"),
        "band": ECat([(0.5, 20), (2, 50)]),
    }
    seeds = [
        {"arch": "coord_temp_cnn_mhsa", "learning_rate": 1e-6, "band": [0.5, 20]},
        {"arch": "transformer_gru", "learning_rate": 1e-4, "band": [2, 50]},
    ]
    search = HierarchicalGASearchCV(
        estimator=TinyClassifier(),
        param_grid=space,
        population_size=2,
        generations=0,
        initial_population=seeds,
        refit=False,
        verbose=0,
    )
    X = pd.DataFrame({"a": range(20)})
    y = np.array([0, 1] * 10)
    search.fit(X, y)
    params = search.cv_results_["params"]
    assert params[0]["arch"] in ("modernbert_seq", "transformer_gru")
    assert params[0]["band"] == (0.5, 20)
    assert params[1]["learning_rate"] == 6e-5
