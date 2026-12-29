"""Evolution RAM bounds: bounded speed cache, checkpoint, RAM guard.

Run with a torch stub on PYTHONPATH where torch is unavailable; these
tests never train a model.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from src import utils
from src.utils import ECat, HierarchicalGASearchCV


class TinyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, arch="modernbert_seq"):
        self.arch = arch

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def _chunks(value):
    return {"branches": {"imu": np.full((2, 3), value, dtype=np.float32)},
            "channel_names": {"imu": ["acc_x"]}}


def test_speed_cache_evicts_oldest_beyond_limit(monkeypatch):
    monkeypatch.setattr(utils, "SPEED_CACHE_MAX_ENTRIES", 3)
    utils._clear_speed_cache()
    for index in range(5):
        utils._cache_put(f"key-{index}", _chunks(float(index)))
    assert utils._speed_cache_size() == 3
    assert utils._cache_get("key-0", "raw") is None
    assert utils._cache_get("key-1", "raw") is None
    assert utils._cache_get("key-4", "raw") is not None
    utils._clear_speed_cache()


def test_speed_cache_get_refreshes_recency(monkeypatch):
    monkeypatch.setattr(utils, "SPEED_CACHE_MAX_ENTRIES", 2)
    utils._clear_speed_cache()
    utils._cache_put("old", _chunks(1.0))
    utils._cache_put("newer", _chunks(2.0))
    assert utils._cache_get("old", "raw") is not None
    utils._cache_put("newest", _chunks(3.0))
    assert utils._cache_get("newer", "raw") is None
    assert utils._cache_get("old", "raw") is not None
    utils._clear_speed_cache()


def test_cached_arrays_isolated_from_caller_mutation():
    utils._clear_speed_cache()
    original = _chunks(1.0)
    utils._cache_put("iso", original)
    original["branches"]["imu"][:] = 99.0
    fetched = utils._cache_get("iso", "raw")
    assert fetched["branches"]["imu"].flags.writeable is False
    refetched = utils._cache_get("iso", "raw")
    assert float(refetched["branches"]["imu"][0, 0]) == 1.0
    utils._clear_speed_cache()


def test_ram_guard_clears_cache_when_available_ram_low(monkeypatch):
    utils._clear_speed_cache()
    utils._cache_put("guarded", _chunks(1.0))
    monkeypatch.setattr(utils, "_ram_status_gb", lambda: (1.0, 0.5))
    cleared = utils._guard_ram_before_candidate("test", min_available_gb=2.0)
    assert cleared is True
    assert utils._speed_cache_size() == 0


def test_ram_guard_keeps_cache_when_ram_healthy(monkeypatch):
    utils._clear_speed_cache()
    utils._cache_put("healthy", _chunks(1.0))
    monkeypatch.setattr(utils, "_ram_status_gb", lambda: (1.0, 8.0))
    cleared = utils._guard_ram_before_candidate("test", min_available_gb=2.0)
    assert cleared is False
    assert utils._speed_cache_size() == 1
    utils._clear_speed_cache()


def test_evolution_checkpoint_written_after_every_candidate(tmp_path, capsys):
    checkpoint_path = tmp_path / "evolution_checkpoint.json"
    search = HierarchicalGASearchCV(
        estimator=TinyClassifier(),
        param_grid={"arch": ECat(["modernbert_seq", "transformer_gru"])},
        population_size=2,
        generations=1,
        refit=False,
        verbose=1,
        checkpoint_path=str(checkpoint_path),
    )
    X = pd.DataFrame({"a": range(20)})
    y = np.array([0, 1] * 10)
    search.fit(X, y, groups=np.arange(20))
    payload = json.loads(checkpoint_path.read_text())
    assert payload["generations"] == [0, 0, 1, 1]
    assert len(payload["params"]) == 4
    assert len(payload["scores"]) == 4
    assert payload["best_score"] == max(payload["scores"])
    assert payload["best_params"] in payload["params"]
    log = capsys.readouterr().out
    assert "[RAM gen 0/1 | cand 1/2]" in log
    assert "[RAM gen 1/1 | cand 2/2]" in log
