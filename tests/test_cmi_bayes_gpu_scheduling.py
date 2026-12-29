import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import utils


class _ConcurrentFoldEstimator(BaseEstimator):
    active = 0
    max_active = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def fit(self, X, y):
        cls = type(self)
        with cls.lock:
            cls.active += 1
            cls.max_active = max(cls.max_active, cls.active)
        try:
            cls.barrier.wait(timeout=5)
        finally:
            with cls.lock:
                cls.active -= 1
        return self


class _DeviceRecordingEstimator(BaseEstimator):
    seen_devices = []
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def __init__(self, value=0, device="auto"):
        self.value = value
        self.device = device

    def fit(self, X, y):
        cls = type(self)
        cls.barrier.wait(timeout=5)
        with cls.lock:
            cls.seen_devices.append(self.device)
        return self


class _OneFold:
    def split(self, X, y, groups=None):
        yield np.array([0, 1]), np.array([2, 3])


def _constant_score(model, X_val, y_val):
    return 0.5


def _sample_distinct_ga_candidate(search, space, rng):
    index = getattr(search, "_gpu_test_candidate_index", 0)
    search._gpu_test_candidate_index = index + 1
    return {"value": index + 1}


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for GPU scheduling tests")
class BayesGpuSchedulingTests(unittest.TestCase):
    def test_multiple_splits_parallelize_folds_and_single_split_parallelizes_candidates(self):
        self.assertEqual(utils._gpu_parallel_plan(-1, 4, 3), (4, True, False))
        self.assertEqual(utils._gpu_parallel_plan(-1, 4, 1), (4, False, True))
        self.assertEqual(utils._gpu_parallel_plan(-1, 1, 3), (1, False, False))

    def test_two_cv_folds_run_concurrently_on_fold_workers(self):
        _ConcurrentFoldEstimator.active = 0
        _ConcurrentFoldEstimator.max_active = 0
        _ConcurrentFoldEstimator.barrier = threading.Barrier(2)
        X = pd.DataFrame({"value": np.arange(4)})
        y = pd.Series([0, 1, 0, 1])
        splits = [
            (np.array([0, 1]), np.array([2, 3])),
            (np.array([2, 3]), np.array([0, 1])),
        ]

        with patch.object(utils, "candidate_error", return_value=None):
            scores, _, fold_times, fold_budget_stopped = utils._evaluate_candidate_cv(
                _ConcurrentFoldEstimator(), {}, X, y, None, None,
                _constant_score,
                fold_splits=splits,
                fold_devices=("cuda:0", "cuda:1"),
            )

        self.assertEqual(scores, [0.5, 0.5])
        self.assertEqual(len(fold_times), 2)
        self.assertEqual(fold_budget_stopped, [False, False])
        self.assertEqual(_ConcurrentFoldEstimator.max_active, 2)

    def test_grid_search_assigns_one_fold_candidate_to_each_available_gpu(self):
        _DeviceRecordingEstimator.seen_devices = []
        _DeviceRecordingEstimator.barrier = threading.Barrier(3)
        X = pd.DataFrame({"value": np.arange(4)})
        y = pd.Series([0, 1, 0, 1])
        search = utils.MultiBranchSearchCV(
            _DeviceRecordingEstimator(),
            search_spaces={"value": [1, 2, 3]},
            cv=_OneFold(),
            scoring=_constant_score,
            refit=False,
            n_jobs=-1,
            search_mode="grid",
        )

        with patch.object(utils, "candidate_error", return_value=None), \
                patch.object(utils.torch.cuda, "is_available", return_value=True), \
                patch.object(utils.torch.cuda, "device_count", return_value=3), \
                patch.object(utils.torch.cuda, "set_device"):
            search.fit(X, y)

        self.assertEqual(set(_DeviceRecordingEstimator.seen_devices), {
            "cuda:0", "cuda:1", "cuda:2",
        })
        self.assertEqual(len(search.cv_results_["params"]), 3)

    def test_evolutionary_search_assigns_concurrent_candidates_to_available_gpus(self):
        _DeviceRecordingEstimator.seen_devices = []
        _DeviceRecordingEstimator.barrier = threading.Barrier(2)
        search = utils.MultiBranchGASearchCV(
            _DeviceRecordingEstimator(),
            param_space={"value": utils.ECat([1, 2])},
            cv=_OneFold(),
            scoring=_constant_score,
            population_size=2,
            generations=0,
            refit=False,
            random_state=42,
            n_jobs=-1,
        )

        with patch.object(utils.MultiBranchGASearchCV, "_sample_individual", _sample_distinct_ga_candidate), \
                patch.object(utils, "candidate_error", return_value=None), \
                patch.object(utils.torch.cuda, "is_available", return_value=True), \
                patch.object(utils.torch.cuda, "device_count", return_value=2), \
                patch.object(utils.torch.cuda, "set_device"):
            search.fit(pd.DataFrame({"value": np.arange(4)}), pd.Series([0, 1, 0, 1]))

        self.assertEqual(set(_DeviceRecordingEstimator.seen_devices), {"cuda:0", "cuda:1"})
        self.assertEqual(len(search.cv_results_["params"]), 2)


if __name__ == "__main__":
    unittest.main()
