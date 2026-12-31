import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ensemble_cache_utils import align_probabilities, cached_member_probabilities, greedy_probability_ensemble


class CountingClassifier:
    def __init__(self, probabilities, classes):
        self.probabilities = probabilities
        self.classes_ = np.asarray(classes, dtype=object)
        self.calls = 0
        self.batch_size = 32

    def predict_proba(self, frame):
        self.calls += 1
        return self.probabilities


def test_cached_member_probabilities_predicts_once_and_aligns_classes(tmp_path):
    classifier = CountingClassifier(np.array([[0.2, 0.8], [0.7, 0.3]], dtype=np.float32), ["b", "a"])
    classifiers = {"member": classifier}
    first, first_timings = cached_member_probabilities(
        classifiers, object(), ["a", "b"], tmp_path, ["s1", "s2"], max_workers=1
    )
    second, second_timings = cached_member_probabilities(
        classifiers, object(), ["a", "b"], tmp_path, ["s1", "s2"], max_workers=1
    )
    assert classifier.calls == 1
    assert classifier.batch_size == 32
    assert np.allclose(first["member"], [[0.8, 0.2], [0.3, 0.7]])
    assert np.allclose(second["member"], first["member"])
    assert first_timings["member"]["cache_hit"] is False
    assert second_timings["member"]["cache_hit"] is True


def test_greedy_probability_ensemble_uses_cached_logs():
    probabilities = {
        "good": np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32),
        "bad": np.array([[0.4, 0.6], [0.6, 0.4]], dtype=np.float32),
    }
    members, score, blended = greedy_probability_ensemble(
        probabilities, np.array([0, 1]), max_steps=4
    )
    assert members == ["good"]
    assert score == 1.0
    assert np.allclose(blended.sum(axis=1), 1.0)


def test_align_probabilities_fills_missing_classes():
    aligned = align_probabilities(np.array([[1.0]], dtype=np.float32), ["a"], ["a", "b"])
    assert np.allclose(aligned, [[1.0, 0.0]])
