"""Cached, parallel ensemble probability helpers.

Member probabilities are computed once per holdout, aligned to one class
order, and stored as compressed ``.npz`` files.  Greedy selection then works
only from cached log-probabilities, so it never re-runs extraction or model
inference.  Parallel member prediction shares the process-wide per-sensor
extraction cache in :mod:`utils`.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def align_probabilities(
    probabilities: np.ndarray,
    source_classes: Sequence[str],
    target_classes: Sequence[str],
) -> np.ndarray:
    """Align probability columns to ``target_classes``, filling missing with 0."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    aligned = np.zeros((len(probabilities), len(target_classes)), dtype=np.float32)
    target_index = {str(name): index for index, name in enumerate(target_classes)}
    for source_index, class_name in enumerate(source_classes):
        if str(class_name) in target_index:
            aligned[:, target_index[str(class_name)]] = probabilities[:, source_index]
    row_sums = aligned.sum(axis=1, keepdims=True)
    return np.divide(aligned, row_sums, out=aligned, where=row_sums > 0)


def _cache_key(member_name: str, sequence_ids: Sequence[str], classes: Sequence[str]) -> str:
    payload = json.dumps(
        {"member": member_name, "sequence_ids": [str(value) for value in sequence_ids],
         "classes": [str(value) for value in classes]},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _predict_member(
    member_name: str,
    classifier: Any,
    frame: Any,
    classes: Sequence[str],
    cache_directory: Path,
    sequence_ids: Sequence[str],
    inference_batch_size: int,
) -> Tuple[str, np.ndarray, Dict[str, Any]]:
    started = time.time()
    cache_path = cache_directory / f"{member_name}_{_cache_key(member_name, sequence_ids, classes)}.npz"
    if cache_path.exists():
        with np.load(cache_path) as cached:
            probabilities = np.asarray(cached["probabilities"], dtype=np.float32)
        return member_name, probabilities, {
            "seconds": time.time() - started, "cache_hit": True, "cache_path": str(cache_path)
        }
    original_batch_size = getattr(classifier, "batch_size", None)
    try:
        if original_batch_size is not None:
            classifier.batch_size = max(int(original_batch_size), int(inference_batch_size))
        raw_probabilities = classifier.predict_proba(frame)
    finally:
        if original_batch_size is not None:
            classifier.batch_size = original_batch_size
    probabilities = align_probabilities(raw_probabilities, list(classifier.classes_), classes)
    cache_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        probabilities=probabilities,
        sequence_ids=np.asarray([str(value) for value in sequence_ids]),
        classes=np.asarray([str(value) for value in classes]),
    )
    return member_name, probabilities, {
        "seconds": time.time() - started, "cache_hit": False, "cache_path": str(cache_path)
    }


def cached_member_probabilities(
    classifiers: Mapping[str, Any],
    frame: Any,
    classes: Sequence[str],
    cache_directory: Any,
    sequence_ids: Sequence[str],
    max_workers: int = 2,
    inference_batch_size: int = 256,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
    """Predict/cache every member once, in parallel where requested."""
    cache_path = Path(cache_directory)
    probabilities: Dict[str, np.ndarray] = {}
    timings: Dict[str, Dict[str, Any]] = {}
    workers = max(1, min(int(max_workers), len(classifiers)))
    if workers == 1:
        for member_name, classifier in classifiers.items():
            name, member_probabilities, timing = _predict_member(
                member_name, classifier, frame, classes, cache_path, sequence_ids,
                inference_batch_size,
            )
            probabilities[name] = member_probabilities
            timings[name] = timing
        return probabilities, timings
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _predict_member, member_name, classifier, frame, classes, cache_path,
                sequence_ids, inference_batch_size,
            ): member_name
            for member_name, classifier in classifiers.items()
        }
        for future in as_completed(futures):
            name, member_probabilities, timing = future.result()
            probabilities[name] = member_probabilities
            timings[name] = timing
    return probabilities, timings


def _normalised_geometric_blend(log_probabilities: List[np.ndarray]) -> np.ndarray:
    blended_logs = np.mean(log_probabilities, axis=0)
    blended_logs = blended_logs - blended_logs.max(axis=1, keepdims=True)
    blended = np.exp(blended_logs)
    return (blended / blended.sum(axis=1, keepdims=True)).astype(np.float32)


def _accuracy_score(truth_indices: np.ndarray, predicted_indices: np.ndarray) -> float:
    return float(np.mean(predicted_indices == truth_indices))


def greedy_probability_ensemble(
    probabilities: Mapping[str, np.ndarray],
    truth_indices: np.ndarray,
    score_function: Callable[[np.ndarray], float] = None,
    max_steps: int = 8,
) -> Tuple[List[str], float, np.ndarray]:
    """Greedy selection with replacement from cached log-probabilities only."""
    truth_indices = np.asarray(truth_indices)
    if score_function is None:
        score_function = partial(_accuracy_score, truth_indices)
    log_probabilities = {
        name: np.log(np.clip(np.asarray(values, dtype=np.float64), 1e-12, 1.0))
        for name, values in probabilities.items()
    }
    selected_members: List[str] = []
    best_score = -1.0
    best_probabilities = None
    for _step in range(max_steps):
        trial_best_name = None
        trial_best_score = -1.0
        trial_best_probabilities = None
        for member_name in probabilities:
            trial_members = selected_members + [member_name]
            trial_probabilities = _normalised_geometric_blend(
                [log_probabilities[name] for name in trial_members]
            )
            trial_score = float(score_function(trial_probabilities.argmax(axis=1)))
            if trial_score > trial_best_score:
                trial_best_name = member_name
                trial_best_score = trial_score
                trial_best_probabilities = trial_probabilities
        if trial_best_score <= best_score:
            break
        selected_members.append(trial_best_name)
        best_score = trial_best_score
        best_probabilities = trial_best_probabilities
    return selected_members, best_score, best_probabilities
