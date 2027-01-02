"""utils.py -- child multi-branch PyTorch & unified search layer built on ``base_utils``.

Inherits all Honeycomb parent classes, shared physics, pluggable domain feature
cells, real open-source feature backends, modular scientific signal descriptors,
augmentation adapter, and evolutionary descriptors directly from ``base_utils``:

  - ``MultiModalSequenceExtractor(BaseSequenceExtractor)``  (child of ``HoneycombBase``)
  - ``TSAugmentor(BaseAugmentor)``                          (child of ``HoneycombBase``)
  - ``MultiBranchTSAIClassifier(BaseSequenceClassifier)``   (PyTorch multi-branch neural child)
  - ``MultiBranchGASearchCV(BaseGASearchCV)``               (aliased as ``GASearchCV``)
  - ``MultiBranchSearchCV(BaseSearchCV)``                   (GPU-aware grid/Bayesian search)
"""
from __future__ import annotations

import ast
import gc
import hashlib
import functools
import itertools
import json
import math
import os
import shutil
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.spatial.transform import Rotation
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ParameterGrid, ParameterSampler
from sklearn.preprocessing import LabelEncoder

import torch
from torch import nn

try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    PYMOO_AVAILABLE = True
except ImportError:
    NonDominatedSorting = None
    PYMOO_AVAILABLE = False
try:
    from deap import base as deap_base
    from deap import creator as deap_creator
    from deap import tools as deap_tools
    DEAP_AVAILABLE = True
except ImportError:
    deap_base = deap_creator = deap_tools = None
    DEAP_AVAILABLE = False
try:
    import cma
    CMA_AVAILABLE = True
except ImportError:
    cma = None
    CMA_AVAILABLE = False
try:
    import novelty_evolution_utils as _novelty
    NOVELTY_AVAILABLE = True
except ImportError:  # pragma: no cover - dataset snapshot without the module
    _novelty = None
    NOVELTY_AVAILABLE = False

# ---------------------------------------------------------------------------
# Speed layer (23 Dec 2026, Keith points 1,2,3,5,6,9,10,16,22 only)
# 2/9: FP16 AMP on CUDA + cudnn autotune. Guarded: CPU/no-CUDA = plain FP32.
# ---------------------------------------------------------------------------
import contextlib as _contextlib
import contextvars as _contextvars
import threading as _threading
from collections import OrderedDict as _OrderedDict

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True  # point 9

def _amp_enabled(device) -> bool:
    return torch.cuda.is_available() and torch.device(device).type == "cuda"

def _autocast(device):
    """FP16 autocast on CUDA, no-op elsewhere (point 2). Loss stays FP32 via cast at call site."""
    if _amp_enabled(device):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return _contextlib.nullcontext()

def _grad_scaler(device):
    if _amp_enabled(device):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.amp.GradScaler("cuda", enabled=False)

def _sanitise_fp32(t):
    """FP32 sanitise before AMP: no NaN/inf, clamp inside FP16 range (<65504)."""
    return torch.nan_to_num(t.float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)

# Point 3: module-level per-sensor caches (extractors are cloned per
# candidate, so an instance cache would never hit). Raw extraction is cached
# per branch (imu = acc+rotation, thm, tof) and static features per source /
# descriptor branch / domain family, so changing one sensor setting reuses
# the other sensors. Cached arrays are frozen and shared without copying;
# mutation raises instead of poisoning the cache. Bounded by entry count
# and total bytes with LRU eviction (29 Dec 2026: evolution v6 died RAM OOM
# because the old whole-candidate cache grew without eviction; v8 then
# re-extracted every sensor whenever any extractor gene changed).
_SPEED_CACHE: "_OrderedDict[str, Any]" = _OrderedDict()
_SPEED_CACHE_SIZES: Dict[str, int] = {}
_SPEED_CACHE_BYTES = 0
_SPEED_CACHE_LOCK = _threading.RLock()
SPEED_CACHE_MAX_ENTRIES = max(1, int(os.environ.get("CMI_SPEED_CACHE_MAX_ENTRIES", "128")))
SPEED_CACHE_MAX_BYTES = int(float(os.environ.get("CMI_SPEED_CACHE_MAX_GB", "6")) * (1024 ** 3))
SPEED_CACHE_STATS: Dict[str, int] = {"evictions": 0, "bypassed_oversize": 0}
CACHE_VERSION = "speed-v6-caps-parallel-2026-12-29"  # bump invalidates cache keys + stale Bayes checkpoints

# Cooperative extraction deadline: thread-local so two GPU candidate workers
# have independent caps. Checks occur between branches/static pieces; a
# single piece can overrun until next check, actual elapsed is logged.
_EXTRACTION_DEADLINE = _contextvars.ContextVar("extraction_deadline", default=None)
class ExtractionTimeoutError(TimeoutError):
    def __init__(self, cap_seconds, elapsed_seconds, stage):
        self.cap_seconds=float(cap_seconds); self.elapsed_seconds=float(elapsed_seconds); self.stage=str(stage)
        super().__init__(f"extraction exceeded {self.cap_seconds:.3f}s cap at {self.stage}: {self.elapsed_seconds:.3f}s")
@_contextlib.contextmanager
def extraction_deadline_context(cap_seconds):
    token=_EXTRACTION_DEADLINE.set(None if cap_seconds is None else (time.monotonic(),float(cap_seconds)))
    try: yield
    finally: _EXTRACTION_DEADLINE.reset(token)
def check_extraction_deadline(stage="extraction"):
    value=_EXTRACTION_DEADLINE.get()
    if value is None: return
    started_at,cap=value; elapsed=time.monotonic()-started_at
    if elapsed>cap: raise ExtractionTimeoutError(cap,elapsed,stage)
def speed_cache_stats_snapshot():
    with _SPEED_CACHE_LOCK: return dict(SPEED_CACHE_STATS)
def speed_cache_stats_delta(before,after):
    keys=set(before)|set(after)
    return {key:int(after.get(key,0))-int(before.get(key,0)) for key in sorted(keys)}
def summarise_speed_cache_delta(delta):
    hits=sum(value for key,value in delta.items() if key.endswith("_hit"))
    misses=sum(value for key,value in delta.items() if key.endswith("_miss"))
    by_kind={}
    for key,value in delta.items():
        if key.endswith("_hit") or key.endswith("_miss"):
            kind=key.rsplit("_",1)[0]; by_kind.setdefault(kind,{"hit":0,"miss":0})[key.rsplit("_",1)[1]]=int(value)
    total=hits+misses
    return {"hits":int(hits),"misses":int(misses),"hit_rate":(hits/total if total else 0.0),"by_kind":by_kind,"evictions":int(delta.get("evictions",0)),"bypassed_oversize":int(delta.get("bypassed_oversize",0))}
def format_speed_cache_delta(delta):
    summary=summarise_speed_cache_delta(delta)
    kinds=" ".join(f"{kind}:{values['hit']}h/{values['miss']}m" for kind,values in sorted(summary["by_kind"].items()))
    return (f"cache hits={summary['hits']} misses={summary['misses']} hit_rate={summary['hit_rate']:.1%} "
            f"evictions={summary['evictions']} bypassed={summary['bypassed_oversize']} "
            f"cache_bytes={_speed_cache_bytes()} {kinds}").strip()
# Bounded global extraction parallelism across candidate workers. Default
# leaves CPU for training/data staging; env override for Kaggle tuning.
EXTRACTION_MAX_WORKERS=max(1,int(os.environ.get("CMI_EXTRACTION_MAX_WORKERS",str(max(1,min(2,os.cpu_count() or 2))))))
_EXTRACTION_WORKER_SEMAPHORE=_threading.BoundedSemaphore(EXTRACTION_MAX_WORKERS)
for _thread_variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_variable,"1")
try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except Exception:
    pass

def _compute_branch_entry_bounded(extractor, work_df, groups, sequence_layouts, starts_by_sequence, rates, branch_name):
    with _EXTRACTION_WORKER_SEMAPHORE:
        check_extraction_deadline(f"raw branch {branch_name}")
        return extractor._compute_branch_entry(branch_name, work_df, groups, sequence_layouts, starts_by_sequence, rates)

def _stable_repr(obj: Any) -> str:
    if isinstance(obj, Mapping):
        return "{" + ",".join(f"{k!r}:{_stable_repr(obj[k])}" for k in sorted(obj, key=str)) + "}"
    if isinstance(obj, (list, tuple)):
        return "(" + ",".join(_stable_repr(v) for v in obj) + ")"
    if isinstance(obj, np.ndarray):
        return f"ndarray{obj.shape}{obj.dtype}:{hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()}"
    return repr(obj)

def _hash_parts(parts: Sequence[Any]) -> str:
    digest = hashlib.blake2b(digest_size=20)
    for part in parts:
        if isinstance(part, np.ndarray):
            array = np.ascontiguousarray(part)
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(memoryview(array).cast("B"))
        else:
            digest.update(_stable_repr(part).encode())
        digest.update(b"|")
    return digest.hexdigest()

def _frame_fingerprint(X: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(list(X.columns)).encode()); h.update(str(X.shape).encode())
    h.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    return h.hexdigest()

def _column_digest(X: pd.DataFrame, column: str) -> bytes:
    series = X[column]
    digest = hashlib.blake2b(digest_size=20)
    digest.update(_stable_repr((column, str(series.dtype), len(series))).encode())
    try:
        values = series.to_numpy(copy=False)
    except (TypeError, ValueError):
        values = series.to_numpy(dtype=object)
    if values.dtype == object:
        digest.update(pd.util.hash_pandas_object(series, index=False).to_numpy().tobytes())
    elif values.flags.c_contiguous:
        digest.update(memoryview(values).cast("B"))
    else:
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.digest()

def _columns_fingerprint(X: pd.DataFrame, columns: Sequence[str]) -> str:
    """Content fingerprint of only ``columns`` (missing columns recorded).

    Per-column digests are combined in column order; large blocks hash in
    parallel threads (hashlib releases the GIL on large buffers) with no
    byte copies for contiguous columns.
    """
    present = [column for column in columns if column in X.columns]
    digest = hashlib.blake2b(digest_size=20)
    digest.update(_stable_repr((list(columns), present, len(X))).encode())
    total_bytes = sum(int(X[column].memory_usage(index=False, deep=False))
                      for column in present)
    if len(present) > 8 and total_bytes > 8 * 1024 * 1024:
        workers = min(EXTRACTION_MAX_WORKERS, len(present))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            column_digests = list(executor.map(
                functools.partial(_column_digest,X), present))
    else:
        column_digests = [_column_digest(X, column) for column in present]
    for column_digest in column_digests:
        digest.update(column_digest)
    return digest.hexdigest()

def _array_fingerprint(array: Any) -> str:
    return _hash_parts([np.asarray(array)])

def _chunks_fingerprint(chunks: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(chunks.get("sequence_ids", [])).astype(str).tobytes())
    for group in ("branches", "masks"):
        for k in sorted(chunks.get(group, {})):
            arr = np.ascontiguousarray(chunks[group][k])
            h.update(k.encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    if "present" in chunks:
        h.update(np.ascontiguousarray(chunks["present"]).tobytes())
    return h.hexdigest()

def _freeze_value(value: Any) -> Any:
    """Copy arrays once, freeze them, and copy containers for cache storage."""
    if isinstance(value, np.ndarray):
        frozen = np.array(value, copy=True)
        frozen.flags.writeable = False
        return frozen
    if isinstance(value, dict):
        return {key: _freeze_value(item) for key, item in value.items()
                if key != "_staged"}
    if isinstance(value, list):
        return [_freeze_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    return value

def _shared_value(value: Any) -> Any:
    """Container copy sharing frozen cached arrays (no array copy)."""
    if isinstance(value, dict):
        return {key: _shared_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_shared_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_shared_value(item) for item in value)
    return value

def _value_nbytes(value: Any, seen_ids: Optional[set] = None) -> int:
    if seen_ids is None:
        seen_ids = set()
    if isinstance(value, np.ndarray):
        if id(value) in seen_ids:
            return 0
        seen_ids.add(id(value))
        return int(value.nbytes) + 128
    if isinstance(value, Mapping):
        return 128 + sum(_value_nbytes(item, seen_ids) for item in value.values())
    if isinstance(value, (list, tuple)):
        return 64 + sum(_value_nbytes(item, seen_ids) for item in value)
    return 64

def _copy_chunks(chunks: Dict[str, Any]) -> Dict[str, Any]:
    """Legacy helper: frozen cache copy of a chunk dict."""
    return _freeze_value(chunks)

def _cache_stat(kind: str, hit: bool) -> None:
    stat_key = f"{kind}_{'hit' if hit else 'miss'}"
    SPEED_CACHE_STATS[stat_key] = SPEED_CACHE_STATS.get(stat_key, 0) + 1

def _cache_get(key: str, kind: str):
    with _SPEED_CACHE_LOCK:
        hit = key in _SPEED_CACHE
        _cache_stat(kind, hit)
        if not hit:
            return None
        _SPEED_CACHE.move_to_end(key)  # LRU: a hit makes this entry newest
        return _shared_value(_SPEED_CACHE[key])

def _cache_put(key: str, value: Dict[str, Any]) -> None:
    global _SPEED_CACHE_BYTES
    frozen = _freeze_value(value)
    size = _value_nbytes(frozen)
    with _SPEED_CACHE_LOCK:
        if size > max(1, int(SPEED_CACHE_MAX_BYTES)):
            SPEED_CACHE_STATS["bypassed_oversize"] += 1
            return value
        if key in _SPEED_CACHE:
            _SPEED_CACHE_BYTES -= _SPEED_CACHE_SIZES.pop(key, 0)
        _SPEED_CACHE[key] = frozen
        _SPEED_CACHE_SIZES[key] = size
        _SPEED_CACHE_BYTES += size
        _SPEED_CACHE.move_to_end(key)
        while (len(_SPEED_CACHE) > max(1, int(SPEED_CACHE_MAX_ENTRIES))
               or _SPEED_CACHE_BYTES > max(1, int(SPEED_CACHE_MAX_BYTES))):
            evicted_key, _ = _SPEED_CACHE.popitem(last=False)
            _SPEED_CACHE_BYTES -= _SPEED_CACHE_SIZES.pop(evicted_key, 0)
            SPEED_CACHE_STATS["evictions"] += 1
        return _shared_value(frozen)

def _speed_cache_size() -> int:
    with _SPEED_CACHE_LOCK:
        return len(_SPEED_CACHE)

def _speed_cache_bytes() -> int:
    with _SPEED_CACHE_LOCK:
        return int(_SPEED_CACHE_BYTES)

def _clear_speed_cache() -> None:
    global _SPEED_CACHE_BYTES
    with _SPEED_CACHE_LOCK:
        _SPEED_CACHE.clear()
        _SPEED_CACHE_SIZES.clear()
        _SPEED_CACHE_BYTES = 0

def extraction_cache_fingerprint(params: Mapping[str, Any]) -> str:
    """Fingerprint only extraction genes; model/optimizer genes never invalidate."""
    extraction_items = {}
    for key in sorted(params, key=str):
        name = str(key)
        bare_name = name[len("estimator__"):] if name.startswith("estimator__") else name
        if bare_name.startswith("extractor__") or bare_name == "extractor":
            extraction_items[bare_name] = params[key]
    return _hash_parts([CACHE_VERSION, "extraction-fingerprint", extraction_items])

def speed_cache_fingerprint() -> str:
    """Cheap fingerprint of resident cache keys for checkpoint provenance."""
    with _SPEED_CACHE_LOCK:
        keys = sorted(_SPEED_CACHE)
    return _hash_parts([CACHE_VERSION, keys, _speed_cache_bytes()])

def staged_fold_plan(n_candidates: int, n_folds: int, screen_folds: int = 1,
                     promote_fraction: float = 0.5) -> Dict[str, int]:
    """Fit counts for screen-then-promote multi-fidelity evaluation."""
    candidates = max(0, int(n_candidates))
    folds = max(1, int(n_folds))
    screen = min(folds, max(1, int(screen_folds)))
    promoted = min(candidates, max(1, int(math.ceil(candidates * float(promote_fraction))))) if candidates else 0
    full_fits = candidates * folds
    staged_fits = candidates * screen + promoted * folds
    return {"candidates": candidates, "n_folds": folds, "screen_folds": screen,
            "promoted": promoted, "full_fits": full_fits,
            "staged_fits": staged_fits, "fits_saved": full_fits - staged_fits}

def promoted_candidate_indices(scores: Sequence[float], promote_fraction: float = 0.5,
                               exploration_fraction: float = 0.0,
                               rng: Optional[np.random.Generator] = None) -> List[int]:
    """Top screen scores plus optional random exploration picks, sorted by position."""
    values = np.asarray(scores, dtype=float)
    if not len(values):
        return []
    promote_count = min(len(values), max(1, int(math.ceil(len(values) * float(promote_fraction)))))
    ranked = list(np.argsort(-np.where(np.isfinite(values), values, -np.inf), kind="stable"))
    promoted = ranked[:promote_count]
    exploration_count = int(round(len(values) * float(exploration_fraction)))
    remaining = [index for index in ranked[promote_count:]]
    if exploration_count and remaining:
        generator = rng or np.random.default_rng(42)
        picks = generator.choice(remaining, size=min(exploration_count, len(remaining)), replace=False)
        promoted.extend(int(index) for index in np.atleast_1d(picks))
    return sorted(int(index) for index in promoted)

def _surrogate_feature_matrix(candidates: Sequence[Mapping[str, Any]],
                              reference: Sequence[Mapping[str, Any]]) -> np.ndarray:
    keys = sorted({str(key) for row in reference for key in row})
    columns: List[np.ndarray] = []
    for key in keys:
        reference_values = [row.get(key) for row in reference]
        numeric_values = []
        for value in reference_values:
            try:
                numeric_values.append(float(value))
            except (TypeError, ValueError):
                numeric_values.append(np.nan)
        if np.isfinite(numeric_values).mean() >= 0.8:
            finite = np.asarray(numeric_values, dtype=float)
            fill_value = float(np.nanmedian(finite)) if np.isfinite(finite).any() else 0.0
            candidate_values = []
            for row in candidates:
                try:
                    candidate_values.append(float(row.get(key)))
                except (TypeError, ValueError):
                    candidate_values.append(fill_value)
            values = np.where(np.isfinite(candidate_values), candidate_values, fill_value)
            if np.all(values > 0) and np.nanmax(finite) / max(np.nanmin(finite[finite > 0], initial=1.0), 1e-12) > 100:
                values = np.log10(values)
            columns.append(values.astype(float))
        else:
            categories = sorted({str(value) for value in reference_values})[:16]
            for category in categories:
                columns.append(np.asarray([str(row.get(key)) == category for row in candidates], dtype=float))
    if not columns:
        return np.zeros((len(candidates), 1), dtype=float)
    return np.column_stack(columns)

def select_surrogate_offspring(children: Sequence[Mapping[str, Any]],
                               history_params: Sequence[Mapping[str, Any]],
                               history_scores: Sequence[float], keep_count: int,
                               exploration_fraction: float = 0.2,
                               rng: Optional[np.random.Generator] = None) -> List[Dict[str, Any]]:
    """Rank oversampled offspring with a surrogate; keep exploration picks.

    Predicted scores only discard likely-poor offspring. Selected children
    are still really trained, so surrogate scores never become fitness.
    """
    keep = min(len(children), max(1, int(keep_count)))
    if len(children) <= keep or len(history_params) < 8:
        return [dict(child) for child in children[:keep]]
    history_matrix = _surrogate_feature_matrix(history_params, history_params)
    child_matrix = _surrogate_feature_matrix(children, history_params)
    if child_matrix.shape[1] != history_matrix.shape[1]:
        return [dict(child) for child in children[:keep]]
    model = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=2,
                                n_jobs=1, random_state=42)
    model.fit(history_matrix, np.asarray(history_scores, dtype=float))
    predicted = model.predict(child_matrix)
    selected = promoted_candidate_indices(
        list(predicted), promote_fraction=max(0.0, (keep / len(children)) * (1.0 - float(exploration_fraction))),
        exploration_fraction=float(exploration_fraction) * keep / len(children), rng=rng)
    if len(selected) < keep:
        ranked = list(np.argsort(-predicted, kind="stable"))
        for index in ranked:
            if int(index) not in selected:
                selected.append(int(index))
            if len(selected) >= keep:
                break
    return [dict(children[index]) for index in sorted(selected[:keep])]

def prune_search_space(space: Mapping[str, Any], history_params: Sequence[Mapping[str, Any]],
                       history_scores: Sequence[float], keep_fraction: float = 0.5) -> Dict[str, Any]:
    """Narrow descriptors around the best historical candidates (opt-in)."""
    if not history_params:
        return dict(space)
    keep_count = min(len(history_params), max(1, int(math.ceil(len(history_params) * float(keep_fraction)))))
    ranked = np.argsort(-np.asarray(history_scores, dtype=float), kind="stable")[:keep_count]
    best_rows = [history_params[int(index)] for index in ranked]
    pruned: Dict[str, Any] = {}
    wide_unit_keys = {
        "estimator__branch_filters", "estimator__branch_units",
        "estimator__fusion_units", "estimator__dense_units",
        "estimator__static_units",
    }
    for key, descriptor in space.items():
        if key in wide_unit_keys:
            # Keith: keep branch/fusion/dense/static unit sizes expanded and
            # wide; pruning must not shrink these genotype ranges.
            pruned[key] = descriptor
            continue
        values = [row.get(key) for row in best_rows if key in row]
        choices = getattr(descriptor, "choices", None)
        if choices is not None and values:
            kept_choices = [choice for choice in choices if choice in values]
            pruned[key] = ECat(kept_choices or list(choices))
        elif hasattr(descriptor, "lower") and hasattr(descriptor, "upper") and values:
            numeric = np.asarray([float(value) for value in values], dtype=float)
            lower = max(float(descriptor.lower), float(np.min(numeric)))
            upper = min(float(descriptor.upper), float(np.max(numeric)))
            if isinstance(descriptor, EInt):
                pruned[key] = EInt(int(math.floor(lower)), int(math.ceil(upper)))
            else:
                pruned[key] = EFloat(lower, upper, distribution=getattr(descriptor, "distribution", "uniform"))
        else:
            pruned[key] = descriptor
    return pruned

def maybe_compile_model(model: Any, enabled: bool = False,
                        mode: str = "reduce-overhead", device: Any = "cpu"):
    """Opt-in torch.compile with fallback; returns (model, seconds, error)."""
    if not enabled:
        return model, 0.0, None
    started_at = time.monotonic()
    try:
        compiled = torch.compile(model, mode=str(mode))
        return compiled, time.monotonic() - started_at, None
    except Exception as exc:
        return model, time.monotonic() - started_at, f"{type(exc).__name__}: {exc}"

def build_adam_optimizer(parameters: Any, optimizer_name: str, learning_rate: float,
                         weight_decay: float, device: Any = "cpu",
                         use_fused: bool = False) -> Any:
    """Adam/AdamW, fused only when opted in on CUDA and supported."""
    optimizer_class = torch.optim.AdamW if str(optimizer_name).lower() == "adamw" else torch.optim.Adam
    kwargs: Dict[str, Any] = {"lr": float(learning_rate), "weight_decay": float(weight_decay)}
    if use_fused and _amp_enabled(device):
        try:
            return optimizer_class(parameters, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return optimizer_class(parameters, **kwargs)

def should_abort_hopeless_fold(epoch: int, min_epochs: int, val_loss: float,
                               first_val_loss: Optional[float], loss_factor: float = 2.0,
                               absolute_threshold: Optional[float] = None) -> bool:
    if int(epoch) < max(1, int(min_epochs)) or not np.isfinite(val_loss):
        return False
    if absolute_threshold is not None and float(val_loss) > float(absolute_threshold):
        return True
    return bool(first_val_loss is not None and np.isfinite(first_val_loss)
                and float(val_loss) > float(loss_factor) * max(float(first_val_loss), 1e-12))

def adaptive_patience(base_patience: int, epoch: int, total_epochs: int,
                      enabled: bool = False) -> int:
    patience = max(0, int(base_patience))
    if not enabled or patience <= 1:
        return patience
    if int(epoch) >= max(1, int(total_epochs) // 2):
        return max(1, patience // 2)
    return patience

def _ram_status_gb() -> Tuple[Optional[float], Optional[float]]:
    """(process peak RSS GB, system available RAM GB); None when unknown."""
    process_gb = None
    try:
        import resource
        # ru_maxrss is KiB on Linux, bytes on macOS.
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB (a few million for GB-scale RSS); macOS bytes.
        process_gb = peak / (1024.0 ** 3) if peak > 100_000_000 else peak / (1024.0 ** 2)
    except Exception:
        process_gb = None
    available_gb = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                available_gb = float(line.split()[1]) / (1024.0 ** 2)
                break
    except Exception:
        available_gb = None
    return process_gb, available_gb

def _format_ram_status() -> str:
    process_gb, available_gb = _ram_status_gb()
    process_text = f"{process_gb:.2f}GB" if process_gb is not None else "unknown"
    available_text = f"{available_gb:.2f}GB" if available_gb is not None else "unknown"
    return (f"process_peak={process_text} available={available_text} "
            f"speed_cache_entries={_speed_cache_size()}/{SPEED_CACHE_MAX_ENTRIES} "
            f"speed_cache_gb={_speed_cache_bytes() / (1024 ** 3):.2f}/"
            f"{SPEED_CACHE_MAX_BYTES / (1024 ** 3):.2f}")

def _guard_ram_before_candidate(label: str, min_available_gb: float = 2.0) -> bool:
    """Clear the speed cache before a candidate if free RAM is low.

    Returns True when the cache was cleared. Unknown available RAM (no
    /proc/meminfo) never clears: the bounded LRU is the primary guard.
    """
    _, available_gb = _ram_status_gb()
    if available_gb is None or available_gb >= float(min_available_gb):
        return False
    _clear_speed_cache()
    gc.collect()
    print(f"[RAM guard {label}] available RAM {available_gb:.2f}GB below "
          f"{float(min_available_gb):.2f}GB; speed cache cleared", flush=True)
    return True

# Point 16: Bayes checkpoint write/read (atomic replace).
def _write_bayes_checkpoint(path: str, payload: Mapping[str, Any]) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    def _json_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    tmp.write_text(json.dumps(payload, default=_json_default), encoding="utf-8")
    tmp.replace(p)

def _read_bayes_checkpoint(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Unified Honeycomb Parent Foundation (from base_utils)
# ---------------------------------------------------------------------------

try:
    from .base_utils import (
        ACC_COLUMNS,
        ALGO_VERSION,
        BASE_TO_CANONICAL,
        BUILTIN_WINDOW_CELLS,
        CANONICAL_RATES,
        CANONICAL_TO_LEGACY,
        COUNTER_COL,
        DEFAULT_TOF_INVALID_SENTINELS,
        DESCRIPTOR_CATALOG,
        DESCRIPTOR_SIGNALS,
        DYNAMIC_KINEMATIC_ATOMS,
        EXTENDED_MOTION_ATOMS,
        FEATURE_REGISTRY,
        FEATURE_VERSION,
        GRAVITY,
        HANN_SPECTRAL_ATOMS,
        LEGACY_MOTION_ATOMS,
        LEGACY_TO_CANONICAL,
        MODALITIES,
        MOTION_DESCRIPTOR_MODES,
        PERIODICITY_MODES,
        POWER_BRANCHES,
        QUALITY_MODES,
        ROT_COLUMNS,
        SENSOR_PREFIXES,
        SEQ_COL,
        SPECTRAL_DESCRIPTOR_MODES,
        THM_COLUMNS,
        TOF_COLUMNS,
        TOF_FILL_VALUES,
        TOF_SHAPE,
        TSAUG_AVAILABLE,
        TSFEL_ALL_DOMAINS,
        TSFEL_DEFAULT_FEATURES,
        TSFRESH_PROFILES,
        BaseAugmentor,
        BaseSearchCV,
        BaseSequenceClassifier,
        BaseSequenceExtractor,
        Catch22Backend,
        CrossModalCell,
        DenoisingFilterCell,
        DescriptorCatalogEntry,
        ECat,
        EFloat,
        EInt,
        EventsComplexityCell,
        ExampleMeanCell,
        FeatureBackend,
        FeatureFamilySpec,
        FeatureManifest,
        FeatureManifestEntry,
        FeatureRegistry,
        GASearchCV as BaseGASearchCV,
        HandednessCanonicalizer,
        HoneycombBase,
        IMUWindow,
        InvalidExtractorParams,
        InvalidParams,
        MetricEnvelope,
        MultiScaleCell,
        OrientationPostureCell,
        ProblematicSequenceFilter,
        PhysicsKernel,
        SeglearnBackend,
        SequenceAggregationCell,
        SignalDescriptorCell,
        SignalDescriptorOptions,
        SktimeBackend,
        TSFELBackend,
        TSFlexBackend,
        TSFreshBackend,
        ThermalDynamicsCell,
        ToFSpatialCell,
        ToFTemporalCell,
        TsaugAdapter,
        VibrationMultiaxialCell,
        WindowFeatureCell,
        acf_cadence_estimate,
        acf_dominant_frequency,
        acf_parabolic_fundamental,
        aggregate_window_features_by_sequence,
        angular_distance_rad,
        angular_velocity_body,
        apply_filter_1d_or_2d,
        baevsky_stress_metrics,
        bounded_fill,
        build_quick_results_df_shared,
        build_tsfel_config,
        build_tsfresh_fc_parameters,
        canonicalize_handedness_frame,
        clean_tof_array,
        compute_multiscale_window_summaries,
        compute_tof_block_channels,
        contiguous_runs,
        descriptor_subset_modes,
        detect_peak_anchor_starts,
        detect_upside_down_subjects,
        detrend_values,
        fill_missing_time,
        find_data_root,
        fix_quaternion_continuity,
        format_descriptor_name,
        highpass_zero_phase,
        inactive_descriptor_parameters,
        infer_hold_rate,
        library_available,
        library_status,
        nearest_indices,
        normalize_quaternions,
        nyquist,
        one_sided_psd,
        parse_pipe_modes,
        parse_structured_value,
        positive_rate,
        quaternions_to_euler,
        quaternions_to_rot6d,
        rate_ratio,
        register_feature_family,
        reject_tof_spikes,
        remove_gravity_quaternion,
        require_library,
        resample_array,
        resolve_power_bands,
        sample_balanced_subset,
        seconds_to_samples,
        shift_time,
        summarize_branch_window,
        summarize_imu_window,
        walch_dog_variability,
        window_psd,
        window_starts,
    )
except ImportError:
    from base_utils import (
        ACC_COLUMNS,
        ALGO_VERSION,
        BASE_TO_CANONICAL,
        BUILTIN_WINDOW_CELLS,
        CANONICAL_RATES,
        CANONICAL_TO_LEGACY,
        COUNTER_COL,
        DEFAULT_TOF_INVALID_SENTINELS,
        DESCRIPTOR_CATALOG,
        DESCRIPTOR_SIGNALS,
        DYNAMIC_KINEMATIC_ATOMS,
        EXTENDED_MOTION_ATOMS,
        FEATURE_REGISTRY,
        FEATURE_VERSION,
        GRAVITY,
        HANN_SPECTRAL_ATOMS,
        LEGACY_MOTION_ATOMS,
        LEGACY_TO_CANONICAL,
        MODALITIES,
        MOTION_DESCRIPTOR_MODES,
        PERIODICITY_MODES,
        POWER_BRANCHES,
        QUALITY_MODES,
        ROT_COLUMNS,
        SENSOR_PREFIXES,
        SEQ_COL,
        SPECTRAL_DESCRIPTOR_MODES,
        THM_COLUMNS,
        TOF_COLUMNS,
        TOF_FILL_VALUES,
        TOF_SHAPE,
        TSAUG_AVAILABLE,
        TSFEL_ALL_DOMAINS,
        TSFEL_DEFAULT_FEATURES,
        TSFRESH_PROFILES,
        BaseAugmentor,
        BaseSearchCV,
        BaseSequenceClassifier,
        BaseSequenceExtractor,
        Catch22Backend,
        CrossModalCell,
        DenoisingFilterCell,
        DescriptorCatalogEntry,
        ECat,
        EFloat,
        EInt,
        EventsComplexityCell,
        ExampleMeanCell,
        FeatureBackend,
        FeatureFamilySpec,
        FeatureManifest,
        FeatureManifestEntry,
        FeatureRegistry,
        GASearchCV as BaseGASearchCV,
        HandednessCanonicalizer,
        HoneycombBase,
        IMUWindow,
        InvalidExtractorParams,
        InvalidParams,
        MetricEnvelope,
        MultiScaleCell,
        OrientationPostureCell,
        ProblematicSequenceFilter,
        PhysicsKernel,
        SeglearnBackend,
        SequenceAggregationCell,
        SignalDescriptorCell,
        SignalDescriptorOptions,
        SktimeBackend,
        TSFELBackend,
        TSFlexBackend,
        TSFreshBackend,
        ThermalDynamicsCell,
        ToFSpatialCell,
        ToFTemporalCell,
        TsaugAdapter,
        VibrationMultiaxialCell,
        WindowFeatureCell,
        acf_cadence_estimate,
        acf_dominant_frequency,
        acf_parabolic_fundamental,
        aggregate_window_features_by_sequence,
        angular_distance_rad,
        angular_velocity_body,
        apply_filter_1d_or_2d,
        baevsky_stress_metrics,
        bounded_fill,
        build_quick_results_df_shared,
        build_tsfel_config,
        build_tsfresh_fc_parameters,
        canonicalize_handedness_frame,
        clean_tof_array,
        compute_multiscale_window_summaries,
        compute_tof_block_channels,
        contiguous_runs,
        descriptor_subset_modes,
        detect_peak_anchor_starts,
        detect_upside_down_subjects,
        detrend_values,
        fill_missing_time,
        find_data_root,
        fix_quaternion_continuity,
        format_descriptor_name,
        highpass_zero_phase,
        inactive_descriptor_parameters,
        infer_hold_rate,
        library_available,
        library_status,
        nearest_indices,
        normalize_quaternions,
        nyquist,
        one_sided_psd,
        parse_pipe_modes,
        parse_structured_value,
        positive_rate,
        quaternions_to_euler,
        quaternions_to_rot6d,
        rate_ratio,
        register_feature_family,
        reject_tof_spikes,
        remove_gravity_quaternion,
        require_library,
        resample_array,
        resolve_power_bands,
        sample_balanced_subset,
        seconds_to_samples,
        shift_time,
        summarize_branch_window,
        summarize_imu_window,
        walch_dog_variability,
        window_psd,
        window_starts,
    )

try:
    from .pretraining_ssl_utils import (
        PRETRAINING_MODES,
        PRETRAINING_SOURCES,
        SSL_LOSSES,
        MaskedSSLReconstructionHead,
        PretrainingAndSSLMixin,
        PretrainedMultiBranchTSAIClassifier,
        select_pretraining_sequences,
        transfer_torch_backbone_weights,
    )
except ImportError:
    from pretraining_ssl_utils import (
        PRETRAINING_MODES,
        PRETRAINING_SOURCES,
        SSL_LOSSES,
        MaskedSSLReconstructionHead,
        PretrainingAndSSLMixin,
        PretrainedMultiBranchTSAIClassifier,
        select_pretraining_sequences,
        transfer_torch_backbone_weights,
    )

# Feature-availability flags (derived from canonical features.physics.library_status)
_LIB_STATUS = library_status()
TSFEL_AVAILABLE = _LIB_STATUS["tsfel"]
TSFRESH_AVAILABLE = _LIB_STATUS["tsfresh"]
TSAI_AVAILABLE = _LIB_STATUS["tsai"]
SKOPT_AVAILABLE = _LIB_STATUS["scikit-optimize"]
CATCH22_AVAILABLE = _LIB_STATUS["pycatch22"]
TSFLEX_AVAILABLE = _LIB_STATUS["tsflex"]
SEGLEARN_AVAILABLE = _LIB_STATUS["seglearn"]
SKTIME_AVAILABLE = _LIB_STATUS["sktime"]

try:
    from skopt import BayesSearchCV
    from skopt.space import Categorical as SkCategorical, Integer as SkInteger, Real as SkReal
except Exception:  # pragma: no cover
    BayesSearchCV = SkCategorical = SkInteger = SkReal = None


def _require(flag: bool, name: str, pip: Optional[str] = None) -> None:
    require_library(flag, name, pip)


def _structured(value: Any) -> Any:
    """Accept JSON / Python-literal strings for list-like search values."""
    return parse_structured_value(value, exc_type=InvalidParams)


def _pipe_modes(
    value: Any,
    allowed: Iterable[str],
    *,
    name: str,
    aliases: Optional[Mapping[str, Iterable[str]]] = None,
) -> set:
    """Parse ``None`` / ``'all'`` / ``'a|b'`` categorical mode strings."""
    return parse_pipe_modes(
        value,
        allowed,
        name=name,
        aliases=aliases,
        support_all_alias=True,
        exc_type=InvalidParams,
    )


# ---------------------------------------------------------------------------
# 2-3. Signal descriptor aliases (delegating to base_utils)
# ---------------------------------------------------------------------------

cadence_estimate = acf_cadence_estimate


# ---------------------------------------------------------------------------
# 4. Sequence extractor (per-modality chunks, sample-rate adaptive)
# ---------------------------------------------------------------------------

STATIC_SOURCES = ("acc_mag", "lin_mag", "ang_speed", "thm_mean", "tof_mean")
STATIC_BACKENDS = (None, "none", "tsfel", "tsfresh", "catch22", "tsflex", "seglearn", "sktime")
TSFEL_DOMAINS = TSFEL_ALL_DOMAINS
IMU_FEATURE_PRESETS = (None, "public_core", "public_core_jerk")
FILTER_MODES = ("none", "lowpass", "highpass", "bandpass", "median", "savgol", "median_lowpass", "wavelet")
BASELINE_MODES = ("none", "first_n_seconds", "sequence_mean")
QUAT_CONTINUITY_MODES = ("raw", "rot6d", "sign_aligned")
SCALING_MODES = ("standard", "robust", "none")
EXTENDED_MODALITIES = ("imu", "rot", "thm", "tof")
MODALITY_ALIASES = {
    "all": ("imu", "rot", "thm", "tof"),
    "imu_only": ("imu",),
    "imu_rot": ("imu", "rot"),
    "imu_thm": ("imu", "thm"),
    "imu_tof": ("imu", "tof"),
    "tof_thm": ("tof", "thm"),
}
LINEAR_ACC_FRAMES = ("body", "world")
DESCRIPTOR_NAMING_MODES = ("legacy", "canonical")
ROTATION_MODE_SET = {"raw", "quaternion", "angular_velocity", "euler", "delta_euler", "rot6d", "angular_distance", "angular_accel", "angular_jerk"}
TOF_MODE_SET = {"raw", "pooled_stats", "sensor_stats", "block_2x2", "block_4x4"}


class MultiModalSequenceExtractor(BaseSequenceExtractor):
    """Turn raw CMI sensor rows into per-modality window tensors + pluggable static features.

    Every sensor keeps its **own sample rate**.  ``window_seconds`` is a duration, so a
    2.5 s window is 250 samples of IMU at 100 Hz but 50 samples of ToF/thermopile at
    20 Hz; band edges, external backend ``fs`` (TSFEL, TSFresh, catch22, tsflex,
    seglearn, sktime), domain feature families, and modular signal descriptors all
    derive from the rate of the array they describe.

    ``align_mode='time'``: rows share the ``row_sampling_rate`` clock and each sensor is
    anti-alias resampled to its target rate.  ``'rows'``: one row is one native sample of
    every sensor (legacy behaviour); only target-rate resampling is applied.

    Core orchestrator dispatches all domain feature families and external OSS backends
    dynamically via ``FEATURE_REGISTRY`` and emits ``self.feature_manifest_`` on every
    ``fit`` / ``featurize`` call.
    """

    def __init__(
        self, signal_descriptors=None,
        # --- rates (Hz) ---
        row_sampling_rate=100.0, align_mode="time", resample_method="poly",
        imu_native_sampling_rate=100.0, rot_native_sampling_rate=100.0,
        thm_native_sampling_rate=20.0, tof_native_sampling_rate=20.0,
        imu_target_sampling_rate=None, rot_target_sampling_rate=None,
        thm_target_sampling_rate=None, tof_target_sampling_rate=None,
        filter_problematic_sequences=None, ideal_skew_threshold=1.35,
        problematic_features_threshold=6,
        # --- windows (seconds) ---
        window_seconds=2.5, stride_ratio=0.75, final_window_mode="overlap",
        max_windows_per_sequence=200, window_cap_policy="uniform",
        # --- IMU ---
        acc_modes="raw|linear", use_acc_magnitude=True, use_linear_acc_magnitude=True,
        rotation_modes="quaternion|angular_velocity", fix_quaternion_sign=True,
        linear_acc_mode="baseline", use_highpass_fallback=True, highpass_hz=0.3,
        # --- thermopile / ToF ---
        thm_modes="centered_diff", tof_modes="pooled_stats|sensor_stats", tof_fill_mode="far_500",
        # --- static (open-source backends) ---
        static_backend="tsfel", static_channels="acc_mag|ang_speed|thm_mean|tof_mean",
        tsfel_domains="statistical|temporal|spectral", tsfel_features=None,
        tsfresh_profile="minimal", tsfresh_fft_bands=((0.5, 2.0), (2.0, 4.0), (4.0, 8.0)),
        static_clip=10.0, sequence_col=SEQ_COL, counter_col=COUNTER_COL,
        # --- v4 modular preprocessing, modality control & pluggable feature families ---
        modalities="all",
        canonicalize_handedness=False,
        handedness_col="handedness",
        fix_upside_down_orientation=False,
        world_frame_acc=False,
        quat_continuity_mode="raw",
        tof_diff_mode=False,
        scaling_mode="standard",
        imu_feature_preset=None,
        linear_acc_frame="body",
        lag_diff_scales=None,
        filter_mode="none",
        tof_spike_threshold=None,
        tof_invalid_sentinels=DEFAULT_TOF_INVALID_SENTINELS,
        baseline_mode="none",
        min_observed_fraction=0.0,
        scale_observed_only=False,
        descriptor_naming="canonical",
        window_seconds_list=None,
        sequence_aggregation_features=False,
        orientation_features=False,
        vibration_features=False,
        tof_spatial_features=False,
        tof_temporal_features=False,
        thermal_features=False,
        cross_modal_features=False,
        events_complexity_features=False,
        extra_feature_families=None,
    ):
        self.signal_descriptors = signal_descriptors
        self.row_sampling_rate = row_sampling_rate
        self.align_mode = align_mode
        self.resample_method = resample_method
        self.imu_native_sampling_rate = imu_native_sampling_rate
        self.rot_native_sampling_rate = rot_native_sampling_rate
        self.thm_native_sampling_rate = thm_native_sampling_rate
        self.tof_native_sampling_rate = tof_native_sampling_rate
        self.imu_target_sampling_rate = imu_target_sampling_rate
        self.rot_target_sampling_rate = rot_target_sampling_rate
        self.thm_target_sampling_rate = thm_target_sampling_rate
        self.tof_target_sampling_rate = tof_target_sampling_rate
        self.filter_problematic_sequences = filter_problematic_sequences
        self.ideal_skew_threshold = ideal_skew_threshold
        self.problematic_features_threshold = problematic_features_threshold
        self.window_seconds = window_seconds
        self.stride_ratio = stride_ratio
        self.final_window_mode = final_window_mode
        self.max_windows_per_sequence = max_windows_per_sequence
        self.window_cap_policy = window_cap_policy
        self.acc_modes = acc_modes
        self.use_acc_magnitude = use_acc_magnitude
        self.use_linear_acc_magnitude = use_linear_acc_magnitude
        self.rotation_modes = rotation_modes
        self.fix_quaternion_sign = fix_quaternion_sign
        self.linear_acc_mode = linear_acc_mode
        self.use_highpass_fallback = use_highpass_fallback
        self.highpass_hz = highpass_hz
        self.thm_modes = thm_modes
        self.tof_modes = tof_modes
        self.tof_fill_mode = tof_fill_mode
        self.static_backend = static_backend
        self.static_channels = static_channels
        self.tsfel_domains = tsfel_domains
        self.tsfel_features = tsfel_features
        self.tsfresh_profile = tsfresh_profile
        self.tsfresh_fft_bands = tsfresh_fft_bands
        self.static_clip = static_clip
        self.sequence_col = sequence_col
        self.counter_col = counter_col
        self.modalities = modalities
        self.canonicalize_handedness = canonicalize_handedness
        self.handedness_col = handedness_col
        self.fix_upside_down_orientation = fix_upside_down_orientation
        self.world_frame_acc = world_frame_acc
        self.quat_continuity_mode = quat_continuity_mode
        self.tof_diff_mode = tof_diff_mode
        self.scaling_mode = scaling_mode
        self.imu_feature_preset = imu_feature_preset
        self.linear_acc_frame = linear_acc_frame
        self.lag_diff_scales = lag_diff_scales
        self.filter_mode = filter_mode
        self.tof_spike_threshold = tof_spike_threshold
        self.tof_invalid_sentinels = tof_invalid_sentinels
        self.baseline_mode = baseline_mode
        self.min_observed_fraction = min_observed_fraction
        self.scale_observed_only = scale_observed_only
        self.descriptor_naming = descriptor_naming
        self.window_seconds_list = window_seconds_list
        self.sequence_aggregation_features = sequence_aggregation_features
        self.orientation_features = orientation_features
        self.vibration_features = vibration_features
        self.tof_spatial_features = tof_spatial_features
        self.tof_temporal_features = tof_temporal_features
        self.thermal_features = thermal_features
        self.cross_modal_features = cross_modal_features
        self.events_complexity_features = events_complexity_features
        self.extra_feature_families = extra_feature_families

    # -- sklearn plumbing: ``signal_descriptors__*`` parameters configure SignalDescriptorOptions --
    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        if deep and self.signal_descriptors is None:
            params.update({f"signal_descriptors__{k}": v for k, v in SignalDescriptorOptions().get_params(deep=True).items()})
        return params

    def set_params(self, **params):
        if any(name.startswith("signal_descriptors__") for name in params) and params.get("signal_descriptors", self.signal_descriptors) is None:
            params = dict(params)
            params["signal_descriptors"] = SignalDescriptorOptions()
        return super().set_params(**params)

    # -- configuration helpers --------------------------------------------------
    def signal_descriptor_options(self) -> Optional[SignalDescriptorOptions]:
        if self.signal_descriptors is None:
            return None
        if not (isinstance(self.signal_descriptors, SignalDescriptorOptions) or type(self.signal_descriptors).__name__ == "SignalDescriptorOptions"):
            raise InvalidParams("signal_descriptors must be None or SignalDescriptorOptions")
        return self.signal_descriptors if self.signal_descriptors.enabled() else None

    def active_modalities(self) -> set:
        mods = _pipe_modes(self.modalities, EXTENDED_MODALITIES, name="modalities", aliases=MODALITY_ALIASES)
        if not mods:
            mods = set(MODALITIES)
        if "rot" in mods:
            mods.add("imu")
        branch_mods = mods & set(MODALITIES)
        if not branch_mods:
            branch_mods = {"imu"}
        return branch_mods

    def branch_rates(self) -> Dict[str, float]:
        """Sample rate (Hz) of each enabled branch array."""
        mods = self.active_modalities()
        rates: Dict[str, float] = {}
        if "imu" in mods:
            rates["imu"] = positive_rate(self.imu_target_sampling_rate or self.imu_native_sampling_rate, "imu rate")
            if self.rot_target_sampling_rate is not None:
                rot_rate = positive_rate(self.rot_target_sampling_rate, "rot target sampling rate")
                if not np.isclose(rot_rate, rates["imu"]):
                    raise InvalidParams(
                        "rot_target_sampling_rate must match the effective IMU target sampling rate"
                    )
        if "thm" in mods and self.thm_modes is not None:
            rates["thm"] = positive_rate(self.thm_target_sampling_rate or self.thm_native_sampling_rate, "thm rate")
        if "tof" in mods and self.tof_modes is not None:
            rates["tof"] = positive_rate(self.tof_target_sampling_rate or self.tof_native_sampling_rate, "tof rate")
        if not rates:
            rates["imu"] = positive_rate(self.imu_target_sampling_rate or self.imu_native_sampling_rate, "imu rate")
        return rates

    def branch_names(self) -> List[str]:
        return list(self.branch_rates())

    def window_lengths(self) -> Dict[str, int]:
        return {name: seconds_to_samples(self.window_seconds, rate) for name, rate in self.branch_rates().items()}

    def _parsed_lag_diff_scales(self) -> Tuple[int, ...]:
        if self.lag_diff_scales is None:
            return ()
        val = _structured(self.lag_diff_scales)
        if isinstance(val, (int, np.integer)):
            scales = (int(val),)
        elif isinstance(val, str):
            parts = [p.strip() for p in val.split("|") if p.strip()]
            scales = tuple(int(p) for p in parts)
        else:
            scales = tuple(int(v) for v in val)
        for k in scales:
            if k < 1:
                raise InvalidParams(f"lag_diff_scales values must be >= 1, got {k}")
        return tuple(sorted(set(scales)))

    def _parsed_window_seconds_list(self) -> Tuple[float, ...]:
        if self.window_seconds_list is None:
            return ()
        val = _structured(self.window_seconds_list)
        if isinstance(val, (int, float, np.number)):
            scales = (float(val),)
        elif isinstance(val, str):
            scales = tuple(float(p.strip()) for p in val.split("|") if p.strip())
        else:
            scales = tuple(float(v) for v in val)
        for s in scales:
            if not np.isfinite(s) or s <= 0:
                raise InvalidParams(f"window_seconds_list values must be positive, got {s}")
        return scales

    def _parsed_tof_sentinels(self) -> Tuple[float, ...]:
        if self.tof_invalid_sentinels is None:
            return ()
        val = _structured(self.tof_invalid_sentinels)
        if isinstance(val, (int, float, np.number)):
            return (float(val),)
        return tuple(float(v) for v in val)

    def _modes(self):
        acc = _pipe_modes(self.acc_modes, {"raw", "smoothed", "velocity", "displacement", "jerk", "linear", "linear_velocity", "linear_displacement", "linear_jerk"}, name="acc_modes")
        rot = _pipe_modes(self.rotation_modes, ROTATION_MODE_SET, name="rotation_modes")
        thm = _pipe_modes(self.thm_modes, {"raw", "centered", "diff", "centered_diff", "diff_per_second", "centered_diff_per_second", "pooled_stats"}, name="thm_modes")
        tof = _pipe_modes(self.tof_modes, TOF_MODE_SET, name="tof_modes")
        static = _pipe_modes(self.static_channels, STATIC_SOURCES, name="static_channels")
        return acc, rot, thm, tof, static

    def validate(self):
        self.active_modalities()
        self._modes()
        self._parsed_lag_diff_scales()
        self._parsed_window_seconds_list()
        self._parsed_tof_sentinels()
        if self.align_mode not in {"time", "rows"}:
            raise InvalidParams("align_mode must be 'time' or 'rows'")
        if self.static_backend not in set(STATIC_BACKENDS) | {None}:
            raise InvalidParams(f"static_backend must be one of {STATIC_BACKENDS}, got {self.static_backend!r}")
        if self.tof_fill_mode not in {"far_500", "far_255", "zero", "nan_interpolate"}:
            raise InvalidParams("tof_fill_mode must be 'far_500', 'far_255', 'zero' or 'nan_interpolate'")
        if self.tsfresh_profile not in TSFRESH_PROFILES:
            raise InvalidParams(f"tsfresh_profile must be one of {TSFRESH_PROFILES}")
        if self.imu_feature_preset not in IMU_FEATURE_PRESETS:
            raise InvalidParams(f"imu_feature_preset must be one of {IMU_FEATURE_PRESETS}")
        if self.linear_acc_frame not in LINEAR_ACC_FRAMES:
            raise InvalidParams(f"linear_acc_frame must be one of {LINEAR_ACC_FRAMES}")
        if self.filter_mode not in FILTER_MODES:
            raise InvalidParams(f"filter_mode must be one of {FILTER_MODES}")
        if self.baseline_mode not in BASELINE_MODES:
            raise InvalidParams(f"baseline_mode must be one of {BASELINE_MODES}")
        if self.quat_continuity_mode not in QUAT_CONTINUITY_MODES:
            raise InvalidParams(f"quat_continuity_mode must be one of {QUAT_CONTINUITY_MODES}")
        if self.scaling_mode not in SCALING_MODES:
            raise InvalidParams(f"scaling_mode must be one of {SCALING_MODES}")
        if self.descriptor_naming not in DESCRIPTOR_NAMING_MODES:
            raise InvalidParams(f"descriptor_naming must be one of {DESCRIPTOR_NAMING_MODES}")
        if not 0.0 <= float(self.min_observed_fraction) <= 1.0:
            raise InvalidParams("min_observed_fraction must be in [0, 1]")
        if self.tof_spike_threshold is not None and float(self.tof_spike_threshold) <= 0:
            raise InvalidParams("tof_spike_threshold must be None or positive")
        if not 0 < float(self.stride_ratio) <= 1:
            raise InvalidParams("stride_ratio must be in (0, 1]")
        if float(self.window_seconds) <= 0:
            raise InvalidParams("window_seconds must be positive")
        if self.filter_problematic_sequences not in (None, False, True):
            raise InvalidParams("filter_problematic_sequences must be None, False, or True")
        if self.filter_problematic_sequences:
            skew_threshold = float(self.ideal_skew_threshold)
            if not np.isfinite(skew_threshold) or skew_threshold <= 0:
                raise InvalidParams("ideal_skew_threshold must be positive and finite")
            feature_threshold = float(self.problematic_features_threshold)
            if (not np.isfinite(feature_threshold) or feature_threshold <= 0
                    or feature_threshold != int(feature_threshold)):
                raise InvalidParams("problematic_features_threshold must be a positive integer")
        rates = self.branch_rates()
        for name in ("imu", "rot", "thm", "tof"):
            positive_rate(getattr(self, f"{name}_native_sampling_rate"), f"{name} native rate")
        row = positive_rate(self.row_sampling_rate, "row_sampling_rate")
        if self.align_mode == "time":
            for name in ("imu", "rot", "thm", "tof"):
                if getattr(self, f"{name}_native_sampling_rate") > row * (1 + 1e-9):
                    raise InvalidParams(f"{name} native rate exceeds the row clock; raise row_sampling_rate")
        for name, rate in rates.items():
            if self.window_lengths()[name] < 4:
                raise InvalidParams(f"window_seconds is too short for the {name} branch at {rate:g} Hz")
        opts = self.signal_descriptor_options()
        if opts is not None and "imu" in rates:
            opts.validate(rates["imu"])
        return self

    def _imu_plan(self):
        acc, rot, _, _, static = self._modes()
        opts = self.signal_descriptor_options()
        motion, spectral = opts.mode_names() if opts else (set(), set())
        signal_used = bool(opts) and (opts.periodicity is not None or bool(spectral) or opts.quality is not None)
        preset = self.imu_feature_preset
        if preset in {"public_core", "public_core_jerk"}:
            acc = set(acc) | {"raw", "linear"}
            if preset == "public_core_jerk":
                acc.add("jerk")
            rot = set(rot) | {"quaternion", "angular_velocity", "angular_distance"}
        need_linear = bool(acc & {"linear", "linear_velocity", "linear_displacement", "linear_jerk"}) or (signal_used and opts.signal == "linear") or "lin_mag" in static
        need_ang = (
            "angular_velocity" in rot
            or "angular_accel" in rot
            or "angular_jerk" in rot
            or "ang_speed" in static
            or bool(motion & {"rotation_mean", "rotation_rms", "gyro_energy", "acc_gyro_coupling"})
            or (signal_used and opts.signal == "angular_speed")
            or bool(self.orientation_features)
        )
        names = []
        if "raw" in acc:
            names += ["acc_x", "acc_y", "acc_z"]
        if "smoothed" in acc:
            names += ["acc_smooth_x", "acc_smooth_y", "acc_smooth_z"]
        if "velocity" in acc:
            names += ["acc_velocity_x", "acc_velocity_y", "acc_velocity_z"]
        if "displacement" in acc:
            names += ["acc_displacement_x", "acc_displacement_y", "acc_displacement_z"]
        if self.use_acc_magnitude or preset is not None:
            names.append("acc_mag")
        if "linear" in acc or preset is not None:
            names += ["lin_x", "lin_y", "lin_z"]
        if "linear_velocity" in acc:
            names += ["lin_velocity_x", "lin_velocity_y", "lin_velocity_z"]
        if "linear_displacement" in acc:
            names += ["lin_displacement_x", "lin_displacement_y", "lin_displacement_z"]
        if "linear_jerk" in acc:
            names += ["lin_jerk_x", "lin_jerk_y", "lin_jerk_z"]
        if need_linear and (self.use_linear_acc_magnitude or preset is not None):
            names.append("lin_mag")
        if self.world_frame_acc:
            names += ["world_acc_x", "world_acc_y", "world_acc_z"]
        if "jerk" in acc:
            names += ["jerk_x", "jerk_y", "jerk_z"]
        if rot & {"raw", "quaternion"} or bool(self.orientation_features):
            names += ["rot_w", "rot_x", "rot_y", "rot_z"]
        if need_ang:
            names += ["ang_x", "ang_y", "ang_z"]
            if preset is not None:
                names.append("ang_speed")
        if "angular_distance" in rot:
            names.append("angular_distance")
        if "angular_accel" in rot:
            names += ["ang_acc_x", "ang_acc_y", "ang_acc_z"]
        if "angular_jerk" in rot:
            names += ["ang_jerk_x", "ang_jerk_y", "ang_jerk_z"]
        if "rot6d" in rot or self.quat_continuity_mode == "rot6d":
            names += [f"rot6d_{k}" for k in range(6)]
        if "euler" in rot:
            names += ["euler_x", "euler_y", "euler_z"]
        if "delta_euler" in rot:
            names += ["delta_euler_x", "delta_euler_y", "delta_euler_z"]
        for k in self._parsed_lag_diff_scales():
            names += [f"acc_{a}_diff{k}" for a in "xyz"]
            if need_linear:
                names += [f"lin_{a}_diff{k}" for a in "xyz"]
        return names, need_linear, need_ang

    def channel_names(self) -> Dict[str, List[str]]:
        _, _, thm, tof, _ = self._modes()
        rates = self.branch_rates()
        names = {"imu": self._imu_plan()[0]}
        if "thm" in rates:
            cols = []
            if "raw" in thm:
                cols += [f"thm_raw_{i}" for i in range(1, 6)]
            if "centered" in thm or "centered_diff" in thm:
                cols += [f"thm_centered_{i}" for i in range(1, 6)]
            if "diff" in thm or "centered_diff" in thm:
                cols += [f"thm_diff_{i}" for i in range(1, 6)]
            if "diff_per_second" in thm:
                cols += [f"thm_diff_per_second_{i}" for i in range(1, 6)]
            if "centered_diff_per_second" in thm:
                cols += [f"thm_centered_diff_per_second_{i}" for i in range(1, 6)]
            if "pooled_stats" in thm:
                cols += ["thm_std", "thm_min", "thm_max"]
            names["thm"] = cols + ["thm_mean"]
        if "tof" in rates:
            cols = [f"tof_raw_{i}" for i in range(320)] if "raw" in tof else []
            cols.append("tof_mean")
            if "pooled_stats" in tof:
                cols += ["tof_std", "tof_min", "tof_max", "tof_valid_fraction"]
            if "sensor_stats" in tof:
                cols += [f"tof_sensor_mean_{i}" for i in range(1, 6)] + [f"tof_sensor_std_{i}" for i in range(1, 6)]
            if "block_2x2" in tof:
                _, b2_names = compute_tof_block_channels(np.zeros((0, 320)), block_size=2, include_temporal_diff=True)
                cols += b2_names
            if "block_4x4" in tof:
                _, b4_names = compute_tof_block_channels(np.zeros((0, 320)), block_size=4, include_temporal_diff=True)
                cols += b4_names
            if self.tof_diff_mode:
                cols += [f"tof_diff_sensor_mean_{i}" for i in range(1, 6)] + ["tof_diff_mean", "tof_diff_abs_mean"]
            names["tof"] = cols
        if "imu" not in rates:
            names.pop("imu", None)
        return names

    # -- fitting ---------------------------------------------------------------
    def fit(self, X, y=None):
        self.validate()
        chunks = self.featurize(self.raw_chunks(X))
        self.fit_scalers(chunks)
        return self

    def transform(self, X):
        return self.transform_chunks(X)

    def transform_chunks(self, X):
        return self.scale(self.featurize(self.raw_chunks(X)))

    # -- raw windows -----------------------------------------------------------
    @staticmethod
    def _extract_column_block(X: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
        """Extract ``columns`` from ``X`` in one vectorized pass (missing columns filled with NaN)."""
        present_cols = [c for c in columns if c in X.columns]
        if len(present_cols) == len(columns):
            return X[list(columns)].to_numpy(dtype=np.float32, copy=False)
        out = np.full((len(X), len(columns)), np.nan, dtype=np.float32)
        if present_cols:
            col_map = {c: i for i, c in enumerate(columns)}
            idx = [col_map[c] for c in present_cols]
            out[:, idx] = X[present_cols].to_numpy(dtype=np.float32, copy=False)
        return out

    def _shared_cache_params(self, primary_mod: str) -> Dict[str, Any]:
        return {
            "sequence_col": self.sequence_col, "counter_col": self.counter_col,
            "row_sampling_rate": self.row_sampling_rate,
            "align_mode": self.align_mode, "resample_method": self.resample_method,
            "window_seconds": self.window_seconds, "stride_ratio": self.stride_ratio,
            "final_window_mode": self.final_window_mode,
            "max_windows_per_sequence": self.max_windows_per_sequence,
            "window_cap_policy": self.window_cap_policy,
            "filter_problematic_sequences": self.filter_problematic_sequences,
            "ideal_skew_threshold": self.ideal_skew_threshold,
            "problematic_features_threshold": self.problematic_features_threshold,
            "canonicalize_handedness": self.canonicalize_handedness,
            "handedness_col": self.handedness_col,
            "fix_upside_down_orientation": self.fix_upside_down_orientation,
            "primary_mod": primary_mod,
            "primary_native_rate": getattr(self, f"{primary_mod}_native_sampling_rate"),
            "primary_target_rate": getattr(self, f"{primary_mod}_target_sampling_rate"),
        }

    def _branch_cache_params(self, branch: str) -> Dict[str, Any]:
        if branch == "imu":
            options = self.signal_descriptor_options()
            descriptor_plan = None
            if options is not None:
                descriptor_plan = {
                    "motion_stats": options.motion_stats,
                    "spectral_stats": options.spectral_stats,
                    "signal": options.signal,
                    "periodicity": options.periodicity,
                    "quality": options.quality,
                }
            return {
                "imu_native_sampling_rate": self.imu_native_sampling_rate,
                "rot_native_sampling_rate": self.rot_native_sampling_rate,
                "imu_target_sampling_rate": self.imu_target_sampling_rate,
                "rot_target_sampling_rate": self.rot_target_sampling_rate,
                "acc_modes": self.acc_modes,
                "use_acc_magnitude": self.use_acc_magnitude,
                "use_linear_acc_magnitude": self.use_linear_acc_magnitude,
                "rotation_modes": self.rotation_modes,
                "fix_quaternion_sign": self.fix_quaternion_sign,
                "linear_acc_mode": self.linear_acc_mode,
                "use_highpass_fallback": self.use_highpass_fallback,
                "highpass_hz": self.highpass_hz,
                "world_frame_acc": self.world_frame_acc,
                "quat_continuity_mode": self.quat_continuity_mode,
                "imu_feature_preset": self.imu_feature_preset,
                "linear_acc_frame": self.linear_acc_frame,
                "lag_diff_scales": self.lag_diff_scales,
                "filter_mode": self.filter_mode,
                "baseline_mode": self.baseline_mode,
                "static_channels": self.static_channels,
                "orientation_features": self.orientation_features,
                "descriptor_plan": descriptor_plan,
                "channel_names": self._imu_plan()[0],
            }
        if branch == "thm":
            return {
                "thm_native_sampling_rate": self.thm_native_sampling_rate,
                "thm_target_sampling_rate": self.thm_target_sampling_rate,
                "thm_modes": self.thm_modes,
                "filter_mode": self.filter_mode,
                "baseline_mode": self.baseline_mode,
                "channel_names": self.channel_names().get("thm", []),
            }
        return {
            "tof_native_sampling_rate": self.tof_native_sampling_rate,
            "tof_target_sampling_rate": self.tof_target_sampling_rate,
            "tof_modes": self.tof_modes,
            "tof_fill_mode": self.tof_fill_mode,
            "tof_diff_mode": self.tof_diff_mode,
            "tof_spike_threshold": self.tof_spike_threshold,
            "tof_invalid_sentinels": self.tof_invalid_sentinels,
            "channel_names": self.channel_names().get("tof", []),
        }

    def _raw_cache_keys(self, X: pd.DataFrame, rates: Dict[str, float]):
        primary_mod = "imu" if "imu" in rates else next(iter(rates))
        shared_columns = [self.sequence_col, self.counter_col]
        if self.canonicalize_handedness:
            shared_columns.append(self.handedness_col)
        if self.fix_upside_down_orientation:
            shared_columns += ["subject"] + ACC_COLUMNS + ROT_COLUMNS
        if self.filter_problematic_sequences:
            shared_columns += ACC_COLUMNS + ROT_COLUMNS
        shared_key = _hash_parts([
            CACHE_VERSION, "shared", self._shared_cache_params(primary_mod),
            _columns_fingerprint(X, shared_columns),
        ])
        sensor_columns = {
            "imu": ACC_COLUMNS + ROT_COLUMNS,
            "thm": THM_COLUMNS,
            "tof": TOF_COLUMNS,
        }
        wanted = list(rates) if "imu" in rates else ["imu"] + list(rates)
        branch_keys = {}
        for branch in wanted:
            branch_keys[branch] = _hash_parts([
                CACHE_VERSION, "branch", branch, shared_key,
                self._branch_cache_params(branch),
                _columns_fingerprint(X, sensor_columns[branch]),
            ])
        layout_key = _hash_parts([CACHE_VERSION, "layout", shared_key])
        return layout_key, branch_keys

    def raw_chunks(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Per-sensor cached raw windows.

        Changing one sensor gene (for example ``tof_modes``) reuses the
        cached imu and thm branches; model, dropout, learning-rate, batch
        and augmentation parameters never enter these keys.
        """
        self.validate()
        if self.sequence_col not in X:
            raise ValueError(f"X must contain {self.sequence_col!r}")
        rates = self.branch_rates()
        layout_key, branch_keys = self._raw_cache_keys(X, rates)
        layout = _cache_get(layout_key, "layout")
        entries = {
            branch: _cache_get(key, f"branch_{branch}")
            for branch, key in branch_keys.items()
        }
        if layout is None or any(entry is None for entry in entries.values()):
            computed_layout, computed_entries = self._compute_raw_entries(
                X, rates,
                wanted_branches=[b for b, e in entries.items() if e is None],
                need_layout=layout is None,
            )
            if layout is None:
                layout = _cache_put(layout_key, computed_layout)
            for branch, entry in computed_entries.items():
                entries[branch] = _cache_put(branch_keys[branch], entry)
        return self._assemble_raw_chunks(layout, entries, rates, branch_keys, layout_key)

    def _raw_chunks_impl(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Uncached per-modality window tensors (no static features, unscaled)."""
        self.validate()
        if self.sequence_col not in X:
            raise ValueError(f"X must contain {self.sequence_col!r}")
        rates = self.branch_rates()
        wanted = list(rates) if "imu" in rates else ["imu"] + list(rates)
        layout, entries = self._compute_raw_entries(
            X, rates, wanted_branches=wanted, need_layout=True)
        return self._assemble_raw_chunks(layout, entries, rates, {}, "")

    def _assemble_raw_chunks(self, layout, entries, rates, branch_keys, layout_key):
        n_windows = len(layout["sequence_ids"])
        present = np.zeros((n_windows, 3), dtype=bool)
        present[:, 0] = entries["imu"]["present"]
        if "thm" in rates:
            present[:, 1] = entries["thm"]["present"]
        if "tof" in rates:
            present[:, 2] = entries["tof"]["present"]
        chunks = {
            "branches": {name: entries[name]["array"] for name in rates},
            "masks": {name: entries[name]["mask"] for name in rates},
            "present": present,
            "sequence_ids": layout["sequence_ids"],
            "window_index": layout["window_index"],
            "window_starts_s": layout["window_starts_s"],
            "sequence_durations_s": layout["sequence_durations_s"],
            "thm_seq_baseline": (
                entries["thm"]["thm_seq_baseline"] if "thm" in rates
                else np.full(n_windows, np.nan, dtype=np.float32)),
            "channel_names": {
                name: list(entries[name]["channel_names"]) for name in rates},
            "rates": dict(rates),
            "obs_axes": entries["imu"]["obs_axes"],
            "q_obs": entries["imu"]["q_obs"],
            "row_present": entries["imu"]["row_present"],
            "_branch_keys": {name: branch_keys[name] for name in rates if name in branch_keys},
            "_layout_key": layout_key,
        }
        if "thm" in rates:
            chunks["obs_thm"] = entries["thm"]["obs"]
        if "tof" in rates:
            chunks["obs_tof"] = entries["tof"]["obs"]
        return chunks

    def _compute_raw_entries(self, X, rates, wanted_branches, need_layout):
        work_df = X
        if self.filter_problematic_sequences:
            problematic_filter = ProblematicSequenceFilter(
                ideal_skew_threshold=self.ideal_skew_threshold,
                problematic_features_threshold=self.problematic_features_threshold,
                sequence_col=self.sequence_col,
            ).fit(X)
            work_df = problematic_filter.transform(X)
            if work_df.empty:
                raise InvalidParams("Problematic-sequence filtering removed every input row")
        flip_subjects = detect_upside_down_subjects(work_df) if self.fix_upside_down_orientation else ()
        if self.canonicalize_handedness or flip_subjects:
            work_df = canonicalize_handedness_frame(
                work_df,
                handedness_col=self.handedness_col if self.canonicalize_handedness else "__disabled__",
                mount_flip_subjects=flip_subjects,
            )
        groups = work_df.groupby(self.sequence_col, sort=False).indices
        counter_all = (
            pd.to_numeric(work_df[self.counter_col], errors="coerce").to_numpy(dtype=np.float64, copy=False)
            if self.counter_col in work_df.columns else None
        )
        primary_mod = "imu" if "imu" in rates else next(iter(rates))
        sequence_layouts = []
        starts_by_sequence = []
        seq_ids, win_idx, win_starts_s, seq_durs_s = [], [], [], []
        for seq_id, positions in groups.items():
            layout = self._sequence_layout(
                counter_all[positions] if counter_all is not None else None,
                len(positions),
            )
            sequence_layouts.append(layout)
            n_primary = self._primary_length(layout["n_rows"], primary_mod, rates)
            starts = window_starts(
                n_primary, self.window_lengths()[primary_mod],
                max(1, int(round(self.window_lengths()[primary_mod] * float(self.stride_ratio)))),
                self.final_window_mode, self.max_windows_per_sequence,
                self.window_cap_policy)
            starts_by_sequence.append(starts)
            for k, start_primary in enumerate(starts):
                seq_ids.append(seq_id)
                win_idx.append(k)
                win_starts_s.append(float(start_primary / rates[primary_mod]))
                seq_durs_s.append(float(n_primary) / rates[primary_mod])
        layout_entry = None
        if need_layout:
            layout_entry = {
                "sequence_ids": np.asarray(seq_ids),
                "window_index": np.asarray(win_idx, dtype=np.int32),
                "window_starts_s": np.asarray(win_starts_s, dtype=np.float32),
                "sequence_durations_s": np.asarray(seq_durs_s, dtype=np.float32),
            }
        entries = {}
        check_extraction_deadline("raw layout")
        if len(wanted_branches) > 1 and EXTRACTION_MAX_WORKERS > 1:
            # Threads: NumPy/SciPy release GIL in heavy kernels; global
            # semaphore bounds total work across both candidate workers.
            # Results assembled in wanted_branches order, deterministic.
            compute_one = functools.partial(
                _compute_branch_entry_bounded, self, work_df, groups,
                sequence_layouts, starts_by_sequence, rates)
            with ThreadPoolExecutor(max_workers=min(len(wanted_branches), EXTRACTION_MAX_WORKERS)) as executor:
                computed = list(executor.map(compute_one, wanted_branches))
            entries = dict(zip(wanted_branches, computed))
        else:
            for branch in wanted_branches:
                check_extraction_deadline(f"raw branch {branch}")
                entries[branch] = self._compute_branch_entry(
                    branch, work_df, groups, sequence_layouts, starts_by_sequence, rates)
        check_extraction_deadline("raw branches complete")
        return layout_entry, entries

    def _primary_length(self, n_rows: int, primary_mod: str, rates) -> int:
        if n_rows == 0:
            return 0
        native = float(getattr(self, f"{primary_mod}_native_sampling_rate"))
        source_rate = positive_rate(self.row_sampling_rate) if self.align_mode == "time" else native
        target_rate = rates[primary_mod]
        if source_rate == target_rate:
            return int(n_rows)
        ratio = rate_ratio(source_rate, target_rate)
        return max(1, int(round(n_rows * float(ratio))))

    def _compute_branch_entry(self, branch, work_df, groups, sequence_layouts,
                              starts_by_sequence, rates):
        if branch == "imu":
            acc_all = self._extract_column_block(work_df, ACC_COLUMNS)
            rot_all = self._extract_column_block(work_df, ROT_COLUMNS)
            thm_all = tof_all = None
        elif branch == "thm":
            acc_all = rot_all = tof_all = None
            thm_all = self._extract_column_block(work_df, THM_COLUMNS)
        else:
            acc_all = rot_all = thm_all = None
            tof_all = self._extract_column_block(work_df, TOF_COLUMNS)
        branch_rate = rates.get(branch, positive_rate(self.imu_target_sampling_rate or self.imu_native_sampling_rate, "imu rate"))
        window_length = seconds_to_samples(self.window_seconds, branch_rate)
        total_windows = int(sum(len(starts) for starts in starts_by_sequence))
        channel_names = list(self.channel_names().get(branch, self._imu_plan()[0]))
        arrays = np.zeros((total_windows, window_length, len(channel_names)), dtype=np.float32)
        masks = np.zeros((total_windows, window_length), dtype=bool)
        present_flags = np.zeros(total_windows, dtype=bool)
        obs_axes = np.zeros((total_windows, window_length, 3), dtype=bool) if branch == "imu" else None
        q_obs = np.zeros((total_windows, window_length), dtype=bool) if branch == "imu" else None
        row_present = np.zeros((total_windows, window_length), dtype=bool) if branch == "imu" else None
        obs = np.zeros((total_windows, window_length), dtype=bool) if branch != "imu" else None
        baselines = np.zeros(total_windows, dtype=np.float32) if branch == "thm" else None
        primary_rate = rates["imu" if "imu" in rates else next(iter(rates))]
        window_index = 0
        for (_, positions), layout, starts in zip(groups.items(), sequence_layouts, starts_by_sequence):
            check_extraction_deadline(f"raw branch {branch} sequence")
            if branch == "imu":
                prepared = self._prepare_imu(layout, acc_all[positions], rot_all[positions])
            elif branch == "thm":
                prepared = self._prepare_thm(layout, thm_all[positions], rates["thm"])
            else:
                prepared = self._prepare_tof(layout, tof_all[positions], rates["tof"])
            starts_array = np.asarray(starts, dtype=np.int32)
            branch_starts = np.rint(starts_array.astype(np.float32) / np.float32(primary_rate) * np.float32(branch_rate)).astype(np.int32)
            for start in branch_starts:
                segment = prepared["array"][start:start + window_length]
                if prepared["present"]:
                    arrays[window_index, :len(segment)] = segment
                masks[window_index, :len(segment)] = True
                present_flags[window_index] = bool(prepared["present"])
                if branch == "imu":
                    for key, target in (("obs_axes", obs_axes), ("q_obs", q_obs), ("row_present", row_present)):
                        obs_segment = prepared[key][start:start + window_length]
                        target[window_index, :len(obs_segment)] = obs_segment
                else:
                    obs_segment = prepared["obs"][start:start + window_length]
                    obs[window_index, :len(obs_segment)] = obs_segment
                    if branch == "thm":
                        baselines[window_index] = np.float32(prepared["thm_seq_baseline"])
                window_index += 1
        entry = {"array": arrays, "mask": masks, "present": present_flags,
                 "channel_names": channel_names, "rate": float(branch_rate)}
        if branch == "imu":
            entry["obs_axes"] = obs_axes; entry["q_obs"] = q_obs; entry["row_present"] = row_present
        else:
            entry["obs"] = obs
        if branch == "thm":
            entry["thm_seq_baseline"] = baselines
        return entry

    def _prepare_sequence(self, frame: pd.DataFrame) -> Dict[str, Any]:
        """One sequence DataFrame -> arrays at each branch rate plus observation masks."""
        rates = self.branch_rates()
        counter_seq = (
            pd.to_numeric(frame[self.counter_col], errors="coerce").to_numpy(dtype=np.float64, copy=False)
            if self.counter_col in frame.columns else None
        )
        return self._prepare_sequence_arrays(
            counter_seq=counter_seq,
            acc_seq=self._extract_column_block(frame, ACC_COLUMNS),
            rot_seq=self._extract_column_block(frame, ROT_COLUMNS),
            thm_seq=self._extract_column_block(frame, THM_COLUMNS) if "thm" in rates else None,
            tof_seq=self._extract_column_block(frame, TOF_COLUMNS) if "tof" in rates else None,
            n_seq_rows=len(frame),
        )

    def _sequence_layout(self, counter_seq, n_seq_rows: int) -> Dict[str, Any]:
        counter = counter_seq if (counter_seq is not None and np.isfinite(counter_seq).all()) else np.arange(n_seq_rows, dtype=float)
        diffs = np.diff(counter)
        is_dense = len(counter) == 0 or (np.all(diffs == 1) and counter[0] == counter.min())
        if is_dense:
            return {"is_dense": True, "n_rows": len(counter),
                    "row_present": np.ones(len(counter), dtype=bool),
                    "order": None, "pos": None}
        order = np.argsort(counter, kind="stable")
        counter_sorted = counter[order].astype(np.int64)
        keep = np.r_[np.diff(counter_sorted) != 0, True]
        order, counter_sorted = order[keep], counter_sorted[keep]
        pos = counter_sorted - counter_sorted.min()
        if pos.max() > 20 * len(pos) + 1000:
            pos = np.arange(len(pos))
        n_rows = int(pos.max()) + 1
        row_present = np.zeros(n_rows, dtype=bool)
        row_present[pos] = True
        return {"is_dense": False, "n_rows": n_rows, "row_present": row_present,
                "order": order, "pos": pos}

    def _place_dense(self, layout, raw_arr: np.ndarray) -> np.ndarray:
        if layout["is_dense"]:
            return raw_arr.copy()
        out = np.full((layout["n_rows"], raw_arr.shape[1]), np.nan, dtype=np.float32)
        out[layout["pos"]] = raw_arr[layout["order"]]
        return out

    def _to_rate(self, values, native, target, observed_rows):
        """values (n_rows, C) NaN-filled -> (resampled, observed at output rate)."""
        source_rate = positive_rate(self.row_sampling_rate) if self.align_mode == "time" else native
        filled, _ = fill_missing_time(values)
        out = resample_array(filled, source_rate, target, self.resample_method)
        idx = nearest_indices(len(filled), source_rate, target)[:len(out)]
        if len(idx) < len(out):
            idx = np.r_[idx, np.full(len(out) - len(idx), len(filled) - 1)]
        return out, observed_rows[idx]

    def _prepare_imu(self, layout, acc_seq, rot_seq) -> Dict[str, Any]:
        rates = self.branch_rates()
        row = positive_rate(self.row_sampling_rate)
        n_rows = layout["n_rows"]
        fs_i = rates.get("imu", positive_rate(self.imu_target_sampling_rate or self.imu_native_sampling_rate, "imu rate"))
        names, need_linear, need_ang = self._imu_plan()
        acc_rows = self._place_dense(layout, acc_seq)
        acc_obs_rows = np.isfinite(acc_rows)
        acc_rate_native = float(self.imu_native_sampling_rate)
        acc, _ = self._to_rate(acc_rows, acc_rate_native, fs_i, np.ones(n_rows, dtype=bool))
        if self.filter_mode != "none" and len(acc):
            acc = apply_filter_1d_or_2d(acc, fs_i, method=self.filter_mode)
        if self.baseline_mode == "first_n_seconds" and len(acc):
            n_base = max(1, min(len(acc), seconds_to_samples(0.5, fs_i)))
            acc = acc - np.mean(acc[:n_base], axis=0, keepdims=True)
        elif self.baseline_mode == "sequence_mean" and len(acc):
            acc = acc - np.mean(acc, axis=0, keepdims=True)
        n_imu = len(acc)
        idx_acc = nearest_indices(n_rows, row if self.align_mode == "time" else acc_rate_native, fs_i)[:n_imu]
        obs_axes = acc_obs_rows[np.clip(idx_acc, 0, n_rows - 1)] if n_imu else np.zeros((0, 3), dtype=bool)
        present_row = layout["row_present"][np.clip(idx_acc, 0, n_rows - 1)]
        quats_rows = self._place_dense(layout, rot_seq)
        q_valid_rows = np.isfinite(quats_rows).all(axis=1) & (np.linalg.norm(np.nan_to_num(quats_rows), axis=1) > 0)
        if self.fix_quaternion_sign or self.quat_continuity_mode == "sign_aligned":
            quats_rows = fix_quaternion_continuity(quats_rows)
        rot_native = float(self.rot_native_sampling_rate)
        q_fill, _ = fill_missing_time(np.where(q_valid_rows[:, None], quats_rows, np.nan), fill_value=0.0)
        q_res, _ = self._to_rate(q_fill, rot_native, fs_i, np.ones(n_rows, dtype=bool))
        q_res_u, _ = normalize_quaternions(q_res)
        q_res = np.nan_to_num(q_res_u, nan=0.0)
        idx_rot = nearest_indices(n_rows, row if self.align_mode == "time" else rot_native, fs_i)[:n_imu]
        q_obs = q_valid_rows[np.clip(idx_rot, 0, n_rows - 1)] if n_imu else np.zeros(0, dtype=bool)
        columns: Dict[str, np.ndarray] = {}
        for i, a in enumerate("xyz"):
            columns[f"acc_{a}"] = acc[:, i]
        columns["acc_mag"] = np.linalg.norm(acc, axis=1)
        lin = np.zeros_like(acc)
        if need_linear and n_imu:
            lin = self._linear_acceleration(acc, q_res, q_obs, fs_i)
            for i, a in enumerate("xyz"):
                columns[f"lin_{a}"] = lin[:, i]
            columns["lin_mag"] = np.linalg.norm(lin, axis=1)
        if self.world_frame_acc and n_imu:
            world_acc = remove_gravity_quaternion(
                acc, q_res, q_valid=q_obs, mode=self.linear_acc_mode, frame="world",
                fs=fs_i, highpass_hz=float(self.highpass_hz), use_highpass_fallback=bool(self.use_highpass_fallback),
            )
            for i, a in enumerate("xyz"):
                columns[f"world_acc_{a}"] = world_acc[:, i]
        if n_imu:
            jerk = np.vstack([np.zeros((1, 3)), np.diff(acc, axis=0) * fs_i])
            for i, a in enumerate("xyz"):
                columns[f"jerk_{a}"] = jerk[:, i]
            # Keith 2 Jan sensor-combination genes: smoothed / integrated acc.
            smooth = np.empty_like(acc)
            alpha = 0.2
            smooth[0] = acc[0]
            for t in range(1, len(acc)):
                smooth[t] = alpha * acc[t] + (1.0 - alpha) * smooth[t - 1]
            velocity = np.cumsum(acc, axis=0) / fs_i
            displacement = np.cumsum(velocity, axis=0) / fs_i
            lin_velocity = np.cumsum(lin, axis=0) / fs_i
            lin_displacement = np.cumsum(lin_velocity, axis=0) / fs_i
            lin_jerk = np.vstack([np.zeros((1, 3)), np.diff(lin, axis=0) * fs_i])
            for prefix, values in (("acc_smooth", smooth), ("acc_velocity", velocity),
                                   ("acc_displacement", displacement),
                                   ("lin_velocity", lin_velocity),
                                   ("lin_displacement", lin_displacement),
                                   ("lin_jerk", lin_jerk)):
                for i, a in enumerate("xyz"):
                    columns[f"{prefix}_{a}"] = values[:, i]
            for i, a in enumerate("wxyz"):
                columns[f"rot_{a}"] = q_res[:, i]
            if need_ang:
                ang = np.nan_to_num(angular_velocity_body(q_res, fs_i, q_obs), nan=0.0)
                for i, a in enumerate("xyz"):
                    columns[f"ang_{a}"] = ang[:, i]
                columns["ang_speed"] = np.linalg.norm(ang, axis=1)
                if "ang_acc_x" in names:
                    ang_acc = np.vstack([np.zeros((1, 3)), np.diff(ang, axis=0) * fs_i])
                    for i, a in enumerate("xyz"):
                        columns[f"ang_acc_{a}"] = ang_acc[:, i]
                if "ang_jerk_x" in names:
                    ang_acc_tmp = np.vstack([np.zeros((1, 3)), np.diff(ang, axis=0) * fs_i])
                    ang_jerk = np.vstack([np.zeros((1, 3)), np.diff(ang_acc_tmp, axis=0) * fs_i])
                    for i, a in enumerate("xyz"):
                        columns[f"ang_jerk_{a}"] = ang_jerk[:, i]
            if "angular_distance" in names:
                columns["angular_distance"] = angular_distance_rad(q_res, q_obs)
            if "rot6d_0" in names:
                r6 = np.nan_to_num(quaternions_to_rot6d(q_res), nan=0.0)
                for k in range(6):
                    columns[f"rot6d_{k}"] = r6[:, k]
            if "euler_x" in names or "delta_euler_x" in names:
                eul = np.nan_to_num(quaternions_to_euler(q_res, seq="xyz", unwrap=False), nan=0.0)
                for i, a in enumerate("xyz"):
                    columns[f"euler_{a}"] = eul[:, i]
                delta_eul = np.vstack([np.zeros((1, 3)), np.diff(eul, axis=0)])
                for i, a in enumerate("xyz"):
                    columns[f"delta_euler_{a}"] = delta_eul[:, i]
            for lag_k in self._parsed_lag_diff_scales():
                d_acc = np.zeros_like(acc)
                if n_imu > lag_k:
                    d_acc[lag_k:] = acc[lag_k:] - acc[:-lag_k]
                for i, a in enumerate("xyz"):
                    columns[f"acc_{a}_diff{lag_k}"] = d_acc[:, i]
                if need_linear:
                    d_lin = np.zeros_like(lin)
                    if n_imu > lag_k:
                        d_lin[lag_k:] = lin[lag_k:] - lin[:-lag_k]
                    for i, a in enumerate("xyz"):
                        columns[f"lin_{a}_diff{lag_k}"] = d_lin[:, i]
        imu = (np.stack([columns[n] for n in names], axis=1) if n_imu else np.zeros((0, len(names))))
        return {"array": imu, "obs_axes": obs_axes, "q_obs": q_obs,
                "row_present": present_row, "present": bool(acc_obs_rows.any())}

    def _prepare_thm(self, layout, thm_seq, target_rate) -> Dict[str, Any]:
        thm_rows = self._place_dense(layout, thm_seq)
        thm_obs_rows = np.isfinite(thm_rows).all(axis=1)
        present = bool(np.isfinite(thm_rows).any())
        baseline = float("nan")
        if present:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                baseline = float(np.nanmedian(thm_rows))
        array, obs = self._thermopile(thm_rows, thm_obs_rows, target_rate, self._to_rate)
        return {"array": array, "obs": obs, "present": present,
                "thm_seq_baseline": baseline}

    def _prepare_tof(self, layout, tof_seq, target_rate) -> Dict[str, Any]:
        tof_rows = self._place_dense(layout, tof_seq)
        tof_rows, _, _ = clean_tof_array(
            tof_rows, invalid_sentinels=self._parsed_tof_sentinels(), fill_mode=self.tof_fill_mode
        )
        if self.tof_spike_threshold is not None and float(self.tof_spike_threshold) > 0:
            tof_rows, _ = reject_tof_spikes(tof_rows, spike_threshold=float(self.tof_spike_threshold))
        present = bool(np.isfinite(tof_rows).any())
        array, obs = self._tof(tof_rows, target_rate, self._to_rate)
        return {"array": array, "obs": obs, "present": present}

    def _prepare_sequence_arrays(
        self,
        *,
        counter_seq: Optional[np.ndarray],
        acc_seq: np.ndarray,
        rot_seq: np.ndarray,
        thm_seq: Optional[np.ndarray],
        tof_seq: Optional[np.ndarray],
        n_seq_rows: int,
    ) -> Dict[str, Any]:
        """One sequence's raw arrays -> resampled arrays at each branch rate plus observation masks."""
        rates = self.branch_rates()
        layout = self._sequence_layout(counter_seq, n_seq_rows)
        imu = self._prepare_imu(layout, acc_seq, rot_seq)
        prepared: Dict[str, Any] = {
            "imu": imu["array"], "obs_axes": imu["obs_axes"], "q_obs": imu["q_obs"],
            "row_present": imu["row_present"],
            "present": {"imu": imu["present"], "thm": False, "tof": False},
            "thm_seq_baseline": float("nan"),
        }
        if "thm" in rates and thm_seq is not None:
            thm = self._prepare_thm(layout, thm_seq, rates["thm"])
            prepared["present"]["thm"] = thm["present"]
            prepared["thm_seq_baseline"] = thm["thm_seq_baseline"]
            prepared["thm"], prepared["obs_thm"] = thm["array"], thm["obs"]
        if "tof" in rates and tof_seq is not None:
            tof = self._prepare_tof(layout, tof_seq, rates["tof"])
            prepared["present"]["tof"] = tof["present"]
            prepared["tof"], prepared["obs_tof"] = tof["array"], tof["obs"]
        return prepared


    def _linear_acceleration(self, acc, quats, q_obs, fs):
        """Per-row quaternion gravity removal via SciPy Rotation, with high-pass / mean fallback for invalid rows."""
        return remove_gravity_quaternion(
            acc,
            quats,
            q_valid=q_obs,
            mode=self.linear_acc_mode,
            frame=self.linear_acc_frame,
            fs=fs,
            highpass_hz=float(self.highpass_hz),
            use_highpass_fallback=bool(self.use_highpass_fallback),
        )

    def _thermopile(self, rows, obs_rows, target, to_rate):
        _, _, thm, _, _ = self._modes()
        native = float(self.thm_native_sampling_rate)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(np.where(np.isfinite(rows), rows, np.nan), axis=1) if np.isfinite(rows).any() else np.full(len(rows), np.nan)
        base, obs = to_rate(rows, native, target, obs_rows)
        mean_r, _ = to_rate(mean[:, None], native, target, obs_rows)
        if not np.isfinite(rows).any():
            base = np.zeros_like(base)
            mean_r = np.zeros_like(mean_r)
        else:
            if self.filter_mode != "none" and len(base):
                base = apply_filter_1d_or_2d(base, target, method=self.filter_mode)
                mean_r = np.mean(base, axis=1, keepdims=True)
            if self.baseline_mode == "first_n_seconds" and len(base):
                n_b = max(1, min(len(base), seconds_to_samples(0.5, target)))
                base = base - np.mean(base[:n_b], axis=0, keepdims=True)
                mean_r = np.mean(base, axis=1, keepdims=True)
            elif self.baseline_mode == "sequence_mean" and len(base):
                base = base - np.mean(base, axis=0, keepdims=True)
                mean_r = np.mean(base, axis=1, keepdims=True)
        centered = base - mean_r
        diff = np.vstack([np.zeros((1, base.shape[1])), np.diff(base, axis=0)]) if len(base) else base
        cdiff = np.vstack([np.zeros((1, base.shape[1])), np.diff(centered, axis=0)]) if len(base) else base
        parts = []
        if "raw" in thm:
            parts.append(base)
        if "centered" in thm or "centered_diff" in thm:
            parts.append(centered)
        if "diff" in thm or "centered_diff" in thm:
            parts.append(cdiff if "centered_diff" in thm and "diff" not in thm else diff)
        if "diff_per_second" in thm:
            parts.append(diff * float(target))
        if "centered_diff_per_second" in thm:
            parts.append(cdiff * float(target))
        if "pooled_stats" in thm:
            p_stats = np.stack([
                np.std(base, axis=1),
                np.min(base, axis=1),
                np.max(base, axis=1),
            ], axis=1) if len(base) else np.zeros((0, 3))
            parts.append(p_stats)
        parts.append(mean_r)
        return np.concatenate(parts, axis=1), obs

    def _tof(self, rows, target, to_rate):
        _, _, _, tof, _ = self._modes()
        native = float(self.tof_native_sampling_rate)
        valid = np.isfinite(rows)
        any_valid = valid.any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sensors = rows.reshape(len(rows), TOF_SHAPE[0], -1)
            pooled = np.stack([np.nanmean(rows, axis=1), np.nanstd(rows, axis=1), np.nanmin(rows, axis=1),
                               np.nanmax(rows, axis=1), valid.mean(axis=1)], axis=1)
            s_mean = np.nanmean(sensors, axis=2)
            s_std = np.nanstd(sensors, axis=2)
        pooled[~any_valid, :4] = np.nan
        pooled[:, 4] = np.where(any_valid | True, pooled[:, 4], 0.0)
        s_mean[~valid.reshape(len(rows), TOF_SHAPE[0], -1).any(axis=2)] = np.nan
        s_std[~valid.reshape(len(rows), TOF_SHAPE[0], -1).any(axis=2)] = np.nan
        parts = []
        if "raw" in tof:
            if self.tof_fill_mode == "far_500":
                raw = np.where(valid, rows, 500.0)
            elif self.tof_fill_mode == "far_255":
                raw = np.where(valid, rows, 255.0)
            elif self.tof_fill_mode == "zero":
                raw = np.where(valid, rows, 0.0)
            else:
                raw = rows
            parts.append(raw)
        stats = [pooled[:, :1]]
        if "pooled_stats" in tof:
            stats.append(pooled[:, 1:])
        if "sensor_stats" in tof:
            stats += [s_mean, s_std]
        parts.append(np.concatenate(stats, axis=1))
        if "block_2x2" in tof:
            b2, _ = compute_tof_block_channels(rows, block_size=2, include_temporal_diff=True)
            parts.append(b2)
        if "block_4x4" in tof:
            b4, _ = compute_tof_block_channels(rows, block_size=4, include_temporal_diff=True)
            parts.append(b4)
        if self.tof_diff_mode:
            s_mean_f = np.nan_to_num(s_mean, nan=0.0)
            s_diff = np.vstack([np.zeros((1, s_mean_f.shape[1])), np.diff(s_mean_f, axis=0)]) if len(s_mean_f) else np.zeros((0, TOF_SHAPE[0]))
            p_mean_f = np.nan_to_num(pooled[:, 0:1], nan=0.0)
            p_diff = np.vstack([np.zeros((1, 1)), np.diff(p_mean_f, axis=0)]) if len(p_mean_f) else np.zeros((0, 1))
            parts.append(np.concatenate([s_diff, p_diff, np.abs(p_diff)], axis=1))
        values = np.concatenate(parts, axis=1)
        out, obs = to_rate(values, native, target, any_valid)
        if not valid.any():
            out = np.zeros_like(out)
        return out, obs

    # -- static features (real OSS backends + modular descriptors + registry families) --
    def _sources(self, chunks) -> Dict[str, Dict[str, np.ndarray]]:
        """Named 1-D series per chunk that static backends are computed from."""
        _, _, _, _, wanted = self._modes()
        names = chunks["channel_names"]
        rates = chunks["rates"]
        has_imu = "imu" in chunks["branches"]
        imu = chunks["branches"]["imu"] if has_imu else None
        imu_mask = chunks["masks"]["imu"] if has_imu else None
        obs_imu = (chunks["obs_axes"].all(axis=-1) & imu_mask) if has_imu else None
        sources: Dict[str, Dict[str, np.ndarray]] = {}

        def channel(branch, label):
            return chunks["branches"][branch][:, :, names[branch].index(label)]

        def vector(prefix):
            idx = [names["imu"].index(f"{prefix}_{a}") for a in "xyz"]
            return imu[:, :, idx]

        if has_imu and "acc_mag" in wanted and "acc_x" in names["imu"]:
            sources["acc_mag"] = {"x": np.linalg.norm(vector("acc"), axis=-1), "fs": rates["imu"], "obs": obs_imu,
                                  "mask": imu_mask, "branch": 0}
        if has_imu and "lin_mag" in wanted and "lin_x" in names["imu"]:
            sources["lin_mag"] = {"x": np.linalg.norm(vector("lin"), axis=-1), "fs": rates["imu"], "obs": obs_imu,
                                  "mask": imu_mask, "branch": 0}
        if has_imu and "ang_speed" in wanted and "ang_x" in names["imu"]:
            sources["ang_speed"] = {"x": np.linalg.norm(vector("ang"), axis=-1), "fs": rates["imu"],
                                    "obs": chunks["q_obs"] & imu_mask, "mask": imu_mask, "branch": 0}
        if "thm_mean" in wanted and "thm" in rates:
            sources["thm_mean"] = {"x": channel("thm", "thm_mean"), "fs": rates["thm"],
                                   "obs": chunks["obs_thm"] & chunks["masks"]["thm"],
                                   "mask": chunks["masks"]["thm"], "branch": 1}
        if "tof_mean" in wanted and "tof" in rates:
            sources["tof_mean"] = {"x": channel("tof", "tof_mean"), "fs": rates["tof"],
                                   "obs": chunks["obs_tof"] & chunks["masks"]["tof"],
                                   "mask": chunks["masks"]["tof"], "branch": 2}
        return sources

    def tsfel_config(self):
        """Real TSFEL feature dictionary for the requested domains / feature names."""
        try:
            return build_tsfel_config(domains=self.tsfel_domains, features=self.tsfel_features)
        except ValueError as exc:
            raise InvalidParams(str(exc)) from exc

    def tsfresh_settings(self, fs: float, n: int):
        """Real TSFresh settings whose FFT / autocorrelation indices follow the sensor's rate."""
        return build_tsfresh_fc_parameters(
            fs, n, profile=self.tsfresh_profile, fft_bands=self.tsfresh_fft_bands
        )

    def _external_static_features(self, sources: Mapping[str, Mapping[str, Any]]) -> Dict[str, np.ndarray]:
        """Dispatch static feature extraction to the real registered OSS backend."""
        backend_name = self.static_backend
        if backend_name in {None, "none"} or not sources:
            return {}
        backend = FEATURE_REGISTRY.get_backend(str(backend_name))
        cfg = {
            "tsfel_domains": self.tsfel_domains,
            "tsfel_features": self.tsfel_features,
            "tsfresh_profile": self.tsfresh_profile,
            "tsfresh_fft_bands": self.tsfresh_fft_bands,
            "min_observed_fraction": float(self.min_observed_fraction),
        }
        return backend.compute_features(sources, cfg)

    def _branch_identity(self, chunks, branch: str) -> str:
        """Stable identity for one branch without hashing it when raw-cached."""
        branch_keys = chunks.get("_branch_keys") or {}
        if branch in branch_keys:
            return str(branch_keys[branch])
        parts: List[Any] = [
            branch, chunks["branches"][branch], chunks["masks"][branch],
            chunks["channel_names"].get(branch, []), chunks["rates"].get(branch),
        ]
        branch_index = MODALITIES.index(branch)
        if "present" in chunks:
            parts.append(chunks["present"][:, branch_index])
        if branch == "imu":
            for key in ("obs_axes", "q_obs", "row_present"):
                if key in chunks:
                    parts.append(chunks[key])
        else:
            if f"obs_{branch}" in chunks:
                parts.append(chunks[f"obs_{branch}"])
            if branch == "thm" and "thm_seq_baseline" in chunks:
                parts.append(chunks["thm_seq_baseline"])
        return _hash_parts(parts)

    def _descriptor_imu_features(self, chunks, opts):
        rates = chunks["rates"]
        names = chunks["channel_names"]["imu"]
        imu, imu_mask = chunks["branches"]["imu"], chunks["masks"]["imu"]
        acc_idx = [names.index(f"acc_{a}") for a in "xyz"] if "acc_x" in names else None
        lin_idx = [names.index(f"lin_{a}") for a in "xyz"] if "lin_x" in names else None
        ang_idx = [names.index(f"ang_{a}") for a in "xyz"] if "ang_x" in names else None
        fs = rates["imu"]
        naming_mode = str(self.descriptor_naming)
        reports, rows, schema = [], [], None
        for i in range(len(imu)):
            length = int(imu_mask[i].sum())
            window = imu[i, :length].astype(float)
            present = chunks["present"][i, 0]
            nan3 = np.full((length, 3), np.nan)
            src = {
                "raw": window[:, acc_idx] if acc_idx else nan3, "observed": chunks["obs_axes"][i, :length] & present,
                "linear": window[:, lin_idx] if lin_idx else nan3,
                "rotation": window[:, ang_idx] if ang_idx else nan3,
                "rotation_observed": chunks["q_obs"][i, :length] & present,
                "counter": np.arange(length, dtype=float), "dt": np.full(length, 1.0 / fs),
                "row_present": chunks["row_present"][i, :length],
            }
            feats, report = summarize_imu_window(src, fs, opts, naming_mode=naming_mode)
            keys = list(feats)
            if schema is None:
                schema = keys
            elif schema != keys:
                raise AssertionError("Signal descriptor summary schema changed between windows")
            report["sequence_id"] = str(chunks["sequence_ids"][i])
            rows.append([feats[k] for k in keys])
            reports.append(report)
        if schema is None:
            schema = list(summarize_imu_window(
                {"raw": np.zeros((32, 3)), "observed": np.zeros((32, 3), bool),
                 "linear": np.zeros((32, 3)), "rotation": np.zeros((32, 3)),
                 "rotation_observed": np.zeros(32, bool),
                 "counter": np.arange(32, dtype=float), "dt": np.full(32, 1.0 / fs)},
                fs, opts, naming_mode=naming_mode)[0])
        arr = np.asarray(rows, dtype=np.float32).reshape(len(rows), len(schema))
        columns = {name: arr[:, j] for j, name in enumerate(schema)}
        return columns, (reports if opts.quality is not None else None)

    def _descriptor_branch_features(self, chunks, opts, branch: str):
        branch_index = MODALITIES.index(branch)
        rates = chunks["rates"]
        naming_mode = str(self.descriptor_naming)
        rows, schema = [], None
        for i in range(len(chunks["branches"][branch])):
            length = int(chunks["masks"][branch][i].sum())
            series = chunks["branches"][branch][
                i, :length, names_index(chunks, branch, f"{branch}_mean")][:, None]
            observed = chunks[f"obs_{branch}"][i, :length] & chunks["present"][i, branch_index]
            feats = summarize_branch_window(
                series.astype(float), observed, rates[branch], opts, branch,
                naming_mode=naming_mode)
            keys = list(feats)
            if schema is None:
                schema = keys
            elif schema != keys:
                raise AssertionError("Signal descriptor summary schema changed between windows")
            rows.append([feats[k] for k in keys])
        if schema is None:
            schema = list(summarize_branch_window(
                np.zeros((32, 1)), np.zeros(32, bool), rates[branch], opts, branch,
                naming_mode=naming_mode))
        arr = np.asarray(rows, dtype=np.float32).reshape(len(rows), len(schema))
        return {name: arr[:, j] for j, name in enumerate(schema)}

    def _signal_descriptor_features(self, chunks):
        opts = self.signal_descriptor_options()
        if opts is None or "imu" not in chunks["branches"]:
            return {}, None
        columns, reports = self._descriptor_imu_features(chunks, opts)
        motion, spectral = opts.mode_names()
        if motion or spectral:
            for branch in ("thm", "tof"):
                if branch in (opts.branch_names() - {"imu"}) and branch in chunks["rates"]:
                    columns.update(self._descriptor_branch_features(chunks, opts, branch))
        return columns, reports

    def _signal_descriptor_schema_probe(self, chunks):
        opts = self.signal_descriptor_options()
        fs = chunks["rates"]["imu"]
        length = 32
        naming_mode = str(self.descriptor_naming)
        src = {"raw": np.zeros((length, 3)), "observed": np.zeros((length, 3), bool),
               "linear": np.zeros((length, 3)), "rotation": np.zeros((length, 3)),
               "rotation_observed": np.zeros(length, bool),
               "counter": np.arange(length, dtype=float), "dt": np.full(length, 1 / fs)}
        feats, _ = summarize_imu_window(src, fs, opts, naming_mode=naming_mode)
        motion, spectral = opts.mode_names()
        if motion or spectral:
            for branch in opts.branch_names() - {"imu"}:
                if branch in chunks["rates"]:
                    feats.update(
                        summarize_branch_window(
                            np.zeros((length, 1)), np.zeros(length, bool),
                            chunks["rates"][branch], opts, branch, naming_mode=naming_mode,
                        )
                    )
        return list(feats)

    def _family_config(self) -> Dict[str, Any]:
        return {
            "orientation_features": self.orientation_features,
            "vibration_features": self.vibration_features,
            "tof_spatial_features": self.tof_spatial_features,
            "tof_temporal_features": self.tof_temporal_features,
            "thermal_features": self.thermal_features,
            "cross_modal_features": self.cross_modal_features,
            "events_complexity_features": self.events_complexity_features,
            "extra_feature_families": self.extra_feature_families,
        }

    def _cached_columns(self, kind: str, key_parts: Sequence[Any], compute) -> Dict[str, np.ndarray]:
        """Cache one static-feature piece; ``compute`` is a bound method."""
        key = _hash_parts([CACHE_VERSION, kind] + list(key_parts))
        hit = _cache_get(key, kind)
        if hit is not None:
            return dict(hit["columns"])
        columns = compute()
        stored = _cache_put(key, {"columns": dict(columns)})
        return dict(stored["columns"])

    def _external_source_columns(self, chunks, source_name: str, source) -> Dict[str, np.ndarray]:
        branch = MODALITIES[int(source["branch"])]
        branch_keys = chunks.get("_branch_keys") or {}
        if branch in branch_keys:
            identity: Any = branch_keys[branch]
        else:
            identity = _hash_parts([source["x"], source["obs"], source["mask"]])
        return self._cached_columns(
            f"external_{source_name}",
            [self.static_backend, source_name, identity, source["fs"],
             self.tsfel_domains, self.tsfel_features, self.tsfresh_profile,
             self.tsfresh_fft_bands, float(self.min_observed_fraction)],
            lambda: self._external_static_features({source_name: source}),
        )

    def _descriptor_columns_cached(self, chunks):
        opts = self.signal_descriptor_options()
        if opts is None or "imu" not in chunks["branches"]:
            return {}, None
        opts_params = opts.get_params(deep=True)
        imu_key_parts: List[Any] = [
            self._branch_identity(chunks, "imu"), opts_params, self.descriptor_naming]
        if opts.quality is not None:
            imu_key_parts.append(_array_fingerprint(
                np.asarray(chunks["sequence_ids"]).astype(str)))
        imu_entry_key = _hash_parts([CACHE_VERSION, "descriptor_imu"] + imu_key_parts)
        hit = _cache_get(imu_entry_key, "descriptor_imu")
        if hit is not None:
            columns = dict(hit["columns"])
            reports = hit.get("reports")
        else:
            computed_columns, reports = self._descriptor_imu_features(chunks, opts)
            stored = _cache_put(
                imu_entry_key, {"columns": computed_columns, "reports": reports})
            columns = dict(stored["columns"])
            reports = stored.get("reports")
        motion, spectral = opts.mode_names()
        if motion or spectral:
            for branch in ("thm", "tof"):
                if branch in (opts.branch_names() - {"imu"}) and branch in chunks["rates"]:
                    columns.update(self._cached_columns(
                        f"descriptor_{branch}",
                        [self._branch_identity(chunks, branch), opts_params,
                         self.descriptor_naming],
                        lambda branch=branch: self._descriptor_branch_features(
                            chunks, opts, branch),
                    ))
        return columns, reports

    def _family_columns_cached(self, chunks, manifest) -> Dict[str, np.ndarray]:
        family_inputs = {
            "orientation_posture": ("imu",),
            "vibration_multiaxial": ("imu",),
            "tof_spatial": ("tof",),
            "tof_temporal": ("tof",),
            "thermal_dynamics": ("thm",),
            "cross_modal": ("imu", "thm", "tof"),
            "events_complexity": ("imu", "thm", "tof"),
        }
        config = self._family_config()
        available_inputs = set(chunks.get("branches", {}).keys()) | set(chunks.keys())
        rates = chunks.get("rates", {})
        columns: Dict[str, np.ndarray] = {}
        for spec in FEATURE_REGISTRY.enabled_specs(config, available_inputs):
            inputs = family_inputs.get(spec.name)
            if inputs is None:
                inputs = tuple(name for name in MODALITIES if name in chunks["branches"])
                config_key_parts: List[Any] = [config]
            else:
                inputs = tuple(name for name in inputs if name in chunks["branches"])
                config_key_parts = [{spec.config_key: config.get(spec.config_key)}]
            identities = [self._branch_identity(chunks, name) for name in inputs]
            produced = self._cached_columns(
                f"family_{spec.name}",
                identities + config_key_parts,
                lambda spec=spec: {
                    name: np.asarray(array, dtype=np.float32)
                    for name, array in spec.function(chunks, config).items()},
            )
            if not produced:
                continue
            family_fs = rates.get(spec.required_inputs[0], rates.get("imu")) if spec.required_inputs else rates.get("imu")
            for feat_name, array in produced.items():
                columns[feat_name] = array
                manifest.add(
                    FeatureManifestEntry(
                        feature_name=feat_name,
                        canonical_name=feat_name,
                        family=spec.name,
                        library=spec.library_used,
                        fs=float(family_fs) if family_fs is not None else None,
                        units=spec.units,
                        scope=spec.scope,
                        version=spec.version,
                        config={spec.config_key: config.get(spec.config_key, spec.default_enabled)},
                    )
                )
        return columns

    def featurize(self, chunks: Dict[str, Any]) -> Dict[str, Any]:
        """Static features cached per sensor source / descriptor branch / family."""
        return self._featurize_impl(chunks)

    def _featurize_impl(self, chunks: Dict[str, Any]) -> Dict[str, Any]:
        """Attach static features (OSS backends + signal descriptors + registered families + presence flags)."""
        n = len(chunks["sequence_ids"])
        rates = chunks["rates"]
        manifest = FeatureManifest(
            algo_version=ALGO_VERSION,
            feature_version=FEATURE_VERSION,
            extractor_class=type(self).__name__,
            rates=dict(rates),
        )
        for b_name, ch_list in chunks["channel_names"].items():
            b_fs = float(rates.get(b_name, next(iter(rates.values()))))
            for ch in ch_list:
                manifest.add(
                    FeatureManifestEntry(
                        feature_name=f"{b_name}:{ch}",
                        canonical_name=f"{b_name}:{ch}",
                        family=f"branch_{b_name}",
                        library="scipy/numpy",
                        fs=b_fs,
                        units="sensor_native",
                        scope="sample",
                        version=FEATURE_VERSION,
                    )
                )

        columns: Dict[str, np.ndarray] = {}
        backend = self.static_backend
        if backend not in {None, "none"} and n:
            sources = self._sources(chunks)
            for source_name, source in sources.items():
                ext_cols = self._external_source_columns(chunks, source_name, source)
                columns.update(ext_cols)
                for feat_name in ext_cols:
                    manifest.add(
                        FeatureManifestEntry(
                            feature_name=feat_name,
                            canonical_name=feat_name,
                            family=f"external_{backend}",
                            library=str(backend),
                            fs=float(rates["imu"]),
                            units="mixed",
                            scope="window",
                            version=FEATURE_VERSION,
                        )
                    )
        generic = list(columns)

        check_extraction_deadline("static backend")
        descriptor_cols, reports = self._descriptor_columns_cached(chunks)
        check_extraction_deadline("signal descriptors")
        columns.update(descriptor_cols)
        for feat_name in descriptor_cols:
            canon = LEGACY_TO_CANONICAL.get(feat_name, feat_name)
            legacy = CANONICAL_TO_LEGACY.get(feat_name, feat_name if feat_name.startswith("noop_") else None)
            manifest.add(
                FeatureManifestEntry(
                    feature_name=feat_name,
                    canonical_name=canon,
                    legacy_alias=legacy,
                    family="signal_descriptors",
                    library="scipy/numpy",
                    fs=float(rates["imu"]),
                    units="physical",
                    scope="window",
                    version=FEATURE_VERSION,
                )
            )

        family_cols = self._family_columns_cached(chunks, manifest)
        check_extraction_deadline("domain families")
        columns.update(family_cols)

        ms_scales = self._parsed_window_seconds_list()
        if ms_scales and n and "imu" in chunks["branches"]:
            ms_cols = self._cached_columns(
                "multiscale",
                [self._branch_identity(chunks, "imu"), ms_scales],
                lambda: compute_multiscale_window_summaries(
                    chunks["branches"]["imu"],
                    chunks["masks"]["imu"],
                    chunks["channel_names"]["imu"],
                    float(rates["imu"]),
                    window_seconds_list=ms_scales,
                ),
            )
            columns.update(ms_cols)
            for feat_name in ms_cols:
                manifest.add(
                    FeatureManifestEntry(
                        feature_name=feat_name,
                        canonical_name=feat_name,
                        family="multiscale",
                        library="tsflex" if TSFLEX_AVAILABLE else "numpy",
                        fs=float(rates["imu"]),
                        units="m/s^2",
                        scope="window",
                        version=FEATURE_VERSION,
                    )
                )

        if self.sequence_aggregation_features and n:
            src_names = list(columns.keys())
            src_mat = (
                np.column_stack([np.asarray(columns[k], dtype=np.float32) for k in src_names])
                if src_names else np.zeros((n, 0), dtype=np.float32)
            )
            agg_entry_key = _hash_parts([
                CACHE_VERSION, "sequence_aggregation", src_names, src_mat,
                np.asarray(chunks["sequence_ids"]).astype(str),
                chunks.get("window_starts_s"), chunks.get("sequence_durations_s"),
            ])
            agg_hit = _cache_get(agg_entry_key, "sequence_aggregation")
            if agg_hit is not None:
                agg_mat, agg_names = agg_hit["matrix"], list(agg_hit["names"])
            else:
                agg_mat, agg_names = aggregate_window_features_by_sequence(
                    src_mat,
                    src_names,
                    chunks["sequence_ids"],
                    window_starts_s=chunks.get("window_starts_s"),
                    seq_durations_s=chunks.get("sequence_durations_s"),
                )
                stored = _cache_put(
                    agg_entry_key, {"matrix": agg_mat, "names": list(agg_names)})
                agg_mat, agg_names = stored["matrix"], list(stored["names"])
            for j, fn in enumerate(agg_names):
                columns[fn] = agg_mat[:, j]
                manifest.add(
                    FeatureManifestEntry(
                        feature_name=fn,
                        canonical_name=fn,
                        family="sequence_aggregation",
                        library="scipy.stats/numpy",
                        fs=None,
                        units="mixed",
                        scope="sequence",
                        version=FEATURE_VERSION,
                    )
                )

        emit_mods = MODALITIES if self.modalities == "all" else tuple(m for m in MODALITIES if m in self.active_modalities())
        for j, name in enumerate(MODALITIES):
            if name in emit_mods:
                flag_name = f"present_{name}"
                columns[flag_name] = chunks["present"][:, j].astype(np.float32)
                manifest.add(
                    FeatureManifestEntry(
                        feature_name=flag_name,
                        canonical_name=flag_name,
                        family="modality_presence",
                        library="numpy",
                        fs=None,
                        units="bool",
                        scope="window",
                        version=FEATURE_VERSION,
                    )
                )

        expected = getattr(self, "static_names_", None)
        names = list(expected) if expected is not None else list(columns)
        matrix = np.zeros((n, len(names)), dtype=np.float32)
        for j, name in enumerate(names):
            if name in columns:
                matrix[:, j] = np.nan_to_num(np.asarray(columns[name], dtype=np.float32), nan=0.0,
                                             posinf=0.0, neginf=0.0)
        self.feature_manifest_ = manifest
        out = dict(chunks)
        out.update(
            static=matrix,
            static_names=names,
            descriptor_feature_names=list(descriptor_cols),
            generic_feature_names=generic,
            domain_feature_names=list(family_cols),
            feature_manifest=manifest,
            _static_key=_hash_parts([CACHE_VERSION, "static", names, matrix]),
        )
        if reports is not None:
            out["descriptor_quality"] = reports
        return out


    # -- scaling -----------------------------------------------------------------
    def _fit_center_scale(self, arr_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit per-column (center, scale) via sklearn StandardScaler / RobustScaler or identity."""
        n_cols = arr_2d.shape[1]
        if self.scaling_mode == "none" or len(arr_2d) == 0 or n_cols == 0:
            return np.zeros(n_cols, dtype=np.float32), np.ones(n_cols, dtype=np.float32)
        if self.scaling_mode == "robust":
            from sklearn.preprocessing import RobustScaler
            sc = RobustScaler().fit(arr_2d)
            center = np.nan_to_num(sc.center_, nan=0.0)
            scale = np.where(np.isfinite(sc.scale_) & (sc.scale_ > 1e-6), sc.scale_, 1.0)
            return center.astype(np.float32), scale.astype(np.float32)
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(arr_2d)
        center = np.nan_to_num(sc.mean_, nan=0.0)
        scale = np.where(np.isfinite(sc.scale_) & (sc.scale_ > 1e-6), sc.scale_, 1.0)
        return center.astype(np.float32), scale.astype(np.float32)

    def _cached_center_scale(self, kind, key_parts, compute):
        key = _hash_parts([CACHE_VERSION, kind] + list(key_parts))
        hit = _cache_get(key, kind)
        if hit is not None:
            return hit["center"].copy(), hit["scale"].copy()
        center, scale = compute()
        stored = _cache_put(key, {"center": center, "scale": scale})
        return stored["center"].copy(), stored["scale"].copy()

    def fit_scalers(self, chunks: Dict[str, Any]):
        """Per-channel center/scale over present, real (unpadded) samples; static column scaling."""
        self.channel_names_ = {k: list(v) for k, v in chunks["channel_names"].items()}
        self.rates_ = dict(chunks["rates"])
        self.scalers_ = {}
        obs_map = {
            "imu": chunks["obs_axes"].all(axis=-1) if "obs_axes" in chunks else None,
            "thm": chunks.get("obs_thm"),
            "tof": chunks.get("obs_tof"),
        }
        for j, name in enumerate(MODALITIES):
            if name not in chunks["branches"]:
                continue
            arr = chunks["branches"][name]
            mask = chunks["masks"][name] & chunks["present"][:, j][:, None]
            if self.scale_observed_only and obs_map.get(name) is not None:
                obs_mask = mask & obs_map[name]
                if obs_mask.any():
                    mask = obs_mask
            self.scalers_[name] = self._cached_center_scale(
                f"scaler_{name}",
                [self._branch_identity(chunks, name), self.scaling_mode,
                 bool(self.scale_observed_only)],
                lambda arr=arr, mask=mask: self._fit_center_scale(arr[mask]),
            )
        static = chunks["static"]
        static_identity = chunks.get("_static_key") or _hash_parts(
            [list(chunks["static_names"]), static])
        self.static_scaler_ = self._cached_center_scale(
            "scaler_static", [static_identity, self.scaling_mode],
            lambda: self._fit_center_scale(static))
        self.static_names_ = list(chunks["static_names"])
        self.descriptor_feature_names_ = list(chunks["descriptor_feature_names"])
        if "feature_manifest" in chunks:
            self.feature_manifest_ = chunks["feature_manifest"]
        return self

    def scale(self, chunks: Dict[str, Any]) -> Dict[str, Any]:
        """Standardise branch tensors and static features; absent modalities stay exactly zero."""
        out = dict(chunks)
        branches = {}
        for j, name in enumerate(MODALITIES):
            if name not in chunks["branches"]:
                continue
            mean, std = self.scalers_[name]
            arr = np.array(chunks["branches"][name], dtype=np.float32, copy=True)
            arr -= mean; arr /= std
            _bound = float(self.static_clip) * 5 if self.static_clip is not None else 1e4
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=_bound, neginf=-_bound)
            np.clip(arr, -_bound, _bound, out=arr)
            arr *= chunks["masks"][name][:, :, None]
            arr *= chunks["present"][:, j][:, None, None]
            branches[name] = arr
        out["branches"] = branches
        mean, std = self.static_scaler_
        static = np.array(chunks["static"], dtype=np.float32, copy=True)
        static -= mean; static /= std
        _sbound = float(self.static_clip) if self.static_clip is not None else 1e4
        np.nan_to_num(static, copy=False, nan=0.0, posinf=_sbound, neginf=-_sbound)
        np.clip(static, -_sbound, _sbound, out=static)
        out["static"] = static
        return out

    def select_static_top_k(self, scaled_chunks: Dict[str, Any], y_windows: np.ndarray, k: Optional[int]):
        """Keep the ``k`` static features with the highest ANOVA F-score against the labels.

        Must be called right after ``fit_scalers`` on TRAINING data only. It narrows
        ``static_names_`` and ``static_scaler_`` so every later ``featurize`` / ``scale`` /
        ``transform_chunks`` call (augmentation, validation, predict, importance) emits the
        same reduced column set. ``present_*`` flags are always kept and do not count toward ``k``.
        Returns ``(keep_idx, scores)`` where ``keep_idx`` indexes the pre-selection columns.
        """
        names = list(self.static_names_)
        protected = [j for j, n in enumerate(names) if n.startswith("present_")]
        candidates = [j for j in range(len(names)) if j not in set(protected)]
        y_windows = np.asarray(y_windows)
        if k is None or int(k) >= len(candidates) or len(np.unique(y_windows)) < 2:
            return np.arange(len(names)), None
        from sklearn.feature_selection import f_classif
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f_vals, _ = f_classif(np.asarray(scaled_chunks["static"])[:, candidates], y_windows)
        f_vals = np.nan_to_num(np.asarray(f_vals, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        order = np.argsort(-f_vals, kind="stable")[: int(k)]
        keep = np.array(sorted(set(protected) | {candidates[i] for i in order}), dtype=int)
        mean, std = self.static_scaler_
        self.static_scaler_ = (mean[keep], std[keep])
        self.static_names_ = [names[j] for j in keep]
        scores = {names[candidates[i]]: float(f_vals[i]) for i in range(len(candidates))}
        return keep, scores

    def select_finetuning_sequences(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Return the valid sequence dataframe for holdout/internal-validation evaluation."""
        return X.copy()


def names_index(chunks, branch, label):
    return chunks["channel_names"][branch].index(label)


# ---------------------------------------------------------------------------
# 5. Augmentation (swappable TsaugAdapter isolating archived tsaug)
# ---------------------------------------------------------------------------

AUGMENTATIONS = ("jitter", "noise", "scaling", "magnitude_warp", "time_warp", "time_shift", "crop",
                 "temporal_mask", "channel_drop")
_TIMING_OPS = {"time_warp", "time_shift", "crop"}


class TSAugmentor(BaseAugmentor):
    """Training-time augmentation of per-modality window tensors via ``TsaugAdapter``.

    Every knob is an sklearn parameter, so grid / Bayesian / evolutionary searches tune
    them directly.  All ``tsaug`` calls are isolated behind ``augmentation.TsaugAdapter``
    so the upstream archived dependency can be swapped cleanly.

    When ``per_modality_augmentation=True``, IMU receives Gaussian jitter/scaling with
    automatic unit-norm quaternion protection on ``rot_w/x/y/z``, while thermopile and
    ToF receive uniform noise and gentle drift/dropout so thermal baselines are not
    distorted by acceleration-scale Gaussian jitter.
    """

    def __init__(
        self, prob=0.0, per_aug_prob=0.5, augmentations=None, n_copies=1,
        jitter_sigma=0.0, noise_std=0.0, scaling_sigma=0.0,
        warp_sigma=0.0, warp_num_knots=4,
        time_warp_max_speed_ratio=1.0, time_warp_n_speed_change=3,
        time_shift_frac=0.0, crop_frac_range=(1.0, 1.0),
        temporal_num_masks=0, temporal_mask_frac=0.0, temporal_mask_fill="ffill",
        channel_drop_prob=0.0, sensor_drop_prob=0.0, sensor_drop_joint_prob=0.0,
        per_modality_augmentation=False,
        quat_sign_flip_p=0.0, modality_dropout_p=0.0,
        mixup_mode="none", mixup_alpha=0.2,
        time_stretch_range=(1.0, 1.0), time_shift_range=(0.0, 0.0),
        random_state=None,
    ):
        self.prob = prob
        self.per_aug_prob = per_aug_prob
        self.augmentations = augmentations
        self.n_copies = n_copies
        self.jitter_sigma = jitter_sigma
        self.noise_std = noise_std
        self.scaling_sigma = scaling_sigma
        self.warp_sigma = warp_sigma
        self.warp_num_knots = warp_num_knots
        self.time_warp_max_speed_ratio = time_warp_max_speed_ratio
        self.time_warp_n_speed_change = time_warp_n_speed_change
        self.time_shift_frac = time_shift_frac
        self.crop_frac_range = crop_frac_range
        self.temporal_num_masks = temporal_num_masks
        self.temporal_mask_frac = temporal_mask_frac
        self.temporal_mask_fill = temporal_mask_fill
        self.channel_drop_prob = channel_drop_prob
        self.sensor_drop_prob = sensor_drop_prob
        self.sensor_drop_joint_prob = sensor_drop_joint_prob
        self.per_modality_augmentation = per_modality_augmentation
        self.quat_sign_flip_p = quat_sign_flip_p
        self.modality_dropout_p = modality_dropout_p
        self.mixup_mode = mixup_mode
        self.mixup_alpha = mixup_alpha
        self.time_stretch_range = time_stretch_range
        self.time_shift_range = time_shift_range
        self.random_state = random_state

    # -- configuration -------------------------------------------------------
    def crop_range(self) -> Tuple[float, float]:
        value = _structured(self.crop_frac_range)
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise InvalidParams("crop_frac_range must be (low, high)")
        lo, hi = float(value[0]), float(value[1])
        if not 0 < lo <= hi <= 1:
            raise InvalidParams("crop_frac_range must satisfy 0 < low <= high <= 1")
        return lo, hi

    def allowed_ops(self) -> set:
        value = _structured(self.augmentations)
        if value is None:
            return set(AUGMENTATIONS)
        if isinstance(value, str):
            value = value.split("|")
        unknown = set(value) - set(AUGMENTATIONS)
        if unknown:
            raise InvalidParams(f"unknown augmentations {sorted(unknown)}; choose from {AUGMENTATIONS}")
        return set(value)

    def validate(self):
        for name in ("prob", "per_aug_prob", "channel_drop_prob", "sensor_drop_prob", "sensor_drop_joint_prob"):
            if not 0 <= float(getattr(self, name)) <= 1:
                raise InvalidParams(f"{name} must be in [0, 1]")
        if self.sensor_drop_prob >= 1 or self.channel_drop_prob >= 1:
            raise InvalidParams("removal probabilities must stay below 1")
        for name in ("jitter_sigma", "noise_std", "scaling_sigma", "warp_sigma", "time_shift_frac", "temporal_mask_frac"):
            if float(getattr(self, name)) < 0 or not np.isfinite(float(getattr(self, name))):
                raise InvalidParams(f"{name} must be a finite non-negative number")
        if float(self.time_warp_max_speed_ratio) < 1:
            raise InvalidParams("time_warp_max_speed_ratio must be >= 1 (1 disables time warping)")
        if int(self.warp_num_knots) < 1 or int(self.time_warp_n_speed_change) < 1:
            raise InvalidParams("warp knot / speed-change counts must be >= 1")
        if int(self.n_copies) < 0:
            raise InvalidParams("n_copies must be >= 0")
        self.crop_range()
        self.allowed_ops()
        return self

    def transform(self, X):
        return self.augment(X) if isinstance(X, Mapping) else X

    def active_ops(self) -> List[str]:
        allowed = self.allowed_ops()
        lo, hi = self.crop_range()
        strengths = {
            "jitter": self.jitter_sigma > 0, "noise": self.noise_std > 0, "scaling": self.scaling_sigma > 0,
            "magnitude_warp": self.warp_sigma > 0,
            "time_warp": self.time_warp_max_speed_ratio > 1, "time_shift": self.time_shift_frac > 0,
            "crop": hi < 1, "temporal_mask": self.temporal_num_masks > 0 and self.temporal_mask_frac > 0,
            "channel_drop": self.channel_drop_prob > 0,
        }
        return [op for op in AUGMENTATIONS if op in allowed and strengths[op]]

    def enabled(self) -> bool:
        return (self.n_copies > 0 and self.prob > 0 and self.per_aug_prob > 0 and bool(self.active_ops()))

    # -- operations ------------------------------------------------------------
    def augment_array(
        self,
        x,
        rng,
        gate,
        protect=None,
        reference_std=None,
        *,
        modality: str = "imu",
        channel_names: Optional[Sequence[str]] = None,
    ):
        """Augment ``x`` ``(N, T, C)`` -- all samples share the same length ``T``."""
        x = np.asarray(x, dtype=np.float32)
        n, length, channels = x.shape
        out = x.copy()
        protect = np.zeros(n, dtype=bool) if protect is None else np.asarray(protect, dtype=bool)
        ref = np.ones(channels) if reference_std is None else np.where(np.asarray(reference_std) > 1e-9, reference_std, 1.0)
        noise_distr = "uniform" if (self.per_modality_augmentation and modality in {"thm", "tof"}) else "gaussian"

        for op in self.active_ops():
            if self.per_modality_augmentation and modality in {"thm", "tof"} and op == "scaling":
                continue  # Avoid multiplicative gain distortion on calibrated degC / mm sensors
            fire = gate & (rng.random(n) < float(self.per_aug_prob))
            if op in _TIMING_OPS:
                fire &= ~protect
            idx = np.flatnonzero(fire)
            if not len(idx) or length < 4:
                continue
            sub = out[idx]
            seed = int(rng.integers(0, 2 ** 31 - 1))
            if op == "time_shift":
                sub = shift_time(sub, float(self.time_shift_frac), rng)
            elif op == "scaling":
                sub = sub * rng.normal(1.0, float(self.scaling_sigma), size=(len(idx), 1, channels))
            elif op == "jitter":
                sub = TsaugAdapter.add_noise(sub, float(self.jitter_sigma), distr=noise_distr, seed=seed, rng=rng)
            elif op == "noise":
                sub = TsaugAdapter.add_noise(sub / ref, float(self.noise_std), distr=noise_distr, seed=seed, rng=rng) * ref
            elif op == "magnitude_warp":
                sub = TsaugAdapter.multiplicative_drift(
                    sub, float(self.warp_sigma), int(self.warp_num_knots), seed=seed, rng=rng
                )
            elif op == "time_warp":
                sub = TsaugAdapter.time_warp(
                    sub, int(self.time_warp_n_speed_change), float(self.time_warp_max_speed_ratio), seed=seed, rng=rng
                )
            elif op == "crop":
                sub = TsaugAdapter.crop_resize(sub, self.crop_range(), seed=seed, rng=rng)
            elif op == "temporal_mask":
                sub = TsaugAdapter.temporal_dropout(
                    sub, int(self.temporal_num_masks), float(self.temporal_mask_frac), self.temporal_mask_fill,
                    seed=seed, rng=rng,
                )
            elif op == "channel_drop":
                sub = TsaugAdapter.channel_dropout(sub, float(self.channel_drop_prob), seed=seed, rng=rng)
            else:
                raise InvalidParams(f"operation {op!r} has no mapping")
            out[idx] = sub

        if self.per_modality_augmentation and modality == "imu" and channel_names is not None:
            out = TsaugAdapter.protect_quaternion_norm(out, channel_names)
        if float(self.quat_sign_flip_p) > 0.0 and modality == "imu" and channel_names is not None:
            q_idx = [i for i, c in enumerate(channel_names) if c in ("rot_w", "rot_x", "rot_y", "rot_z")]
            if q_idx:
                flip_rows = gate & (rng.random(n) < float(self.quat_sign_flip_p))
                if flip_rows.any():
                    out[np.ix_(np.flatnonzero(flip_rows), np.arange(length), q_idx)] *= -1.0
        ts_range = _structured(self.time_stretch_range)
        if isinstance(ts_range, (tuple, list)) and len(ts_range) == 2 and (float(ts_range[0]) < 1.0 or float(ts_range[1]) > 1.0):
            from scipy.signal import resample as _sp_resample
            lo_s, hi_s = float(ts_range[0]), float(ts_range[1])
            s_idx = np.flatnonzero(gate & (~protect) & (rng.random(n) < float(self.per_aug_prob)))
            for i_s in s_idx:
                factor = float(rng.uniform(lo_s, hi_s))
                new_len = max(4, int(round(length * factor)))
                if new_len != length:
                    stretched = _sp_resample(out[i_s], new_len, axis=0)
                    if new_len >= length:
                        out[i_s] = stretched[:length]
                    else:
                        pad = np.repeat(stretched[-1:], length - new_len, axis=0)
                        out[i_s] = np.vstack([stretched, pad])
        sh_range = _structured(self.time_shift_range)
        if isinstance(sh_range, (tuple, list)) and len(sh_range) == 2 and (abs(float(sh_range[0])) > 0.0 or abs(float(sh_range[1])) > 0.0):
            max_abs = max(abs(float(sh_range[0])), abs(float(sh_range[1])))
            sh_idx = np.flatnonzero(gate & (~protect) & (rng.random(n) < float(self.per_aug_prob)))
            if len(sh_idx):
                out[sh_idx] = shift_time(out[sh_idx], max_abs, rng)
        return out.astype(np.float32, copy=False)

    def augment_chunks(self, chunks: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
        """Return a copy of raw (unscaled) chunks with augmented branch tensors."""
        self.validate()
        out = dict(chunks)
        out.pop("_branch_keys", None)
        out.pop("_layout_key", None)
        out.pop("_static_key", None)
        n = len(chunks["sequence_ids"])
        gate = rng.random(n) < float(self.prob)
        branches = {}
        obs = {"imu": chunks["obs_axes"].all(axis=-1), "thm": chunks.get("obs_thm"), "tof": chunks.get("obs_tof")}
        ch_names_map = chunks.get("channel_names", {})
        for j, name in enumerate(MODALITIES):
            if name not in chunks["branches"]:
                continue
            arr, mask = chunks["branches"][name], chunks["masks"][name]
            lengths = mask.sum(axis=1)
            real = arr[mask & chunks["present"][:, j][:, None]]
            ref_std = real.std(axis=0) if len(real) else np.ones(arr.shape[2])
            observed = obs[name]
            partial = ((~observed) & mask).any(axis=1) if observed is not None else np.zeros(n, dtype=bool)
            new = arr.copy()
            usable = gate & chunks["present"][:, j]
            for length in np.unique(lengths):
                members = np.flatnonzero((lengths == length) & usable)
                if not len(members) or length < 4:
                    continue
                aug = self.augment_array(
                    arr[members, :length],
                    rng,
                    np.ones(len(members), dtype=bool),
                    protect=partial[members],
                    reference_std=ref_std,
                    modality=name,
                    channel_names=ch_names_map.get(name),
                )
                new[members, :length] = aug
            branches[name] = new.astype(np.float32)
        out["branches"] = branches
        return out

    def sample_modality_keep(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(n, 3)`` bool keep-matrix for [imu, thm, tof]; thm/tof drop independently or jointly."""
        keep = np.ones((n, 3), dtype=bool)
        eff_joint = max(float(self.sensor_drop_joint_prob), float(self.modality_dropout_p))
        if eff_joint > 0:
            joint = rng.random(n) < eff_joint
            keep[joint, 1:] = False
        if self.sensor_drop_prob > 0:
            keep[:, 1] &= rng.random(n) >= float(self.sensor_drop_prob)
            keep[:, 2] &= rng.random(n) >= float(self.sensor_drop_prob)
        return keep


# ---------------------------------------------------------------------------
# 6. Network (tsai + custom PyTorch backbones + spatial ToF + fusion + estimator)
# ---------------------------------------------------------------------------

TSAI_ARCHS = (
    "InceptionTimePlus", "ResNetPlus", "FCNPlus", "TCN",
    "TSTPlus", "GRUPlus", "LSTMPlus", "XCMPlus", "Conv1d",
    "se_resnet_bigru", "se_resnet_bilstm", "coord_temp_cnn_mhsa",
    "transformer_gru", "modernbert_seq", "vision_2d_grid", "bigru_attention",
)
FUSION_TYPES = ("concat", "attention", "gated", "cross_attention")
POOLING_MODES = ("default", "concat_pool", "attention")
TOF_SPATIAL_MODES = ("auto", "conv2d", "2d_cnn", "3d_spatiotemporal", "rolling_stats", "tabular_stats", "flat", "none")
ACTIVATIONS = ("relu", "gelu", "silu", "elu")
OPTIMIZERS = ("adamw", "adam", "sgd", "muon_aux_adam")
TARGET_MODES = ("gesture", "composite_gesture_orient_phase")
MIXUP_MODES = ("none", "standard", "phase_matched")
TTA_MODES = ("none", "time_stretch_shift")
LOSS_NAMES = ("cross_entropy", "focal")
LR_SCHEDULERS = ("cosine", "plateau", "onecycle", "none")
SEQUENCE_AGGREGATIONS = ("mean_proba", "last_window", "majority_vote")

_TSAI_MODEL_CACHE: Optional[Dict[str, Any]] = None


def _get_tsai_classes() -> Dict[str, Any]:
    """Lazily import tsai model classes so module import stays fast."""
    global _TSAI_MODEL_CACHE
    if _TSAI_MODEL_CACHE is not None:
        return _TSAI_MODEL_CACHE
    _require(TSAI_AVAILABLE, "tsai")
    from tsai.models.all import (
        FCNPlus, GRUPlus, InceptionTimePlus, LSTMPlus,
        ResNetPlus, TCN, TSTPlus, XCMPlus,
    )
    _TSAI_MODEL_CACHE = {
        "InceptionTimePlus": InceptionTimePlus,
        "ResNetPlus": ResNetPlus,
        "FCNPlus": FCNPlus,
        "TCN": TCN,
        "TSTPlus": TSTPlus,
        "GRUPlus": GRUPlus,
        "LSTMPlus": LSTMPlus,
        "XCMPlus": XCMPlus,
    }
    return _TSAI_MODEL_CACHE


_ACT_CLASSES: Dict[str, type] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "elu": nn.ELU,
}


def _make_activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key in _ACT_CLASSES:
        return _ACT_CLASSES[key]()
    raise InvalidParams(f"activation must be one of {ACTIVATIONS}, got {name!r}")


class _Conv1dBackbone(nn.Module):
    """Lightweight residual 1-D CNN backbone expecting (B, C_in, T) and returning (B, C_out)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 3, ks: int = 7,
                 conv_dropout: float = 0.0, fc_dropout: float = 0.0, use_bn: bool = True,
                 concat_pool: bool = False, act: str = "gelu"):
        super().__init__()
        nf = max(4, int(nf))
        depth = max(1, int(depth))
        ks = max(3, int(ks)) | 1
        blocks: List[nn.Module] = []
        in_ch = int(c_in)
        for i in range(depth):
            out_ch = nf if i == 0 else nf
            block = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding=ks // 2, bias=not use_bn),
                nn.BatchNorm1d(out_ch) if use_bn else nn.Identity(),
                _make_activation(act),
                nn.Dropout(float(conv_dropout)) if conv_dropout > 0 else nn.Identity(),
            )
            blocks.append(block)
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.concat_pool = bool(concat_pool)
        pool_dim = nf * 2 if self.concat_pool else nf
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(pool_dim, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.blocks:
            out = block(h)
            h = out + h if out.shape == h.shape else out
        if self.concat_pool:
            pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        else:
            pooled = h.mean(dim=-1)
        return self.head(pooled)


class _SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel recalibration for 1D feature maps (B, C, T)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(4, channels // max(1, int(reduction)))
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class _SEResNetBiRNNBackbone(nn.Module):
    """Residual SE-1D-CNN + BiGRU/BiLSTM + Additive Attention pooling (B, C_in, T) -> (B, C_out)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 3, ks: int = 7,
                 conv_dropout: float = 0.0, fc_dropout: float = 0.0, use_bn: bool = True,
                 act: str = "gelu", rnn_type: str = "gru", bidirectional: bool = True):
        super().__init__()
        nf = max(8, int(nf))
        ks = max(3, int(ks)) | 1
        blocks: List[nn.Module] = []
        in_ch = int(c_in)
        for _ in range(max(1, int(depth))):
            blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, nf, kernel_size=ks, padding=ks // 2, bias=not use_bn),
                nn.BatchNorm1d(nf) if use_bn else nn.Identity(),
                _make_activation(act),
                _SEBlock1d(nf),
                nn.Dropout(float(conv_dropout)) if conv_dropout > 0 else nn.Identity(),
            ))
            in_ch = nf
        self.blocks = nn.ModuleList(blocks)
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            nf, nf, num_layers=1, batch_first=True, bidirectional=bool(bidirectional),
        )
        rnn_out = nf * (2 if bidirectional else 1)
        self.attn = nn.Sequential(nn.Linear(rnn_out, max(8, nf // 2)), nn.Tanh(), nn.Linear(max(8, nf // 2), 1))
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(rnn_out, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            out = blk(h)
            h = out + h if out.shape == h.shape else out
        seq, _ = self.rnn(h.transpose(1, 2))
        w = torch.softmax(self.attn(seq), dim=1)
        pooled = (seq * w).sum(dim=1)
        return self.head(pooled)


class _CoordTempCNNMHSABackbone(nn.Module):
    """Temporal ResCNN + Multi-Head Self-Attention + Attention Pool (Kirill #1 branch style)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 3, ks: int = 7,
                 num_heads: int = 4, conv_dropout: float = 0.0, fc_dropout: float = 0.0,
                 use_bn: bool = True, act: str = "gelu"):
        super().__init__()
        heads = max(1, int(num_heads))
        nf = max(heads * 2, (max(8, int(nf)) // heads) * heads)
        ks = max(3, int(ks)) | 1
        blocks: List[nn.Module] = []
        in_ch = int(c_in)
        for _ in range(max(1, int(depth))):
            blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, nf, kernel_size=ks, padding=ks // 2, bias=not use_bn),
                nn.BatchNorm1d(nf) if use_bn else nn.Identity(),
                _make_activation(act),
                _SEBlock1d(nf),
                nn.Dropout(float(conv_dropout)) if conv_dropout > 0 else nn.Identity(),
            ))
            in_ch = nf
        self.blocks = nn.ModuleList(blocks)
        self.mhsa = nn.MultiheadAttention(nf, heads, dropout=float(conv_dropout), batch_first=True)
        self.norm = nn.LayerNorm(nf)
        self.attn_pool = nn.Sequential(nn.Linear(nf, max(8, nf // 2)), nn.Tanh(), nn.Linear(max(8, nf // 2), 1))
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(nf, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            out = blk(h)
            h = out + h if out.shape == h.shape else out
        seq = h.transpose(1, 2)
        attn_out, _ = self.mhsa(seq, seq, seq, need_weights=False)
        seq = self.norm(seq + attn_out)
        w = torch.softmax(self.attn_pool(seq), dim=1)
        return self.head((seq * w).sum(dim=1))


class _BiGRUAttentionBackbone(nn.Module):
    """Conv stem + bidirectional GRU + additive attention pooling."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 2,
                 ks: int = 7, conv_dropout: float = 0.0, fc_dropout: float = 0.0,
                 use_bn: bool = True, act: str = "gelu", bidirectional: bool = True):
        super().__init__()
        nf = max(8, int(nf))
        ks = max(3, int(ks)) | 1
        blocks: List[nn.Module] = []
        in_ch = int(c_in)
        for _ in range(max(1, int(depth))):
            blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, nf, kernel_size=ks, padding=ks // 2, bias=not use_bn),
                nn.BatchNorm1d(nf) if use_bn else nn.Identity(),
                _make_activation(act),
                nn.Dropout(float(conv_dropout)) if conv_dropout > 0 else nn.Identity(),
            ))
            in_ch = nf
        self.blocks = nn.ModuleList(blocks)
        self.gru = nn.GRU(nf, nf, num_layers=1, batch_first=True,
                          bidirectional=bool(bidirectional))
        rnn_out = nf * (2 if bidirectional else 1)
        self.attn = nn.Sequential(
            nn.Linear(rnn_out, max(8, nf // 2)), nn.Tanh(),
            nn.Linear(max(8, nf // 2), 1))
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(rnn_out, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x
        for block in self.blocks:
            output = block(hidden)
            hidden = output + hidden if output.shape == hidden.shape else output
        sequence, _ = self.gru(hidden.transpose(1, 2))
        weights = torch.softmax(self.attn(sequence), dim=1)
        return self.head((sequence * weights).sum(dim=1))


class _TransformerGRUBackbone(nn.Module):
    """TransformerEncoder + BiGRU hybrid (3rd place style)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 2,
                 num_heads: int = 4, conv_dropout: float = 0.0, fc_dropout: float = 0.0,
                 bidirectional: bool = True, act: str = "gelu"):
        super().__init__()
        heads = max(1, int(num_heads))
        d_model = max(heads * 2, (max(8, int(nf)) // heads) * heads)
        self.proj = nn.Conv1d(int(c_in), d_model, kernel_size=1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=float(conv_dropout), activation="gelu" if act != "relu" else "relu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=max(1, int(depth)))
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True, bidirectional=bool(bidirectional))
        out_d = d_model * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(out_d, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.proj(x).transpose(1, 2)
        seq = self.encoder(seq)
        seq, _ = self.gru(seq)
        return self.head(seq.mean(dim=1))


class _ModernBERTSeqBackbone(nn.Module):
    """Pre-norm Transformer encoder with attention pooling (ModernBERT-style sensor encoder)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 3,
                 num_heads: int = 4, conv_dropout: float = 0.0, fc_dropout: float = 0.0):
        super().__init__()
        heads = max(1, int(num_heads))
        d_model = max(heads * 2, (max(8, int(nf)) // heads) * heads)
        self.stem = nn.Sequential(nn.Conv1d(int(c_in), d_model, kernel_size=3, padding=1), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 3,
            dropout=float(conv_dropout), activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=max(1, int(depth)))
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.Sequential(nn.Linear(d_model, 1))
        self.head = nn.Sequential(
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(d_model, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.stem(x).transpose(1, 2)
        seq = self.norm(self.encoder(seq))
        w = torch.softmax(self.pool(seq), dim=1)
        return self.head((seq * w).sum(dim=1))


class _Vision2DGridBackbone(nn.Module):
    """2D-CNN over (B, 1, C_in, T) feature-time image grid (3rd place vision-backbone style)."""

    def __init__(self, c_in: int, c_out: int, nf: int = 64, depth: int = 3,
                 conv_dropout: float = 0.0, fc_dropout: float = 0.0, use_bn: bool = True, act: str = "gelu"):
        super().__init__()
        nf = max(8, int(nf))
        layers: List[nn.Module] = []
        in_ch = 1
        for i in range(max(1, int(depth))):
            out_ch = min(nf * (2 ** min(i, 2)), nf * 4)
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn),
                nn.BatchNorm2d(out_ch) if use_bn else nn.Identity(),
                _make_activation(act),
                nn.Dropout2d(float(conv_dropout)) if conv_dropout > 0 else nn.Identity(),
            ])
            in_ch = out_ch
        self.net = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(float(fc_dropout)) if fc_dropout > 0 else nn.Identity(),
            nn.Linear(in_ch, int(c_out)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x.unsqueeze(1)))


def build_tsai_backbone(
    arch: str, c_in: int, c_out: int, seq_len: int, *,
    filters: int = 64, depth: int = 3, kernel_size: int = 7,
    dropout: float = 0.1, conv_dropout: float = 0.0,
    num_heads: int = 4, use_batchnorm: bool = True,
    pooling_mode: str = "default", activation: str = "gelu",
    inception_bottleneck: bool = True, inception_residual: bool = True,
    conv_coord: bool = False, branch_sa: bool = False, branch_se: Optional[int] = None,
    fcn_separable: bool = False, fcn_residual: bool = True,
    xcm_window_perc: float = 1.0,
    tst_d_ff_mult: float = 2.0, tst_attn_dropout: float = 0.0,
    tst_res_attention: bool = True, tst_pre_norm: bool = False,
    tst_pe: Optional[str] = "zeros",
    rnn_bidirectional: bool = True,
) -> nn.Module:
    """Instantiate a ``tsai`` temporal backbone that maps ``(B, C_in, T) -> (B, C_out)``."""
    if arch not in TSAI_ARCHS:
        raise InvalidParams(f"arch must be one of {TSAI_ARCHS}, got {arch!r}")
    c_in = max(1, int(c_in))
    c_out = max(2, int(c_out))
    seq_len = max(4, int(seq_len))
    nf = max(4, int(filters))
    depth = max(1, int(depth))
    ks = max(3, int(kernel_size))
    fc_drop = float(dropout)
    c_drop = float(conv_dropout)
    concat_pool = (pooling_mode == "concat_pool")
    act_key = str(activation).lower()
    if act_key not in _ACT_CLASSES:
        raise InvalidParams(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    act_cls = _ACT_CLASSES[act_key]

    if arch == "se_resnet_bigru":
        return _SEResNetBiRNNBackbone(
            c_in, c_out, nf=nf, depth=depth, ks=ks,
            conv_dropout=c_drop, fc_dropout=fc_drop, use_bn=bool(use_batchnorm),
            act=activation, rnn_type="gru", bidirectional=bool(rnn_bidirectional),
        )
    if arch == "se_resnet_bilstm":
        return _SEResNetBiRNNBackbone(
            c_in, c_out, nf=nf, depth=depth, ks=ks,
            conv_dropout=c_drop, fc_dropout=fc_drop, use_bn=bool(use_batchnorm),
            act=activation, rnn_type="lstm", bidirectional=bool(rnn_bidirectional),
        )
    if arch == "coord_temp_cnn_mhsa":
        return _CoordTempCNNMHSABackbone(
            c_in, c_out, nf=nf, depth=depth, ks=ks, num_heads=num_heads,
            conv_dropout=c_drop, fc_dropout=fc_drop, use_bn=bool(use_batchnorm), act=activation,
        )
    if arch == "bigru_attention":
        return _BiGRUAttentionBackbone(
            c_in, c_out, nf=nf, depth=depth, ks=ks,
            conv_dropout=c_drop, fc_dropout=fc_drop, use_bn=bool(use_batchnorm),
            act=activation, bidirectional=bool(rnn_bidirectional),
        )
    if arch == "transformer_gru":
        return _TransformerGRUBackbone(
            c_in, c_out, nf=nf, depth=depth, num_heads=num_heads,
            conv_dropout=c_drop, fc_dropout=fc_drop, bidirectional=bool(rnn_bidirectional), act=activation,
        )
    if arch == "modernbert_seq":
        return _ModernBERTSeqBackbone(
            c_in, c_out, nf=nf, depth=depth, num_heads=num_heads,
            conv_dropout=c_drop, fc_dropout=fc_drop,
        )
    if arch == "vision_2d_grid":
        return _Vision2DGridBackbone(
            c_in, c_out, nf=nf, depth=depth, conv_dropout=c_drop, fc_dropout=fc_drop,
            use_bn=bool(use_batchnorm), act=activation,
        )

    if arch == "Conv1d" or not TSAI_AVAILABLE:
        if arch != "Conv1d":
            _require(TSAI_AVAILABLE, "tsai")
        return _Conv1dBackbone(
            c_in, c_out, nf=nf, depth=depth, ks=ks,
            conv_dropout=c_drop, fc_dropout=fc_drop,
            use_bn=bool(use_batchnorm), concat_pool=concat_pool, act=activation,
        )

    classes = _get_tsai_classes()
    cls = classes[arch]
    se_val = int(branch_se) if branch_se is not None else None
    if arch == "InceptionTimePlus":
        return cls(
            c_in, c_out, seq_len=seq_len, nf=nf, depth=depth, ks=ks,
            bottleneck=bool(inception_bottleneck), residual=bool(inception_residual),
            coord=bool(conv_coord), sa=bool(branch_sa), se=se_val, act=act_cls,
            conv_dropout=c_drop, fc_dropout=fc_drop, bn=bool(use_batchnorm),
            concat_pool=concat_pool,
        )
    if arch == "ResNetPlus":
        return cls(
            c_in, c_out, seq_len=seq_len, nf=nf,
            coord=bool(conv_coord), sa=bool(branch_sa), se=se_val, act=act_cls,
            fc_dropout=fc_drop, concat_pool=concat_pool,
        )
    if arch == "FCNPlus":
        layers = [nf, nf * 2, nf]
        kss = [max(3, (ks - 2 * i) | 1) for i in range(3)]
        return cls(
            c_in, c_out, layers=layers, kss=kss,
            coord=bool(conv_coord), separable=bool(fcn_separable),
            use_bn=bool(use_batchnorm), fc_dropout=fc_drop,
            act=act_cls, residual=bool(fcn_residual),
        )
    if arch == "TCN":
        layers = [nf] * depth
        return cls(c_in, c_out, layers=layers, ks=max(2, ks), conv_dropout=c_drop, fc_dropout=fc_drop)
    if arch == "TSTPlus":
        heads = max(1, int(num_heads))
        d_model = max(heads * 2, (nf // heads) * heads)
        d_ff = max(8, int(round(d_model * float(tst_d_ff_mult))))
        return cls(
            c_in, c_out, seq_len=seq_len, max_seq_len=max(seq_len, 512),
            n_layers=depth, d_model=d_model, n_heads=heads, d_ff=d_ff,
            attn_dropout=float(tst_attn_dropout), dropout=c_drop, act=act_key,
            res_attention=bool(tst_res_attention), pre_norm=bool(tst_pre_norm),
            pe=tst_pe, fc_dropout=fc_drop, bn=bool(use_batchnorm),
            concat_pool=concat_pool,
        )
    if arch in {"GRUPlus", "LSTMPlus"}:
        return cls(
            c_in, c_out, seq_len=seq_len, hidden_size=nf, n_layers=depth,
            rnn_dropout=c_drop if depth > 1 else 0.0,
            bidirectional=bool(rnn_bidirectional),
            fc_dropout=fc_drop, bn=bool(use_batchnorm),
        )
    if arch == "XCMPlus":
        return cls(
            c_in, c_out, seq_len=seq_len, nf=nf,
            window_perc=float(xcm_window_perc),
            fc_dropout=fc_drop, bn=bool(use_batchnorm), concat_pool=concat_pool,
        )
    raise InvalidParams(f"Unsupported architecture {arch!r}")


class ToFSpatialEncoder(nn.Module):
    """2-D spatial encoder over the 5 Time-of-Flight 8x8 pixel grids per timestep.

    When raw ToF pixels are enabled (320 channels = 5 sensors x 8 x 8), reshapes the
    first 320 channels of each timestep into ``(B * T, 5, 8, 8)``, applies 2-D spatial
    convolutions across the 8x8 sensor grids, and concatenates the pooled spatial
    features with any remaining ToF summary channels.
    """

    def __init__(self, in_channels: int, spatial_filters: int = 32, spatial_kernel: int = 3,
                 use_batchnorm: bool = True, activation: str = "gelu"):
        super().__init__()
        self.raw_pixels = int(np.prod(TOF_SHAPE))  # 320 = 5 * 8 * 8
        if in_channels < self.raw_pixels:
            raise ValueError(f"ToFSpatialEncoder requires at least {self.raw_pixels} channels, got {in_channels}")
        self.extra_channels = int(in_channels) - self.raw_pixels
        sf = max(4, int(spatial_filters))
        k = max(1, int(spatial_kernel))
        pad = k // 2
        self.conv2d = nn.Sequential(
            nn.Conv2d(TOF_SHAPE[0], sf, kernel_size=k, padding=pad, bias=not use_batchnorm),
            nn.BatchNorm2d(sf) if use_batchnorm else nn.Identity(),
            _make_activation(activation),
            nn.Conv2d(sf, sf, kernel_size=k, padding=pad, bias=not use_batchnorm),
            nn.BatchNorm2d(sf) if use_batchnorm else nn.Identity(),
            _make_activation(activation),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.out_channels = sf + self.extra_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        b, t, _ = x.shape
        raw = x[:, :, :self.raw_pixels].contiguous().view(b * t, TOF_SHAPE[0], TOF_SHAPE[1], TOF_SHAPE[2])
        spatial = self.conv2d(raw).view(b, t, -1)
        if self.extra_channels > 0:
            return torch.cat([spatial, x[:, :, self.raw_pixels:]], dim=-1)
        return spatial


class ToF3DSpatiotemporalEncoder(nn.Module):
    """3-D spatiotemporal encoder over (B, 5, T, 8, 8) ToF grids + temporal diffs (Devin RNNet3d style)."""

    def __init__(self, in_channels: int, spatial_filters: int = 32, spatial_kernel: int = 3,
                 use_batchnorm: bool = True, activation: str = "gelu"):
        super().__init__()
        self.raw_pixels = int(np.prod(TOF_SHAPE))
        if in_channels < self.raw_pixels:
            raise ValueError(f"ToF3DSpatiotemporalEncoder requires >= {self.raw_pixels} channels")
        self.extra_channels = int(in_channels) - self.raw_pixels
        sf = max(4, int(spatial_filters))
        k = max(1, int(spatial_kernel))
        pad = k // 2
        self.conv3d = nn.Sequential(
            nn.Conv3d(TOF_SHAPE[0] * 2, sf, kernel_size=(3, k, k), padding=(1, pad, pad), bias=not use_batchnorm),
            nn.BatchNorm3d(sf) if use_batchnorm else nn.Identity(),
            _make_activation(activation),
            nn.Conv3d(sf, sf, kernel_size=(3, k, k), padding=(1, pad, pad), bias=not use_batchnorm),
            nn.BatchNorm3d(sf) if use_batchnorm else nn.Identity(),
            _make_activation(activation),
        )
        self.out_channels = sf + self.extra_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        raw = x[:, :, :self.raw_pixels].contiguous().view(b, t, TOF_SHAPE[0], TOF_SHAPE[1], TOF_SHAPE[2])
        raw_cthw = raw.permute(0, 2, 1, 3, 4)  # (B, 5, T, 8, 8)
        diff = torch.zeros_like(raw_cthw)
        if t > 1:
            diff[:, :, 1:] = raw_cthw[:, :, 1:] - raw_cthw[:, :, :-1]
        vol = torch.cat([raw_cthw, diff], dim=1)  # (B, 10, T, 8, 8)
        h = self.conv3d(vol).mean(dim=(-2, -1)).transpose(1, 2)  # (B, T, sf)
        if self.extra_channels > 0:
            return torch.cat([h, x[:, :, self.raw_pixels:]], dim=-1)
        return h


class ToFRollingStatsEncoder(nn.Module):
    """Multi-scale rolling mean and rolling std over ToF channels via 1D AvgPool."""

    def __init__(self, in_channels: int, kernel_size: int = 5):
        super().__init__()
        self.k = max(3, int(kernel_size)) | 1
        self.pool = nn.AvgPool1d(kernel_size=self.k, stride=1, padding=self.k // 2)
        self.out_channels = int(in_channels) * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        rmean = self.pool(xt)
        rvar = (self.pool(xt * xt) - rmean * rmean).clamp_min(0.0)
        rstd = torch.sqrt(rvar + 1e-6)
        return torch.cat([x, rmean.transpose(1, 2), rstd.transpose(1, 2)], dim=-1)


class ToFTabularStatsEncoder(nn.Module):
    """Per-timestep gated linear projection over ToF summary statistics."""

    def __init__(self, in_channels: int, spatial_filters: int = 32, activation: str = "gelu"):
        super().__init__()
        sf = max(8, int(spatial_filters))
        self.proj = nn.Sequential(
            nn.Linear(int(in_channels), sf),
            nn.LayerNorm(sf),
            _make_activation(activation),
        )
        self.out_channels = sf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TemporalAttentionPool(nn.Module):
    """Masked additive attention over timesteps ``(B, T, C) -> (B, out_dim)``."""

    def __init__(self, in_channels: int, attn_units: int, out_dim: int, activation: str = "gelu"):
        super().__init__()
        u = max(8, int(attn_units))
        self.score = nn.Sequential(
            nn.Linear(int(in_channels), u),
            nn.Tanh(),
            nn.Linear(u, 1, bias=False),
        )
        self.proj = nn.Sequential(
            nn.Linear(int(in_channels), int(out_dim)),
            _make_activation(activation),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C), mask: (B, T) bool
        logits = self.score(x).squeeze(-1)
        valid = mask.bool()
        any_valid = valid.any(dim=1, keepdim=True)
        safe_mask = torch.where(any_valid, valid, torch.ones_like(valid))
        _neg = torch.finfo(logits.dtype).min if logits.dtype.is_floating_point else -1e4
        logits = logits.masked_fill(~safe_mask, _neg)
        weights = torch.softmax(logits.float(), dim=1).to(x.dtype).unsqueeze(-1)
        pooled = (x * weights).sum(dim=1)
        pooled = pooled * any_valid.to(x.dtype)
        return self.proj(pooled)


class ModalityBranch(nn.Module):
    """Per-modality temporal branch combining optional spatial encoding, tsai backbone, and attention."""

    def __init__(
        self, name: str, in_channels: int, seq_len: int, out_dim: int, *,
        arch: str = "InceptionTimePlus", filters: int = 64, depth: int = 3,
        kernel_size: int = 7, dropout: float = 0.1, conv_dropout: float = 0.0,
        num_heads: int = 4, use_batchnorm: bool = True, pooling_mode: str = "default",
        attention_units: int = 64, tof_spatial_mode: str = "auto",
        tof_spatial_filters: int = 32, tof_spatial_kernel: int = 3,
        activation: str = "gelu",
        inception_bottleneck: bool = True, inception_residual: bool = True,
        conv_coord: bool = False, branch_sa: bool = False, branch_se: Optional[int] = None,
        fcn_separable: bool = False, fcn_residual: bool = True,
        xcm_window_perc: float = 1.0,
        tst_d_ff_mult: float = 2.0, tst_attn_dropout: float = 0.0,
        tst_res_attention: bool = True, tst_pre_norm: bool = False,
        tst_pe: Optional[str] = "zeros",
        rnn_bidirectional: bool = True,
    ):
        super().__init__()
        self.name = name
        self.spatial: Optional[nn.Module] = None
        eff_channels = int(in_channels)
        raw_px = int(np.prod(TOF_SHAPE))
        if name == "tof":
            if tof_spatial_mode in {"auto", "conv2d", "2d_cnn"} and in_channels >= raw_px:
                self.spatial = ToFSpatialEncoder(
                    in_channels, spatial_filters=tof_spatial_filters,
                    spatial_kernel=tof_spatial_kernel, use_batchnorm=use_batchnorm,
                    activation=activation,
                )
                eff_channels = self.spatial.out_channels
            elif tof_spatial_mode == "3d_spatiotemporal" and in_channels >= raw_px:
                self.spatial = ToF3DSpatiotemporalEncoder(
                    in_channels, spatial_filters=tof_spatial_filters,
                    spatial_kernel=tof_spatial_kernel, use_batchnorm=use_batchnorm,
                    activation=activation,
                )
                eff_channels = self.spatial.out_channels
            elif tof_spatial_mode == "rolling_stats":
                self.spatial = ToFRollingStatsEncoder(in_channels, kernel_size=max(3, int(tof_spatial_kernel)))
                eff_channels = self.spatial.out_channels
            elif tof_spatial_mode == "tabular_stats":
                self.spatial = ToFTabularStatsEncoder(in_channels, spatial_filters=tof_spatial_filters, activation=activation)
                eff_channels = self.spatial.out_channels

        self.backbone = build_tsai_backbone(
            arch, eff_channels, out_dim, seq_len,
            filters=filters, depth=depth, kernel_size=kernel_size,
            dropout=dropout, conv_dropout=conv_dropout, num_heads=num_heads,
            use_batchnorm=use_batchnorm, pooling_mode=pooling_mode, activation=activation,
            inception_bottleneck=inception_bottleneck, inception_residual=inception_residual,
            conv_coord=conv_coord, branch_sa=branch_sa, branch_se=branch_se,
            fcn_separable=fcn_separable, fcn_residual=fcn_residual,
            xcm_window_perc=xcm_window_perc,
            tst_d_ff_mult=tst_d_ff_mult, tst_attn_dropout=tst_attn_dropout,
            tst_res_attention=tst_res_attention, tst_pre_norm=tst_pre_norm,
            tst_pe=tst_pe, rnn_bidirectional=rnn_bidirectional,
        )
        self.attn_pool: Optional[TemporalAttentionPool] = None
        if pooling_mode == "attention":
            self.attn_pool = TemporalAttentionPool(eff_channels, attention_units, out_dim, activation=activation)
        self.norm = nn.LayerNorm(int(out_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C), mask: (B, T), present: (B,)
        m = mask.unsqueeze(-1).to(x.dtype)
        x = x * m
        if self.spatial is not None:
            x = self.spatial(x) * m
        # tsai expects (B, C, T)
        out = self.backbone(x.transpose(1, 2))
        if self.attn_pool is not None:
            out = out + self.attn_pool(x, mask)
        out = self.norm(out)
        return out * present.unsqueeze(-1).to(out.dtype)


class SpectrogramBranch(nn.Module):
    """Vibration spectrogram branch: torch.stft on IMU channels + small 2D CNN.

    Hyperparameters are search genes (Keith 2 Jan 2027). Input (B, T, C),
    output (B, out_dim) added to the fused embedding.
    """

    def __init__(self, out_dim: int, *, n_fft: int = 64, hop_length: int = 16,
                 filters: int = 32, depth: int = 2, kernel_size: int = 3,
                 dropout: float = 0.1, channels: int = 3, log_scale: bool = True,
                 activation: str = "gelu"):
        super().__init__()
        self.n_fft = max(8, int(n_fft))
        self.hop_length = max(1, min(int(hop_length), self.n_fft))
        self.channels = max(1, int(channels))
        self.log_scale = bool(log_scale)
        self.register_buffer("stft_window", torch.hann_window(self.n_fft), persistent=False)
        blocks: List[nn.Module] = []
        in_channels = self.channels
        for _ in range(max(1, int(depth))):
            blocks.extend([
                nn.Conv2d(in_channels, int(filters), int(kernel_size), padding=int(kernel_size) // 2),
                nn.BatchNorm2d(int(filters)),
                _make_activation(activation),
                nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            ])
            in_channels = int(filters)
        self.cnn = nn.Sequential(*blocks)
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_channels, int(out_dim)),
        )

    def forward(self, imu: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        signal = imu[:, :, :self.channels].transpose(1, 2) * mask.unsqueeze(1).to(imu.dtype)
        batch, channels, length = signal.shape
        if length < self.n_fft:
            signal = nn.functional.pad(signal, (0, self.n_fft - length))
        spectrum = torch.stft(
            signal.reshape(batch * channels, -1), n_fft=self.n_fft,
            hop_length=self.hop_length, window=self.stft_window.to(signal.dtype),
            return_complex=True,
        )
        magnitude = spectrum.abs().reshape(batch, channels, spectrum.shape[1], spectrum.shape[2])
        if self.log_scale:
            magnitude = torch.log1p(magnitude)
        return self.projection(self.cnn(magnitude.float()))


class MultiBranchTSAINet(nn.Module):
    """Multimodal tsai network fusing IMU (100 Hz), Thermopile (20 Hz), ToF (20 Hz), and Static features."""

    def __init__(
        self, branch_specs: Mapping[str, Tuple[int, int]], static_dim: int, n_classes: int, *,
        arch: str = "InceptionTimePlus",
        imu_arch: Optional[str] = None, thm_arch: Optional[str] = None, tof_arch: Optional[str] = None,
        branch_filters: int = 64, branch_depth: int = 3, branch_kernel_size: int = 7,
        branch_dropout: float = 0.1, conv_dropout: float = 0.0, branch_units: int = 128,
        pooling_mode: str = "default", attention_units: int = 64,
        tof_spatial_mode: str = "auto", tof_spatial_filters: int = 32, tof_spatial_kernel: int = 3,
        static_units: int = 64, static_layers: int = 2, static_dropout: float = 0.1,
        fusion_type: str = "attention", fusion_units: int = 128, fusion_dropout: float = 0.1,
        attention_heads: int = 4, dense_units: int = 128, dense_layers: int = 2,
        dropout: float = 0.2, activation: str = "gelu", use_batchnorm: bool = True,
        inception_bottleneck: bool = True, inception_residual: bool = True,
        conv_coord: bool = False, branch_sa: bool = False, branch_se: Optional[int] = None,
        fcn_separable: bool = False, fcn_residual: bool = True,
        xcm_window_perc: float = 1.0,
        tst_d_ff_mult: float = 2.0, tst_attn_dropout: float = 0.0,
        tst_res_attention: bool = True, tst_pre_norm: bool = False,
        tst_pe: Optional[str] = "zeros",
        rnn_bidirectional: bool = True,
        aux_gesture_classes: int = 0,
        aux_orientation_classes: int = 0,
        aux_phase_classes: int = 0,
        use_spectrogram_branch: bool = False,
        spectrogram_n_fft: int = 64,
        spectrogram_hop_length: int = 16,
        spectrogram_filters: int = 32,
        spectrogram_depth: int = 2,
        spectrogram_kernel_size: int = 3,
        spectrogram_dropout: float = 0.1,
        spectrogram_channels: int = 3,
        spectrogram_log_scale: bool = True,
    ):
        super().__init__()
        self.branch_order = [name for name in MODALITIES if name in branch_specs]
        arch_map = {
            "imu": imu_arch or arch,
            "thm": thm_arch or arch,
            "tof": tof_arch or arch,
        }
        b_units = max(8, int(branch_units))
        self.branches = nn.ModuleDict()
        for name in self.branch_order:
            seq_len, n_ch = branch_specs[name]
            self.branches[name] = ModalityBranch(
                name, n_ch, seq_len, b_units,
                arch=arch_map[name], filters=branch_filters, depth=branch_depth,
                kernel_size=branch_kernel_size, dropout=branch_dropout,
                conv_dropout=conv_dropout, num_heads=attention_heads,
                use_batchnorm=use_batchnorm, pooling_mode=pooling_mode,
                attention_units=attention_units, tof_spatial_mode=tof_spatial_mode,
                tof_spatial_filters=tof_spatial_filters, tof_spatial_kernel=tof_spatial_kernel,
                activation=activation,
                inception_bottleneck=inception_bottleneck, inception_residual=inception_residual,
                conv_coord=conv_coord, branch_sa=branch_sa, branch_se=branch_se,
                fcn_separable=fcn_separable, fcn_residual=fcn_residual,
                xcm_window_perc=xcm_window_perc,
                tst_d_ff_mult=tst_d_ff_mult, tst_attn_dropout=tst_attn_dropout,
                tst_res_attention=tst_res_attention, tst_pre_norm=tst_pre_norm,
                tst_pe=tst_pe, rnn_bidirectional=rnn_bidirectional,
            )

        self.static_dim = int(static_dim)
        s_units = max(8, int(static_units)) if self.static_dim > 0 else 0
        if self.static_dim > 0 and int(static_layers) > 0:
            s_blocks: List[nn.Module] = []
            in_d = self.static_dim
            for _ in range(int(static_layers)):
                s_blocks.extend([
                    nn.Linear(in_d, s_units),
                    nn.LayerNorm(s_units),
                    _make_activation(activation),
                    nn.Dropout(float(static_dropout)) if static_dropout > 0 else nn.Identity(),
                ])
                in_d = s_units
            self.static_net: Optional[nn.Module] = nn.Sequential(*s_blocks)
            self.static_out_dim = s_units
        else:
            self.static_net = None
            self.static_out_dim = 0

        self.fusion_type = str(fusion_type)
        f_units = max(8, int(fusion_units))
        n_temporal = len(self.branch_order)
        has_static = self.static_out_dim > 0
        n_tokens = n_temporal + (1 if has_static else 0)
        concat_dim = n_temporal * b_units + self.static_out_dim + 3

        if self.fusion_type in {"attention", "cross_attention"}:
            heads = max(1, int(attention_heads))
            while f_units % heads != 0 and heads > 1:
                heads -= 1
            self.token_projs = nn.ModuleDict({
                name: nn.Linear(b_units, f_units) for name in self.branch_order
            })
            if has_static:
                self.token_projs["static"] = nn.Linear(self.static_out_dim, f_units)
            self.modality_emb = nn.Parameter(torch.randn(1, n_tokens, f_units) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=f_units, num_heads=heads,
                dropout=float(fusion_dropout), batch_first=True,
            )
            self.fusion_norm = nn.LayerNorm(f_units)
            self.fusion_proj = nn.Sequential(
                nn.Linear(f_units + 3, f_units),
                _make_activation(activation),
                nn.Dropout(float(fusion_dropout)) if fusion_dropout > 0 else nn.Identity(),
            )
        elif self.fusion_type == "gated":
            self.gate_net = nn.Sequential(
                nn.Linear(concat_dim, f_units),
                _make_activation(activation),
                nn.Linear(f_units, n_tokens),
                nn.Sigmoid(),
            )
            self.token_projs = nn.ModuleDict({
                name: nn.Linear(b_units, f_units) for name in self.branch_order
            })
            if has_static:
                self.token_projs["static"] = nn.Linear(self.static_out_dim, f_units)
            self.fusion_proj = nn.Sequential(
                nn.LayerNorm(f_units),
                _make_activation(activation),
                nn.Dropout(float(fusion_dropout)) if fusion_dropout > 0 else nn.Identity(),
            )
        elif self.fusion_type == "concat":
            self.fusion_proj = nn.Sequential(
                nn.Linear(concat_dim, f_units),
                nn.LayerNorm(f_units),
                _make_activation(activation),
                nn.Dropout(float(fusion_dropout)) if fusion_dropout > 0 else nn.Identity(),
            )
        else:
            raise InvalidParams(f"fusion_type must be one of {FUSION_TYPES}, got {fusion_type!r}")

        head_blocks: List[nn.Module] = []
        in_h = f_units
        d_units = max(8, int(dense_units))
        for layer_idx in range(max(1, int(dense_layers))):
            out_h = d_units if layer_idx == 0 else max(8, d_units // (2 if layer_idx > 1 else 1))
            head_blocks.extend([
                nn.Linear(in_h, out_h, bias=not use_batchnorm),
                nn.BatchNorm1d(out_h) if use_batchnorm else nn.LayerNorm(out_h),
                _make_activation(activation),
                nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity(),
            ])
            in_h = out_h
        head_blocks.append(nn.Linear(in_h, int(n_classes)))
        self.classifier = nn.Sequential(*head_blocks)
        # Auxiliary heads (Keith 2 Jan 2027): small linear heads off the fused
        # embedding. Training-only shaping; inference uses classifier only.
        self.aux_gesture_head = nn.Linear(f_units, int(aux_gesture_classes)) if int(aux_gesture_classes) > 1 else None
        self.aux_orientation_head = nn.Linear(f_units, int(aux_orientation_classes)) if int(aux_orientation_classes) > 1 else None
        self.aux_phase_head = nn.Linear(f_units, int(aux_phase_classes)) if int(aux_phase_classes) > 1 else None
        self.spectrogram_branch = (
            SpectrogramBranch(
                f_units, n_fft=spectrogram_n_fft, hop_length=spectrogram_hop_length,
                filters=spectrogram_filters, depth=spectrogram_depth,
                kernel_size=spectrogram_kernel_size, dropout=spectrogram_dropout,
                channels=spectrogram_channels, log_scale=spectrogram_log_scale,
                activation=activation,
            ) if use_spectrogram_branch and "imu" in branch_specs else None
        )

    def encode_with_branches(
        self, branches: Mapping[str, torch.Tensor], masks: Mapping[str, torch.Tensor],
        present: torch.Tensor, static: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Compute per-modality embeddings and fused latent vector before the classification head."""
        mod_index = {"imu": 0, "thm": 1, "tof": 2}
        embs: Dict[str, torch.Tensor] = {}
        pres_flags: List[torch.Tensor] = []
        for name in self.branch_order:
            j = mod_index[name]
            p_j = present[:, j].bool()
            embs[name] = self.branches[name](branches[name], masks[name], p_j)
            pres_flags.append(p_j)

        static_emb: Optional[torch.Tensor] = None
        if self.static_net is not None and static is not None and static.shape[1] > 0:
            static_emb = self.static_net(static)

        pres_float = present.to(next(iter(embs.values())).dtype)
        if self.fusion_type == "concat":
            parts = [embs[n] for n in self.branch_order]
            if static_emb is not None:
                parts.append(static_emb)
            parts.append(pres_float)
            fused = self.fusion_proj(torch.cat(parts, dim=-1))
        elif self.fusion_type in {"attention", "cross_attention"}:
            tokens = [self.token_projs[n](embs[n]) for n in self.branch_order]
            token_present = list(pres_flags)
            if static_emb is not None:
                tokens.append(self.token_projs["static"](static_emb))
                token_present.append(torch.ones_like(pres_flags[0], dtype=torch.bool))
            seq = torch.stack(tokens, dim=1) + self.modality_emb
            pad_mask = ~torch.stack(token_present, dim=1)
            all_masked = pad_mask.all(dim=1)
            if all_masked.any():
                pad_mask = pad_mask.clone()
                pad_mask[all_masked, 0] = False
            if self.fusion_type == "cross_attention" and seq.shape[1] > 1:
                q_tok = seq[:, :1, :]
                attn_out, _ = self.cross_attn(q_tok, seq, seq, key_padding_mask=pad_mask, need_weights=False)
                pooled = self.fusion_norm(q_tok + attn_out).squeeze(1)
            else:
                attn_out, _ = self.cross_attn(seq, seq, seq, key_padding_mask=pad_mask, need_weights=False)
                seq = self.fusion_norm(seq + attn_out)
                valid_tok = (~pad_mask).unsqueeze(-1).to(seq.dtype)
                pooled = (seq * valid_tok).sum(dim=1) / valid_tok.sum(dim=1).clamp_min(1.0)
            fused = self.fusion_proj(torch.cat([pooled, pres_float], dim=-1))
        else:  # gated
            raw_parts = [embs[n] for n in self.branch_order]
            tokens = [self.token_projs[n](embs[n]) for n in self.branch_order]
            token_present = list(pres_flags)
            if static_emb is not None:
                raw_parts.append(static_emb)
                tokens.append(self.token_projs["static"](static_emb))
                token_present.append(torch.ones_like(pres_flags[0], dtype=torch.bool))
            raw_parts.append(pres_float)
            gates = self.gate_net(torch.cat(raw_parts, dim=-1))
            valid_tok = torch.stack(token_present, dim=1).to(gates.dtype)
            gates = gates * valid_tok
            stacked = torch.stack(tokens, dim=1)
            gated_sum = (stacked * gates.unsqueeze(-1)).sum(dim=1) / gates.sum(dim=1, keepdim=True).clamp_min(1e-6)
            fused = self.fusion_proj(gated_sum)

        if self.spectrogram_branch is not None and "imu" in branches:
            fused = fused + self.spectrogram_branch(branches["imu"], masks["imu"])
        return embs, fused

    def forward(
        self, branches: Mapping[str, torch.Tensor], masks: Mapping[str, torch.Tensor],
        present: torch.Tensor, static: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, fused = self.encode_with_branches(branches, masks, present, static)
        return self.classifier(fused)

    def forward_with_aux(
        self, branches: Mapping[str, torch.Tensor], masks: Mapping[str, torch.Tensor],
        present: torch.Tensor, static: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        _, fused = self.encode_with_branches(branches, masks, present, static)
        aux_logits: Dict[str, torch.Tensor] = {}
        if self.aux_gesture_head is not None:
            aux_logits["gesture"] = self.aux_gesture_head(fused)
        if self.aux_orientation_head is not None:
            aux_logits["orientation"] = self.aux_orientation_head(fused)
        if self.aux_phase_head is not None:
            aux_logits["phase"] = self.aux_phase_head(fused)
        return self.classifier(fused), aux_logits


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Hybrid Muon (Newton-Schulz orthogonalized SGD for 2D+ weights) + AdamW for 1D/biases."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.0, momentum: float = 0.95,
                 ns_steps: int = 5, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @staticmethod
    def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.float()
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        else:
            transposed = False
        X = X / (X.norm() + eps)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return X.T if transposed else X

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            mom = float(group["momentum"])
            ns_steps = int(group["ns_steps"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if p.ndim >= 2 and min(p.shape[0], int(np.prod(p.shape[1:]))) >= 2:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    g2d = buf.reshape(buf.shape[0], -1)
                    upd = self._newton_schulz5(g2d, steps=ns_steps).reshape_as(buf)
                    scale = max(1.0, g2d.shape[0] / max(1.0, g2d.shape[1])) ** 0.5
                    p.add_(upd.to(p.dtype), alpha=-lr * scale)
                else:
                    if "exp_avg" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)
                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-step_size)
        return loss


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional class weights and label smoothing."""

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits, targets, reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce).clamp(1e-7, 1.0 - 1e-7)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.weight is not None:
            focal = focal * self.weight[targets]
        return focal.mean()


def _add_select_finetuning_sequences():
    """Attach ``select_finetuning_sequences`` to ``MultiModalSequenceExtractor`` for notebook compatibility."""
    if not hasattr(MultiModalSequenceExtractor, "select_finetuning_sequences"):
        def select_finetuning_sequences(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> pd.DataFrame:
            return X
        MultiModalSequenceExtractor.select_finetuning_sequences = select_finetuning_sequences  # type: ignore[attr-defined]


_add_select_finetuning_sequences()


class MultiBranchTSAIClassifier(PretrainingAndSSLMixin, BaseSequenceClassifier):
    """Sklearn-compatible multimodal time-series classifier built on ``tsai``, ``tsaug``, and ``tsfel``/``tsfresh`` + ``signal_descriptors``.

    Forwards ``extractor__*`` (including ``extractor__signal_descriptors__*``) and ``augmentor__*`` via
    ``get_params`` / ``set_params`` so a single ``Pipeline([('estimator', clf)])`` exposes
    every hyperparameter in one unified namespace.
    """

    def __init__(
        self,
        extractor: Optional[MultiModalSequenceExtractor] = None,
        augmentor: Optional[TSAugmentor] = None,
        # --- tsai backbone & branch architecture ---
        arch: str = "InceptionTimePlus",
        imu_arch: Optional[str] = None,
        thm_arch: Optional[str] = None,
        tof_arch: Optional[str] = None,
        branch_filters: int = 64,
        branch_depth: int = 3,
        branch_kernel_size: int = 7,
        branch_dropout: float = 0.1,
        conv_dropout: float = 0.0,
        branch_units: int = 128,
        pooling_mode: str = "default",
        attention_units: int = 64,
        tof_spatial_mode: str = "auto",
        tof_spatial_filters: int = 32,
        tof_spatial_kernel: int = 3,
        # --- tsai backbone-specific knobs ---
        inception_bottleneck: bool = True,
        inception_residual: bool = True,
        conv_coord: bool = False,
        branch_sa: bool = False,
        branch_se: Optional[int] = None,
        fcn_separable: bool = False,
        fcn_residual: bool = True,
        xcm_window_perc: float = 1.0,
        tst_d_ff_mult: float = 2.0,
        tst_attn_dropout: float = 0.0,
        tst_res_attention: bool = True,
        tst_pre_norm: bool = False,
        tst_pe: Optional[str] = "zeros",
        rnn_bidirectional: bool = True,
        # --- static branch & multimodal fusion ---
        static_units: int = 64,
        static_layers: int = 2,
        static_dropout: float = 0.1,
        static_top_k: Optional[int] = None,
        fusion_type: str = "attention",
        fusion_units: int = 128,
        fusion_dropout: float = 0.1,
        attention_heads: int = 4,
        # --- classification head ---
        dense_units: int = 128,
        dense_layers: int = 2,
        dropout: float = 0.2,
        activation: str = "gelu",
        use_batchnorm: bool = True,
        # --- optimization & regularization ---
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_name: str = "adamw",
        momentum: float = 0.9,
        loss_name: str = "cross_entropy",
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        class_weight_mode: Optional[str] = "balanced",
        use_lr_scheduler: bool = True,
        lr_scheduler_type: str = "cosine",
        lr_factor: float = 0.5,
        lr_patience: int = 5,
        min_lr: float = 1e-6,
        cosine_t_max: int = 40,
        warmup_epochs: int = 0,
        gradient_clip_norm: Optional[float] = 1.0,
        early_stopping_patience: int = 10,
        min_epochs: int = 0,
        restore_best_weights: bool = True,
        adaptive_early_stopping: bool = False,
        hopeless_abort_enabled: bool = False,
        hopeless_abort_min_epochs: int = 3,
        hopeless_abort_loss_factor: float = 2.0,
        hopeless_abort_val_loss_threshold: Optional[float] = None,
        use_fused_optimizer: bool = False,
        use_torch_compile: bool = False,
        torch_compile_mode: str = "reduce-overhead",
        # --- validation & evaluation ---
        validation_split: float = 0.15,
        validation_group_column: Optional[str] = None,
        sequence_aggregation: str = "mean_proba",
        primary_target: str = "bfrb",
        target_mode: str = "gesture",
        use_phase_mask_head: bool = False,
        use_auxiliary_heads: bool = False,
        use_gesture_auxiliary_head: bool = False,
        use_orientation_auxiliary_head: bool = False,
        use_phase_auxiliary_head: bool = False,
        gesture_auxiliary_loss_weight: float = 0.2,
        orientation_auxiliary_loss_weight: float = 0.2,
        phase_auxiliary_loss_weight: float = 0.2,
        use_spectrogram_branch: bool = False,
        spectrogram_n_fft: int = 64,
        spectrogram_hop_length: int = 16,
        spectrogram_filters: int = 32,
        spectrogram_depth: int = 2,
        spectrogram_kernel_size: int = 3,
        spectrogram_dropout: float = 0.1,
        spectrogram_channels: int = 3,
        spectrogram_log_scale: bool = True,
        use_ema: bool = False,
        tta_mode: str = "none",
        max_candidate_seconds: Optional[float] = None,
        max_extraction_seconds: Optional[float] = None,
        # --- pretraining & masked-signal SSL (0 / 'none' = disabled) ---
        pretraining_mode: str = "none",
        pretraining_source: str = "all",
        pretraining_label_column: str = "gesture",
        pretraining_epochs: int = 0,
        pretraining_learning_rate: float = 0.0,
        pretraining_batch_size: int = 0,
        pretraining_validation_split: float = 0.0,
        pretraining_early_stopping_patience: int = 0,
        finetuning_head_epochs: int = 0,
        finetuning_head_learning_rate: float = 0.0,
        finetuning_learning_rate: float = 0.0,
        ssl_mask_ratio: float = 0.0,
        ssl_span_length: int = 0,
        ssl_decoder_units: int = 0,
        ssl_decoder_dropout: float = 0.0,
        ssl_loss_name: str = "mse",
        ssl_resample_mask_each_epoch: bool = False,
        ssl_mask_modalities_together: bool = False,
        invalid_candidate_policy: str = "penalize",
        invalid_candidate_score: float = -1.0,
        candidate_failure_log: Optional[str] = None,
        verbose: int = 0,
        random_state: int = 42,
        device: str = "auto",
    ):
        self.extractor = extractor
        self.augmentor = augmentor
        self.arch = arch
        self.imu_arch = imu_arch
        self.thm_arch = thm_arch
        self.tof_arch = tof_arch
        self.branch_filters = branch_filters
        self.branch_depth = branch_depth
        self.branch_kernel_size = branch_kernel_size
        self.branch_dropout = branch_dropout
        self.conv_dropout = conv_dropout
        self.branch_units = branch_units
        self.pooling_mode = pooling_mode
        self.attention_units = attention_units
        self.tof_spatial_mode = tof_spatial_mode
        self.tof_spatial_filters = tof_spatial_filters
        self.tof_spatial_kernel = tof_spatial_kernel
        self.inception_bottleneck = inception_bottleneck
        self.inception_residual = inception_residual
        self.conv_coord = conv_coord
        self.branch_sa = branch_sa
        self.branch_se = branch_se
        self.fcn_separable = fcn_separable
        self.fcn_residual = fcn_residual
        self.xcm_window_perc = xcm_window_perc
        self.tst_d_ff_mult = tst_d_ff_mult
        self.tst_attn_dropout = tst_attn_dropout
        self.tst_res_attention = tst_res_attention
        self.tst_pre_norm = tst_pre_norm
        self.tst_pe = tst_pe
        self.rnn_bidirectional = rnn_bidirectional
        self.static_units = static_units
        self.static_layers = static_layers
        self.static_dropout = static_dropout
        self.static_top_k = static_top_k
        self.fusion_type = fusion_type
        self.fusion_units = fusion_units
        self.fusion_dropout = fusion_dropout
        self.attention_heads = attention_heads
        self.dense_units = dense_units
        self.dense_layers = dense_layers
        self.dropout = dropout
        self.activation = activation
        self.use_batchnorm = use_batchnorm
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer_name
        self.momentum = momentum
        self.loss_name = loss_name
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.class_weight_mode = class_weight_mode
        self.use_lr_scheduler = use_lr_scheduler
        self.lr_scheduler_type = lr_scheduler_type
        self.lr_factor = lr_factor
        self.lr_patience = lr_patience
        self.min_lr = min_lr
        self.cosine_t_max = cosine_t_max
        self.warmup_epochs = warmup_epochs
        self.gradient_clip_norm = gradient_clip_norm
        self.early_stopping_patience = early_stopping_patience
        self.min_epochs = min_epochs
        self.restore_best_weights = restore_best_weights
        self.adaptive_early_stopping = adaptive_early_stopping
        self.hopeless_abort_enabled = hopeless_abort_enabled
        self.hopeless_abort_min_epochs = hopeless_abort_min_epochs
        self.hopeless_abort_loss_factor = hopeless_abort_loss_factor
        self.hopeless_abort_val_loss_threshold = hopeless_abort_val_loss_threshold
        self.use_fused_optimizer = use_fused_optimizer
        self.use_torch_compile = use_torch_compile
        self.torch_compile_mode = torch_compile_mode
        self.validation_split = validation_split
        self.validation_group_column = validation_group_column
        self.sequence_aggregation = sequence_aggregation
        self.primary_target = primary_target
        self.target_mode = target_mode
        self.use_phase_mask_head = use_phase_mask_head
        self.use_auxiliary_heads = use_auxiliary_heads
        self.use_gesture_auxiliary_head = use_gesture_auxiliary_head
        self.use_orientation_auxiliary_head = use_orientation_auxiliary_head
        self.use_phase_auxiliary_head = use_phase_auxiliary_head
        self.gesture_auxiliary_loss_weight = gesture_auxiliary_loss_weight
        self.orientation_auxiliary_loss_weight = orientation_auxiliary_loss_weight
        self.phase_auxiliary_loss_weight = phase_auxiliary_loss_weight
        self.use_spectrogram_branch = use_spectrogram_branch
        self.spectrogram_n_fft = spectrogram_n_fft
        self.spectrogram_hop_length = spectrogram_hop_length
        self.spectrogram_filters = spectrogram_filters
        self.spectrogram_depth = spectrogram_depth
        self.spectrogram_kernel_size = spectrogram_kernel_size
        self.spectrogram_dropout = spectrogram_dropout
        self.spectrogram_channels = spectrogram_channels
        self.spectrogram_log_scale = spectrogram_log_scale
        self.use_ema = use_ema
        self.tta_mode = tta_mode
        self.max_candidate_seconds = max_candidate_seconds
        self.max_extraction_seconds = max_extraction_seconds
        self.pretraining_mode = pretraining_mode
        self.pretraining_source = pretraining_source
        self.pretraining_label_column = pretraining_label_column
        self.pretraining_epochs = pretraining_epochs
        self.pretraining_learning_rate = pretraining_learning_rate
        self.pretraining_batch_size = pretraining_batch_size
        self.pretraining_validation_split = pretraining_validation_split
        self.pretraining_early_stopping_patience = pretraining_early_stopping_patience
        self.finetuning_head_epochs = finetuning_head_epochs
        self.finetuning_head_learning_rate = finetuning_head_learning_rate
        self.finetuning_learning_rate = finetuning_learning_rate
        self.ssl_mask_ratio = ssl_mask_ratio
        self.ssl_span_length = ssl_span_length
        self.ssl_decoder_units = ssl_decoder_units
        self.ssl_decoder_dropout = ssl_decoder_dropout
        self.ssl_loss_name = ssl_loss_name
        self.ssl_resample_mask_each_epoch = ssl_resample_mask_each_epoch
        self.ssl_mask_modalities_together = ssl_mask_modalities_together
        self.invalid_candidate_policy = invalid_candidate_policy
        self.invalid_candidate_score = invalid_candidate_score
        self.candidate_failure_log = candidate_failure_log
        self.max_candidate_seconds = max_candidate_seconds
        self.verbose = verbose
        self.random_state = random_state
        self.device = device

    # -- nested parameter plumbing --------------------------------------------
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = super().get_params(deep=deep)
        if deep:
            if self.extractor is None:
                ext = MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
                params.update({f"extractor__{k}": v for k, v in ext.get_params(deep=True).items()})
            if self.augmentor is None:
                aug = TSAugmentor()
                params.update({f"augmentor__{k}": v for k, v in aug.get_params(deep=True).items()})
        return params

    def set_params(self, **params):
        params = dict(params)
        if any(k.startswith("extractor__") for k in params) and params.get("extractor", self.extractor) is None:
            params["extractor"] = MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
        if any(k.startswith("augmentor__") for k in params) and params.get("augmentor", self.augmentor) is None:
            params["augmentor"] = TSAugmentor()
        for key, val in list(params.items()):
            if isinstance(val, str) and (val.startswith("[") or val.startswith("{") or val.startswith("(")):
                params[key] = _structured(val)
        return super().set_params(**params)

    # -- validation -----------------------------------------------------------
    def _build_subcomponents(self) -> Tuple[MultiModalSequenceExtractor, TSAugmentor]:
        ext = clone(self.extractor) if self.extractor is not None else MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
        if ext.signal_descriptors is None:
            ext.signal_descriptors = SignalDescriptorOptions()
        aug = clone(self.augmentor) if self.augmentor is not None else TSAugmentor(random_state=self.random_state)
        ext.validate()
        aug.validate()
        return ext, aug

    def validate(self):
        self._build_subcomponents()
        for name, val in (("arch", self.arch), ("imu_arch", self.imu_arch),
                          ("thm_arch", self.thm_arch), ("tof_arch", self.tof_arch)):
            if val is not None and val not in TSAI_ARCHS:
                raise InvalidParams(f"{name} must be one of {TSAI_ARCHS}, got {val!r}")
        if self.fusion_type not in FUSION_TYPES:
            raise InvalidParams(f"fusion_type must be one of {FUSION_TYPES}")
        if self.pooling_mode not in POOLING_MODES:
            raise InvalidParams(f"pooling_mode must be one of {POOLING_MODES}")
        if self.tof_spatial_mode not in TOF_SPATIAL_MODES:
            raise InvalidParams(f"tof_spatial_mode must be one of {TOF_SPATIAL_MODES}")
        if str(self.activation).lower() not in ACTIVATIONS:
            raise InvalidParams(f"activation must be one of {ACTIVATIONS}")
        if str(self.optimizer_name).lower() not in OPTIMIZERS:
            raise InvalidParams(f"optimizer_name must be one of {OPTIMIZERS}")
        if str(self.loss_name).lower() not in LOSS_NAMES:
            raise InvalidParams(f"loss_name must be one of {LOSS_NAMES}")
        if str(self.lr_scheduler_type).lower() not in LR_SCHEDULERS:
            raise InvalidParams(f"lr_scheduler_type must be one of {LR_SCHEDULERS}")
        if self.sequence_aggregation not in SEQUENCE_AGGREGATIONS:
            raise InvalidParams(f"sequence_aggregation must be one of {SEQUENCE_AGGREGATIONS}")
        if self.target_mode not in TARGET_MODES:
            raise InvalidParams(f"target_mode must be one of {TARGET_MODES}, got {self.target_mode!r}")
        if self.tta_mode not in TTA_MODES:
            raise InvalidParams(f"tta_mode must be one of {TTA_MODES}, got {self.tta_mode!r}")
        if self.max_candidate_seconds is not None and float(self.max_candidate_seconds) <= 0:
            raise InvalidParams("max_candidate_seconds must be None or > 0")
        if self.max_extraction_seconds is not None and float(self.max_extraction_seconds) <= 0:
            raise InvalidParams("max_extraction_seconds must be None or > 0")
        if self.class_weight_mode not in {None, "none", "balanced"}:
            raise InvalidParams("class_weight_mode must be None, 'none', or 'balanced'")
        if int(getattr(self, "min_epochs", 0) or 0) < 0:
            raise InvalidParams("min_epochs must be >= 0")
        if int(self.epochs) < 1 or int(self.batch_size) < 1:
            raise InvalidParams("epochs and batch_size must be >= 1")
        if self.static_top_k is not None and int(self.static_top_k) < 1:
            raise InvalidParams("static_top_k must be None or >= 1")
        if float(self.learning_rate) <= 0 or not np.isfinite(float(self.learning_rate)):
            raise InvalidParams("learning_rate must be positive and finite")
        if float(self.weight_decay) < 0:
            raise InvalidParams("weight_decay must be >= 0")
        for drop_name in ("branch_dropout", "conv_dropout", "static_dropout", "fusion_dropout", "dropout", "tst_attn_dropout"):
            val = float(getattr(self, drop_name))
            if not 0.0 <= val < 1.0:
                raise InvalidParams(f"{drop_name} must be in [0, 1)")
        if self.branch_se is not None and int(self.branch_se) < 1:
            raise InvalidParams("branch_se must be None or >= 1")
        if not 0.0 < float(self.xcm_window_perc) <= 1.0:
            raise InvalidParams("xcm_window_perc must be in (0, 1]")
        if float(self.tst_d_ff_mult) <= 0.0:
            raise InvalidParams("tst_d_ff_mult must be > 0")
        if self.tst_pe not in {None, "zeros", "normal", "sincos"}:
            raise InvalidParams("tst_pe must be None, 'zeros', 'normal', or 'sincos'")
        if not 0.0 <= float(self.label_smoothing) < 1.0:
            raise InvalidParams("label_smoothing must be in [0, 1)")
        if not 0.0 <= float(self.validation_split) < 0.9:
            raise InvalidParams("validation_split must be in [0, 0.9)")
        self.validate_pretraining_params()
        return self

    def _auxiliary_head_enabled(self, head_name: str) -> bool:
        # Master flag enables all three; individual flags enable one each.
        if bool(getattr(self, "use_auxiliary_heads", False)):
            return True
        return bool(getattr(self, f"use_{head_name}_auxiliary_head", False))

    def _auxiliary_sequence_labels(self, X: pd.DataFrame, y: Any, column: str) -> Optional[pd.Series]:
        seq_col = self.extractor_.sequence_col
        for frame in (y, X):
            if isinstance(frame, pd.DataFrame) and column in frame.columns and seq_col in frame.columns:
                return frame.groupby(frame[seq_col].astype(str), sort=False)[column].first().astype(str)
            if isinstance(frame, pd.DataFrame) and column in frame.columns and len(frame) == len(X):
                return pd.Series(frame[column].astype(str).to_numpy(), index=X[seq_col].astype(str)).groupby(level=0, sort=False).first()
        return None

    def _build_net(
        self, branch_specs: Mapping[str, Tuple[int, int]], static_dim: int, n_classes: int,
    ) -> MultiBranchTSAINet:
        return MultiBranchTSAINet(
            branch_specs, static_dim, n_classes,
            arch=self.arch, imu_arch=self.imu_arch, thm_arch=self.thm_arch, tof_arch=self.tof_arch,
            branch_filters=self.branch_filters, branch_depth=self.branch_depth,
            branch_kernel_size=self.branch_kernel_size, branch_dropout=self.branch_dropout,
            conv_dropout=self.conv_dropout, branch_units=self.branch_units,
            pooling_mode=self.pooling_mode, attention_units=self.attention_units,
            tof_spatial_mode=self.tof_spatial_mode, tof_spatial_filters=self.tof_spatial_filters,
            tof_spatial_kernel=self.tof_spatial_kernel, static_units=self.static_units,
            static_layers=self.static_layers, static_dropout=self.static_dropout,
            fusion_type=self.fusion_type, fusion_units=self.fusion_units,
            fusion_dropout=self.fusion_dropout, attention_heads=self.attention_heads,
            dense_units=self.dense_units, dense_layers=self.dense_layers,
            dropout=self.dropout, activation=self.activation, use_batchnorm=self.use_batchnorm,
            inception_bottleneck=self.inception_bottleneck, inception_residual=self.inception_residual,
            conv_coord=self.conv_coord, branch_sa=self.branch_sa, branch_se=self.branch_se,
            fcn_separable=self.fcn_separable, fcn_residual=self.fcn_residual,
            xcm_window_perc=self.xcm_window_perc,
            tst_d_ff_mult=self.tst_d_ff_mult, tst_attn_dropout=self.tst_attn_dropout,
            tst_res_attention=self.tst_res_attention, tst_pre_norm=self.tst_pre_norm,
            tst_pe=self.tst_pe, rnn_bidirectional=self.rnn_bidirectional,
            aux_gesture_classes=int(getattr(self, "aux_gesture_classes_", 0)),
            aux_orientation_classes=int(getattr(self, "aux_orientation_classes_", 0)),
            aux_phase_classes=int(getattr(self, "aux_phase_classes_", 0)),
            use_spectrogram_branch=bool(getattr(self, "use_spectrogram_branch", False)),
            spectrogram_n_fft=int(getattr(self, "spectrogram_n_fft", 64)),
            spectrogram_hop_length=int(getattr(self, "spectrogram_hop_length", 16)),
            spectrogram_filters=int(getattr(self, "spectrogram_filters", 32)),
            spectrogram_depth=int(getattr(self, "spectrogram_depth", 2)),
            spectrogram_kernel_size=int(getattr(self, "spectrogram_kernel_size", 3)),
            spectrogram_dropout=float(getattr(self, "spectrogram_dropout", 0.1)),
            spectrogram_channels=int(getattr(self, "spectrogram_channels", 3)),
            spectrogram_log_scale=bool(getattr(self, "spectrogram_log_scale", True)),
        ).to(self.device_)

    def _resolve_device(self) -> torch.device:
        if self.device in {None, "auto"}:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    # -- sequence label extraction & internal validation split ----------------
    def _extract_sequence_labels(self, X: pd.DataFrame, y: Any) -> Tuple[pd.Series, Optional[pd.Series]]:
        seq_col = self.extractor.sequence_col if self.extractor is not None else SEQ_COL
        seq_order = pd.Index(X[seq_col].astype(str).unique(), name=seq_col)
        group_series: Optional[pd.Series] = None
        g_col = self.validation_group_column

        if isinstance(y, pd.DataFrame):
            target_col = self.primary_target if self.primary_target in y.columns else [
                c for c in y.columns if c not in {seq_col, "subject", "is_target"}
            ][0]
            if seq_col in y.columns:
                grouped = y.groupby(y[seq_col].astype(str), sort=False)[target_col].first()
                labels = grouped.reindex(seq_order)
                if g_col and g_col in y.columns:
                    group_series = y.groupby(y[seq_col].astype(str), sort=False)[g_col].first().reindex(seq_order)
            elif len(y) == len(X):
                tmp = pd.DataFrame({seq_col: X[seq_col].astype(str).to_numpy(), target_col: y[target_col].to_numpy()})
                labels = tmp.groupby(seq_col, sort=False)[target_col].first().reindex(seq_order)
            else:
                labels = pd.Series(y[target_col].to_numpy(), index=seq_order[:len(y)])
        elif isinstance(y, pd.Series):
            if len(y) == len(X):
                tmp = pd.DataFrame({seq_col: X[seq_col].astype(str).to_numpy(), "y": y.to_numpy()})
                labels = tmp.groupby(seq_col, sort=False)["y"].first().reindex(seq_order)
            elif y.index.isin(seq_order).all():
                labels = y.reindex(seq_order)
            else:
                labels = pd.Series(y.to_numpy(), index=seq_order[:len(y)])
        else:
            arr = np.asarray(y)
            if len(arr) == len(X):
                tmp = pd.DataFrame({seq_col: X[seq_col].astype(str).to_numpy(), "y": arr})
                labels = tmp.groupby(seq_col, sort=False)["y"].first().reindex(seq_order)
            else:
                labels = pd.Series(arr, index=seq_order[:len(arr)])

        if group_series is None and g_col and g_col in X.columns:
            group_series = X.groupby(X[seq_col].astype(str), sort=False)[g_col].first().reindex(seq_order)
        if labels.isna().any():
            raise ValueError("Missing sequence labels for one or more sequences in X")
        return labels.astype(str), group_series

    def _split_validation_sequences(
        self, X: pd.DataFrame, y: Any
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        seq_col = self.extractor_.sequence_col
        labels, groups = self._extract_sequence_labels(X, y)
        seq_ids = labels.index
        val_frac = float(self.validation_split)
        if val_frac <= 0 or len(seq_ids) < 2:
            self.train_sequence_ids_ = seq_ids
            self.preprocessing_sequence_ids_ = seq_ids
            self.validation_sequence_ids_ = pd.Index([], name=seq_col)
            return X, X.loc[X.index[:0]].copy(), labels, labels.loc[labels.index[:0]]

        if groups is not None and groups.nunique() >= 2:
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=int(self.random_state))
            fit_idx, val_idx = next(splitter.split(seq_ids, labels, groups=groups))
        else:
            rng = np.random.default_rng(int(self.random_state))
            perm = rng.permutation(len(seq_ids))
            n_val = max(1, min(len(seq_ids) - 1, int(round(len(seq_ids) * val_frac))))
            val_idx = np.sort(perm[:n_val])
            fit_idx = np.sort(perm[n_val:])

        fit_seqs = seq_ids[fit_idx]
        val_seqs = seq_ids[val_idx]
        self.train_sequence_ids_ = fit_seqs
        self.preprocessing_sequence_ids_ = fit_seqs
        self.validation_sequence_ids_ = val_seqs

        seq_str = X[seq_col].astype(str)
        X_fit = X.loc[seq_str.isin(fit_seqs)].copy()
        X_val = X.loc[seq_str.isin(val_seqs)].copy()
        return X_fit, X_val, labels.loc[fit_seqs], labels.loc[val_seqs]

    # -- fit / predict / score ------------------------------------------------
    def _record_failure(self, exc: Exception):
        self.fit_failed_ = True
        self.fit_error_ = f"{type(exc).__name__}: {exc}"
        if self.candidate_failure_log:
            try:
                path = Path(self.candidate_failure_log)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"error": self.fit_error_, "time": time.time()}) + "\n")
            except Exception:
                pass
        warnings.warn(f"Candidate skipped: {self.fit_error_}", RuntimeWarning)

    def fit(self, X: pd.DataFrame, y: Any):
        self.fit_failed_ = False
        self.fit_error_ = None
        self.extraction_timed_out_ = False
        self.extraction_cap_seconds_ = self.max_extraction_seconds
        self.training_cap_seconds_ = self.max_candidate_seconds
        self.cache_stats_delta_ = {}
        cache_before = speed_cache_stats_snapshot()
        try:
            result = self._fit_impl(X, y)
            self.cache_stats_delta_ = speed_cache_stats_delta(cache_before, speed_cache_stats_snapshot())
            self.fit_seconds_ = float(getattr(self, "training_budget_elapsed_seconds_", 0.0))
            self.total_seconds_ = float(getattr(self, "extraction_seconds_", 0.0)) + self.fit_seconds_
            if self.verbose and int(self.verbose) > 0:
                print(f"  [candidate time] t_extract={self.extraction_seconds_:.1f}s t_fit={self.fit_seconds_:.1f}s t_total={self.total_seconds_:.1f}s {format_speed_cache_delta(self.cache_stats_delta_)} {_format_ram_status()}", flush=True)
            return result
        except Exception as exc:
            self.cache_stats_delta_ = speed_cache_stats_delta(cache_before, speed_cache_stats_snapshot())
            if isinstance(exc, ExtractionTimeoutError):
                self.extraction_timed_out_ = True
                self.extraction_seconds_ = float(exc.elapsed_seconds)
                self.extraction_cap_seconds_ = float(exc.cap_seconds)
            self.fit_seconds_ = float(getattr(self, "training_budget_elapsed_seconds_", 0.0))
            self.total_seconds_ = float(getattr(self, "extraction_seconds_", 0.0)) + self.fit_seconds_
            self._record_failure(exc)
            if self.invalid_candidate_policy == "raise":
                raise
            return self

    def _fit_impl(self, X: pd.DataFrame, y: Any):
        self.validate()
        fit_started_at = time.monotonic()
        # max_candidate_seconds is the training budget. It starts only after
        # train/validation extraction, featurisation and scaling below;
        # augmentation, model setup, pretraining, training epochs and
        # validation epochs are inside it. Extraction has no separate cap.
        budget = float(self.max_candidate_seconds) if self.max_candidate_seconds is not None else None
        self.timed_out_ = False
        self.extraction_seconds_ = 0.0
        self.training_budget_seconds_ = budget
        self.training_budget_elapsed_seconds_ = 0.0
        self.total_fit_seconds_ = 0.0

        seed = int(self.random_state or 42)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.extractor_, self.augmentor_ = self._build_subcomponents()
        X_fit, X_val, y_fit_seq, y_val_seq = self._split_validation_sequences(X, y)

        self.le_ = LabelEncoder()
        self.le_.fit(pd.concat([y_fit_seq, y_val_seq], axis=0))
        self.classes_ = self.le_.classes_
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise InvalidParams("Training partition must contain at least 2 distinct target classes")

        # Optional composite target (gesture x orientation) marginalized back to primary classes at inference
        self._composite_to_primary_ = None
        train_le = self.le_
        y_fit_train_seq, y_val_train_seq = y_fit_seq, y_val_seq
        if self.target_mode == "composite_gesture_orient_phase" and isinstance(y, pd.DataFrame) and "orientation" in y.columns:
            seq_col = self.extractor_.sequence_col
            if seq_col in y.columns:
                orient_map = y.groupby(y[seq_col].astype(str), sort=False)["orientation"].first().astype(str)
            elif len(y) == len(X):
                orient_map = pd.Series(y["orientation"].astype(str).to_numpy(), index=X[seq_col].astype(str)).groupby(level=0, sort=False).first()
            else:
                orient_map = None
            if orient_map is not None:
                comp_fit = y_fit_seq.astype(str) + "||" + y_fit_seq.index.map(orient_map).fillna("unk").astype(str)
                comp_val = y_val_seq.astype(str) + "||" + y_val_seq.index.map(orient_map).fillna("unk").astype(str) if len(y_val_seq) else y_val_seq
                comp_all = pd.concat([comp_fit, comp_val], axis=0)
                if comp_all.nunique() > n_classes:
                    train_le = LabelEncoder().fit(comp_all)
                    y_fit_train_seq, y_val_train_seq = comp_fit, comp_val
                    prim_idx = [int(self.le_.transform([c.split("||", 1)[0]])[0]) for c in train_le.classes_]
                    self._composite_to_primary_ = np.asarray(prim_idx, dtype=np.int64)
        n_train_classes = len(train_le.classes_)

        extraction_started_at = time.monotonic()
        with extraction_deadline_context(self.max_extraction_seconds):

            raw_fit = self.extractor_.raw_chunks(X_fit)
            feat_fit = self.extractor_.featurize(raw_fit)
            self.extractor_.fit_scalers(feat_fit)
            train_chunks = self.extractor_.scale(feat_fit)

            # Optional supervised top-k selection of static features (training windows only)
            self.static_feature_scores_ = None
            if self.static_top_k is not None:
                win_labels = self.le_.transform(
                    pd.Series(train_chunks["sequence_ids"].astype(str)).map(y_fit_seq).to_numpy()
                )
                keep, self.static_feature_scores_ = self.extractor_.select_static_top_k(
                    train_chunks, win_labels, int(self.static_top_k),
                )
                if len(keep) != train_chunks["static"].shape[1]:
                    feat_fit = dict(feat_fit)
                    feat_fit["static"] = feat_fit["static"][:, keep]
                    feat_fit["static_names"] = list(self.extractor_.static_names_)
                    train_chunks = self.extractor_.scale(feat_fit)
                if self.verbose and int(self.verbose) > 0:
                    print(f"  [feature selection] kept {len(keep)} static features (top_k={self.static_top_k})", flush=True)
            self.descriptor_feature_names_ = list(self.extractor_.descriptor_feature_names_)
            self.static_feature_names_ = list(self.extractor_.static_names_)
            self.feature_manifest_ = getattr(self.extractor_, "feature_manifest_", None)

            # Validation extraction is also outside the training budget. Do it
            # before augmentation so the budget boundary is unambiguous.
            val_chunks = self.extractor_.transform_chunks(X_val) if len(X_val) else None
            self.extraction_seconds_ = time.monotonic() - extraction_started_at  # point 22
            check_extraction_deadline("extraction complete")

        budget_started_at = time.monotonic()
        if self.verbose and int(self.verbose) > 0:
            budget_text = f"{budget:.0f}s" if budget is not None else "none"
            print(
                f"  [budget] t_extract={self.extraction_seconds_:.1f}s excluded; "
                f"training budget={budget_text} starts now "
                f"(augmentation/setup/pretraining/train/val inside)",
                flush=True,
            )

        # Augmentation is inside the training budget, including featurising
        # and scaling each augmented replica.
        if self.augmentor_.enabled():
            replicas = [train_chunks]
            for _ in range(int(self.augmentor_.n_copies)):
                aug_raw = self.augmentor_.augment_chunks(raw_fit, rng)
                aug_feat = self.extractor_.featurize(aug_raw)
                replicas.append(self.extractor_.scale(aug_feat))
            train_chunks = _concat_chunk_dicts(replicas)

        y_train_win = train_le.transform(
            pd.Series(train_chunks["sequence_ids"].astype(str)).map(y_fit_train_seq).to_numpy()
        )
        y_val_win = (
            train_le.transform(pd.Series(val_chunks["sequence_ids"].astype(str)).map(y_val_train_seq).to_numpy())
            if val_chunks is not None and len(val_chunks["sequence_ids"]) else None
        )

        # Auxiliary-head targets (Keith 2 Jan 2027). Gesture = 18-class label,
        # orientation = 4-class label, phase = behaviour at window position
        # (move / at target / performs gesture). Missing column disables head.
        self.aux_gesture_classes_ = 0
        self.aux_orientation_classes_ = 0
        self.aux_phase_classes_ = 0
        aux_targets: Dict[str, np.ndarray] = {}
        aux_loss_weights: Dict[str, float] = {}
        train_seq_ids = pd.Series(train_chunks["sequence_ids"].astype(str))
        for head_name, column, weight in (
            ("gesture", "gesture", self.gesture_auxiliary_loss_weight),
            ("orientation", "orientation", self.orientation_auxiliary_loss_weight),
        ):
            if self._auxiliary_head_enabled(head_name):
                seq_labels = self._auxiliary_sequence_labels(X, y, column)
                if seq_labels is not None and seq_labels.nunique() > 1:
                    encoder = LabelEncoder().fit(seq_labels)
                    mapped = train_seq_ids.map(seq_labels)
                    if mapped.notna().all():
                        aux_targets[head_name] = encoder.transform(mapped.astype(str)).astype(np.int64)
                        setattr(self, f"aux_{head_name}_classes_", len(encoder.classes_))
                        setattr(self, f"aux_{head_name}_encoder_", encoder)
                        aux_loss_weights[head_name] = float(weight)
                        print(f"  [auxiliary] {head_name} head on: {len(encoder.classes_)} classes, loss weight {float(weight)}", flush=True)
        if self._auxiliary_head_enabled("phase") and isinstance(X, pd.DataFrame) and "behavior" in X.columns:
            seq_col = self.extractor_.sequence_col
            phase_map = {
                "Relaxes and moves hand to target location": 0,
                "Moves hand to target location": 0,
                "Hand at target location": 1,
                "Performs gesture": 2,
            }
            behavior_codes = X["behavior"].astype(str).map(phase_map).fillna(0).astype(np.int64)
            behavior_by_sequence = {
                str(seq_id): codes.to_numpy()
                for seq_id, codes in behavior_codes.groupby(X[seq_col].astype(str), sort=False)
            }
            win_starts = np.asarray(train_chunks.get("window_starts_s", np.zeros(len(train_seq_ids))), dtype=np.float64)
            seq_durations = np.maximum(np.asarray(train_chunks.get("sequence_durations_s", np.ones(len(train_seq_ids))), dtype=np.float64), 1e-6)
            phase_targets = np.zeros(len(train_seq_ids), dtype=np.int64)
            for window_index, seq_id in enumerate(train_seq_ids):
                codes = behavior_by_sequence.get(str(seq_id))
                if codes is not None and len(codes):
                    position = int(np.clip(win_starts[window_index] / seq_durations[window_index], 0.0, 0.999) * len(codes))
                    phase_targets[window_index] = int(codes[position])
            if len(np.unique(phase_targets)) > 1:
                aux_targets["phase"] = phase_targets
                self.aux_phase_classes_ = 3
                aux_loss_weights["phase"] = float(self.phase_auxiliary_loss_weight)
                print(f"  [auxiliary] phase head on: 3 classes, loss weight {float(self.phase_auxiliary_loss_weight)}", flush=True)

        branch_specs = {
            name: (arr.shape[1], arr.shape[2])
            for name, arr in train_chunks["branches"].items()
        }
        static_dim = train_chunks["static"].shape[1]
        self.branch_specs_ = branch_specs
        self.static_dim_ = static_dim
        self.device_ = self._resolve_device()

        self.model_ = self._build_net(branch_specs, static_dim, n_train_classes)
        self.model_, self.torch_compile_seconds_, self.torch_compile_error_ = maybe_compile_model(
            self.model_, enabled=bool(getattr(self, "use_torch_compile", False)),
            mode=str(getattr(self, "torch_compile_mode", "reduce-overhead")),
            device=self.device_)
        phase_head: Optional[nn.Module] = None
        if self.use_phase_mask_head:
            f_dim = int(self.fusion_units)
            phase_head = nn.Linear(max(8, f_dim), 1).to(self.device_)

        # Point 5: pre-stage chunk tensors once (GPU if it fits, else pinned
        # CPU + non_blocking). _slice_batch then indexes tensors, no per-batch
        # numpy fancy-index/.copy()/synchronous H2D.
        for _ch in (train_chunks, val_chunks):
            if _ch is not None:
                self._stage_chunks(_ch)
        if "_staged" in train_chunks:
            _yt = torch.as_tensor(np.ascontiguousarray(y_train_win), dtype=torch.long)
            train_chunks["_staged"]["y"] = _yt.to(self.device_, non_blocking=True) if _amp_enabled(self.device_) else _yt
        class_weights_t: Optional[torch.Tensor] = None
        if self.class_weight_mode == "balanced":
            counts = np.bincount(y_train_win, minlength=n_train_classes).astype(np.float64)
            weights = np.where(counts > 0, len(y_train_win) / (n_train_classes * np.maximum(counts, 1.0)), 1.0)
            class_weights_t = torch.tensor(weights, dtype=torch.float32, device=self.device_)

        if str(self.loss_name).lower() == "focal":
            criterion: nn.Module = FocalLoss(
                gamma=self.focal_gamma, weight=class_weights_t,
                label_smoothing=self.label_smoothing,
            )
        else:
            criterion = nn.CrossEntropyLoss(
                weight=class_weights_t, label_smoothing=float(self.label_smoothing),
            )

        self._run_pretraining_and_warmup_stages(
            X_fit, y, train_chunks, y_train_win,
            branch_specs, static_dim, rng, criterion,
            val_chunks=val_chunks, y_val_win=y_val_win,
        )

        eff_lr = float(self.finetuning_learning_rate) if float(self.finetuning_learning_rate) > 0.0 else float(self.learning_rate)
        opt_name = str(self.optimizer_name).lower()
        opt_params = list(self.model_.parameters()) + (list(phase_head.parameters()) if phase_head is not None else [])
        if opt_name == "muon_aux_adam":
            optimizer: torch.optim.Optimizer = MuonWithAuxAdam(
                opt_params, lr=eff_lr, weight_decay=float(self.weight_decay), momentum=0.95,
            )
        elif opt_name in {"adamw", "adam"}:
            optimizer = build_adam_optimizer(
                opt_params, optimizer_name=opt_name, learning_rate=eff_lr,
                weight_decay=float(self.weight_decay), device=self.device_,
                use_fused=bool(getattr(self, "use_fused_optimizer", False)))
        else:
            optimizer = torch.optim.SGD(
                opt_params, lr=eff_lr,
                momentum=float(self.momentum), weight_decay=float(self.weight_decay),
            )

        n_samples = len(y_train_win)
        batch_size = max(1, int(self.batch_size))
        steps_per_epoch = max(1, int(math.ceil(n_samples / batch_size)))
        total_epochs = max(1, int(self.epochs))
        sched_type = str(self.lr_scheduler_type).lower() if self.use_lr_scheduler else "none"
        scheduler: Any = None
        if sched_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, int(self.cosine_t_max or total_epochs)), eta_min=float(self.min_lr),
            )
        elif sched_type == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=float(self.lr_factor),
                patience=max(1, int(self.lr_patience)), min_lr=float(self.min_lr),
            )
        elif sched_type == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=eff_lr,
                epochs=total_epochs, steps_per_epoch=steps_per_epoch,
            )

        self.history_ = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": [],
                         "extract_seconds": [], "train_seconds": [], "val_seconds": [],
                         "budget_seconds": []}  # point 22
        scaler = _grad_scaler(self.device_)  # point 2
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True  # point 9
        best_val_loss = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch_ = 1
        self.hopeless_aborted_ = False
        patience_left = int(self.early_stopping_patience)
        present_col_idx = {
            name: train_chunks["static_names"].index(f"present_{name}")
            for name in MODALITIES
            if f"present_{name}" in train_chunks["static_names"]
        }

        ema_state: Optional[Dict[str, torch.Tensor]] = (
            {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            if self.use_ema else None
        )
        mixup_mode = str(getattr(self.augmentor_, "mixup_mode", "none") or "none").lower()
        mixup_alpha = float(getattr(self.augmentor_, "mixup_alpha", 0.2) or 0.2)
        win_starts_arr = np.asarray(train_chunks.get("window_starts_s", np.zeros(n_samples)), dtype=np.float32)
        seq_durs_arr = np.maximum(np.asarray(train_chunks.get("sequence_durations_s", np.ones(n_samples)), dtype=np.float32), 1e-6)
        win_phase_target = np.clip(win_starts_arr / seq_durs_arr, 0.0, 1.0)

        for epoch in range(1, total_epochs + 1):
            budget_elapsed = time.monotonic() - budget_started_at
            if epoch > max(1, int(getattr(self, "min_epochs", 0) or 0)) and budget is not None and (
                    budget_elapsed > budget
                    or budget_elapsed + 1.1 * getattr(self, "_last_epoch_seconds_", 0.0) > budget):
                # End-of-epoch estimate + 10% safety margin: stop before
                # starting an epoch that would overrun the training cap.
                # Epoch 1 always runs, even if augmentation/setup alone
                # exceeded the budget, so the candidate still scores.
                self.timed_out_ = True
                self.training_budget_elapsed_seconds_ = float(budget_elapsed)
                if self.verbose and int(self.verbose) > 0:
                    print(f"  [timeout] training budget {budget:.0f}s hit before epoch {epoch}; "
                          f"t_extract={self.extraction_seconds_:.1f}s excluded, "
                          f"t_budget={budget_elapsed:.1f}s; stopping after epoch {epoch - 1}",
                          flush=True)
                break
            _t_epoch = time.monotonic(); _t_epoch_pc = time.perf_counter()
            self.model_.train()
            if phase_head is not None:
                phase_head.train()
            if int(self.warmup_epochs) > 0 and epoch <= int(self.warmup_epochs) and sched_type != "onecycle":
                warm_lr = eff_lr * (epoch / float(self.warmup_epochs))
                for pg in optimizer.param_groups:
                    pg["lr"] = warm_lr

            order = rng.permutation(n_samples)
            epoch_loss_t = torch.zeros((), dtype=torch.float32, device=self.device_)   # point 5: GPU accumulators
            correct_t = torch.zeros((), dtype=torch.long, device=self.device_)
            total = 0

            for start in range(0, n_samples, batch_size):
                idx = order[start:start + batch_size]
                # Batch-Norm requires >= 2 samples in training mode
                if len(idx) == 1 and n_samples > 1:
                    idx = np.r_[idx, order[0]]
                b_branches, b_masks, b_present, b_static = self._slice_batch(
                    train_chunks, idx, rng=rng, apply_sensor_drop=True, present_col_idx=present_col_idx,
                )
                _staged_y = train_chunks.get("_staged", {}).get("y")
                b_y = (_staged_y[torch.as_tensor(idx, device=_staged_y.device)]
                       if _staged_y is not None else
                       torch.as_tensor(y_train_win[idx], dtype=torch.long, device=self.device_))

                optimizer.zero_grad(set_to_none=True)
                lam = 1.0
                b_y2 = b_y
                if mixup_mode in {"standard", "phase_matched"} and len(idx) >= 2 and mixup_alpha > 0:
                    lam = float(rng.beta(mixup_alpha, mixup_alpha))
                    if mixup_mode == "phase_matched":
                        perm_np = np.arange(len(idx))
                        y_np = y_train_win[idx]
                        for cls_v in np.unique(y_np):
                            pos_c = np.flatnonzero(y_np == cls_v)
                            if len(pos_c) > 1:
                                perm_np[pos_c] = rng.permutation(pos_c)
                        perm = torch.as_tensor(perm_np, dtype=torch.long, device=self.device_)
                    else:
                        perm = torch.randperm(len(idx), device=self.device_)
                    b_branches = {k: lam * v + (1.0 - lam) * v[perm] for k, v in b_branches.items()}
                    b_static = lam * b_static + (1.0 - lam) * b_static[perm]
                    b_y2 = b_y[perm]

                phase_prediction = None
                aux_logits: Dict[str, torch.Tensor] = {}
                with _autocast(self.device_):
                    if phase_head is not None:
                        _, fused = self.model_.encode_with_branches(b_branches, b_masks, b_present, b_static)
                        logits = self.model_.classifier(fused)
                        phase_prediction = phase_head(fused).squeeze(-1)
                        if aux_targets:
                            if self.model_.aux_gesture_head is not None:
                                aux_logits["gesture"] = self.model_.aux_gesture_head(fused)
                            if self.model_.aux_orientation_head is not None:
                                aux_logits["orientation"] = self.model_.aux_orientation_head(fused)
                            if self.model_.aux_phase_head is not None:
                                aux_logits["phase"] = self.model_.aux_phase_head(fused)
                    elif aux_targets:
                        logits, aux_logits = self.model_.forward_with_aux(b_branches, b_masks, b_present, b_static)
                    else:
                        logits = self.model_(b_branches, b_masks, b_present, b_static)
                logits = logits.float()
                phase_loss = None
                if phase_prediction is not None:
                    phase_target = torch.as_tensor(win_phase_target[idx], dtype=torch.float32, device=self.device_)
                    phase_loss = nn.functional.binary_cross_entropy_with_logits(
                        phase_prediction.float(), phase_target)

                loss = lam * criterion(logits, b_y) + (1.0 - lam) * criterion(logits, b_y2) if lam < 1.0 else criterion(logits, b_y)
                for aux_name, aux_logit in aux_logits.items():
                    aux_target = torch.as_tensor(aux_targets[aux_name][idx], dtype=torch.long, device=self.device_)
                    aux_loss = nn.functional.cross_entropy(aux_logit.float(), aux_target)
                    if lam < 1.0:
                        aux_loss = lam * aux_loss + (1.0 - lam) * nn.functional.cross_entropy(aux_logit.float(), aux_target[perm])
                    loss = loss + aux_loss_weights[aux_name] * aux_loss
                if phase_loss is not None:
                    loss = loss + 0.1 * phase_loss.float()
                scaler.scale(loss).backward()
                if self.gradient_clip_norm is not None and float(self.gradient_clip_norm) > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(opt_params, float(self.gradient_clip_norm))
                scaler.step(optimizer)
                scaler.update()
                if ema_state is not None:
                    with torch.no_grad():
                        for k, v in self.model_.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema_state[k].mul_(0.995).add_(v.detach(), alpha=0.005)
                            else:
                                ema_state[k].copy_(v.detach())
                if sched_type == "onecycle" and scheduler is not None:
                    scheduler.step()

                bs = len(idx)
                epoch_loss_t = epoch_loss_t + loss.detach() * bs  # point 5: no sync
                correct_t = correct_t + (logits.detach().argmax(dim=-1) == b_y).sum()
                total += bs

            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device_)  # timing boundary only
            _train_seconds = time.perf_counter() - _t_epoch_pc  # point 22 (excl. val)
            train_loss = float(epoch_loss_t.item()) / max(1, total)  # once/epoch
            train_acc = int(correct_t.item()) / max(1, total)
            _t_val = time.monotonic(); _t_val_pc = time.perf_counter()
            if val_chunks is not None and y_val_win is not None and len(y_val_win):
                val_loss, val_acc = self._evaluate_chunks(val_chunks, y_val_win, criterion)
            else:
                val_loss, val_acc = train_loss, train_acc
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device_)
            _val_seconds = time.perf_counter() - _t_val_pc  # point 22
            self._last_epoch_seconds_ = _train_seconds + _val_seconds
            budget_elapsed = time.monotonic() - budget_started_at
            self.training_budget_elapsed_seconds_ = float(budget_elapsed)

            self.history_["loss"].append(float(train_loss))
            self.history_["val_loss"].append(float(val_loss))
            self.history_["accuracy"].append(float(train_acc))
            self.history_["val_accuracy"].append(float(val_acc))
            self.history_["extract_seconds"].append(float(getattr(self, "extraction_seconds_", 0.0)) if epoch == 1 else 0.0)
            self.history_["train_seconds"].append(float(_train_seconds))
            self.history_["val_seconds"].append(float(_val_seconds))
            self.history_["budget_seconds"].append(float(budget_elapsed))

            if self.verbose and int(self.verbose) > 0:
                budget_text = f"{budget:.0f}s" if budget is not None else "none"
                print(
                    f"  [epoch {epoch}/{total_epochs}] loss={train_loss:.4f} acc={train_acc:.4f} | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                    f"t_extract={self.extraction_seconds_:.1f}s excluded "
                    f"t_train={_train_seconds:.1f}s t_val={_val_seconds:.1f}s "
                    f"t_budget={budget_elapsed:.1f}s/{budget_text}",
                    flush=True,
                )

            if sched_type == "cosine" and scheduler is not None and epoch > int(self.warmup_epochs):
                scheduler.step()
            elif sched_type == "plateau" and scheduler is not None:
                scheduler.step(val_loss)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                self.best_epoch_ = epoch
                if self.restore_best_weights:
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                patience_left = adaptive_patience(
                    int(self.early_stopping_patience), epoch, total_epochs,
                    enabled=bool(getattr(self, "adaptive_early_stopping", False)))
            elif int(self.early_stopping_patience) > 0 and epoch >= int(getattr(self, "min_epochs", 0) or 0):
                patience_left -= 1
                if patience_left <= 0:
                    break
            self.hopeless_aborted_ = bool(
                getattr(self, "hopeless_abort_enabled", False)
                and should_abort_hopeless_fold(
                    epoch=epoch,
                    min_epochs=max(int(getattr(self, "hopeless_abort_min_epochs", 3) or 3),
                                   int(getattr(self, "min_epochs", 0) or 0)),
                    val_loss=float(val_loss),
                    first_val_loss=float(self.history_["val_loss"][0]) if self.history_["val_loss"] else None,
                    loss_factor=float(getattr(self, "hopeless_abort_loss_factor", 2.0) or 2.0),
                    absolute_threshold=getattr(self, "hopeless_abort_val_loss_threshold", None)))
            if self.hopeless_aborted_:
                if self.verbose and int(self.verbose) > 0:
                    print(f"  [hopeless abort] epoch {epoch} val_loss={val_loss:.4f}", flush=True)
                break

        self.epochs_run_ = len(self.history_["loss"])
        self.training_budget_elapsed_seconds_ = float(time.monotonic() - budget_started_at)
        if budget is not None and self.training_budget_elapsed_seconds_ > budget:
            self.timed_out_ = True
        self.total_fit_seconds_ = float(time.monotonic() - fit_started_at)
        if self.restore_best_weights and best_state is not None:
            self.model_.load_state_dict({k: v.to(self.device_) for k, v in best_state.items()})
        elif ema_state is not None:
            self.model_.load_state_dict({k: v.to(self.device_) for k, v in ema_state.items()})
        self.model_.eval()
        return self

    def _stage_chunks(self, chunks: Dict[str, Any]) -> None:
        """Point 5: convert chunk arrays to tensors once. GPU-resident when
        CUDA (fallback pinned CPU on OOM), pinned CPU otherwise."""
        def _t(arr, dtype):
            t = torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype)
            if _amp_enabled(self.device_):
                try:
                    return t.to(self.device_, non_blocking=True)
                except RuntimeError:
                    return t.pin_memory()
            return t
        try:
            chunks["_staged"] = {
                "branches": {k: _t(v, torch.float32) for k, v in chunks["branches"].items()},
                "masks": {k: _t(v, torch.bool) for k, v in chunks["masks"].items()},
                "present": _t(chunks["present"], torch.bool),
                "static": _t(chunks["static"], torch.float32),
            }
        except Exception:
            chunks.pop("_staged", None)  # fall back to numpy path

    def _slice_batch(
        self, chunks: Mapping[str, Any], idx: np.ndarray, *,
        rng: Optional[np.random.Generator] = None, apply_sensor_drop: bool = False,
        present_col_idx: Optional[Mapping[str, int]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        staged = chunks.get("_staged") if isinstance(chunks, Mapping) else None
        if staged is not None:
            dev = staged["static"].device
            t_idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=dev)
            def _take(t):
                out = t[t_idx]
                return out.to(self.device_, non_blocking=True) if out.device != torch.device(self.device_) else out
            b_branches = {k: _take(v) for k, v in staged["branches"].items()}
            b_masks = {k: _take(v) for k, v in staged["masks"].items()}
            b_present = _take(staged["present"]).clone()
            b_static = _take(staged["static"]).clone()
            if apply_sensor_drop and rng is not None and (
                self.augmentor_.sensor_drop_prob > 0 or self.augmentor_.sensor_drop_joint_prob > 0
            ):
                keep = torch.as_tensor(self.augmentor_.sample_modality_keep(len(idx), rng),
                                        dtype=torch.bool, device=self.device_)
                b_present = b_present & keep
                for j, name in ((1, "thm"), (2, "tof")):
                    dropped = ~keep[:, j]
                    if dropped.any():
                        if name in b_branches:
                            b_branches[name] = b_branches[name].clone()
                            b_branches[name][dropped] = 0.0
                        if present_col_idx and name in present_col_idx:
                            b_static[dropped, present_col_idx[name]] = 0.0
            b_branches = {k: _sanitise_fp32(v) for k, v in b_branches.items()}
            return b_branches, b_masks, b_present, _sanitise_fp32(b_static)
        present = chunks["present"][idx].copy()
        static = chunks["static"][idx].copy()
        branches_np = {k: v[idx] for k, v in chunks["branches"].items()}

        if apply_sensor_drop and rng is not None and (
            self.augmentor_.sensor_drop_prob > 0 or self.augmentor_.sensor_drop_joint_prob > 0
        ):
            keep = self.augmentor_.sample_modality_keep(len(idx), rng)
            present &= keep
            for j, name in ((1, "thm"), (2, "tof")):
                dropped = ~keep[:, j]
                if dropped.any():
                    if name in branches_np:
                        branches_np[name] = branches_np[name].copy()
                        branches_np[name][dropped] = 0.0
                    if present_col_idx and name in present_col_idx:
                        static[dropped, present_col_idx[name]] = 0.0

        b_branches = {
            k: torch.as_tensor(v, dtype=torch.float32, device=self.device_)
            for k, v in branches_np.items()
        }
        b_masks = {
            k: torch.as_tensor(v[idx], dtype=torch.bool, device=self.device_)
            for k, v in chunks["masks"].items()
        }
        b_present = torch.as_tensor(present, dtype=torch.bool, device=self.device_)
        b_static = torch.as_tensor(static, dtype=torch.float32, device=self.device_)
        b_branches = {k: _sanitise_fp32(v) for k, v in b_branches.items()}
        return b_branches, b_masks, b_present, _sanitise_fp32(b_static)

    def _evaluate_chunks(self, chunks: Mapping[str, Any], y_win: np.ndarray, criterion: nn.Module) -> Tuple[float, float]:
        # Point 10: inference_mode, eval batch max(256, 4*batch), AMP, GPU accumulators.
        self.model_.eval()
        bs = max(256, 4 * max(1, int(self.batch_size)))
        while True:
            try:
                return self._evaluate_chunks_bs(chunks, y_win, criterion, bs)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or bs <= 64:
                    raise
                bs = max(64, bs // 2)  # 256 -> 128 -> 64 fallback
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _evaluate_chunks_bs(self, chunks, y_win, criterion, bs):
        n = len(y_win)
        total_loss_t = torch.zeros((), dtype=torch.float32, device=self.device_)
        correct_t = torch.zeros((), dtype=torch.long, device=self.device_)
        with torch.inference_mode():
            for start in range(0, n, bs):
                idx = np.arange(start, min(n, start + bs))
                b_branches, b_masks, b_present, b_static = self._slice_batch(chunks, idx)
                b_y = torch.as_tensor(y_win[idx], dtype=torch.long, device=self.device_)
                with _autocast(self.device_):
                    logits = self.model_(b_branches, b_masks, b_present, b_static)
                loss = criterion(logits.float(), b_y)
                total_loss_t = total_loss_t + loss * len(idx)
                correct_t = correct_t + (logits.argmax(dim=-1) == b_y).sum()
        return float(total_loss_t.item()) / max(1, n), int(correct_t.item()) / max(1, n)

    def get_history_dict(self) -> Dict[str, List[float]]:
        return dict(getattr(self, "history_", {}))

    def predict_window_proba(self, chunks: Mapping[str, Any]) -> np.ndarray:
        """Predict class probabilities ``(N_windows, n_classes)`` for pre-extracted chunks."""
        if getattr(self, "fit_failed_", False) or not hasattr(self, "model_"):
            raise RuntimeError(f"Model was not fitted successfully: {getattr(self, 'fit_error_', 'unfitted')}")
        self.model_.eval()
        n = len(chunks["sequence_ids"])
        if n == 0:
            return np.zeros((0, len(self.classes_)), dtype=np.float32)
        bs = max(1, int(self.batch_size))
        out = []
        with torch.inference_mode():
            for start in range(0, n, bs):
                idx = np.arange(start, min(n, start + bs))
                b_branches, b_masks, b_present, b_static = self._slice_batch(chunks, idx)
                with _autocast(self.device_):
                    logits = self.model_(b_branches, b_masks, b_present, b_static)
                    if self.tta_mode == "time_stretch_shift":
                        # Average logits with small forward/backward circular time shifts
                        l_fwd = self.model_(
                            {k: torch.roll(v, shifts=max(1, v.shape[1] // 20), dims=1) for k, v in b_branches.items()},
                            b_masks, b_present, b_static,
                        )
                        l_bwd = self.model_(
                            {k: torch.roll(v, shifts=-max(1, v.shape[1] // 20), dims=1) for k, v in b_branches.items()},
                            b_masks, b_present, b_static,
                        )
                        logits = (logits + l_fwd + l_bwd) / 3.0
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                if getattr(self, "_composite_to_primary_", None) is not None:
                    marg = np.zeros((probs.shape[0], len(self.classes_)), dtype=np.float32)
                    for c_idx, p_idx in enumerate(self._composite_to_primary_):
                        marg[:, p_idx] += probs[:, c_idx]
                    probs = marg
                out.append(probs)
        return np.vstack(out).astype(np.float32)

    def aggregate_window_proba(
        self, window_proba: np.ndarray, sequence_ids: np.ndarray,
        seq_order: Optional[Sequence[str]] = None,
    ) -> Tuple[pd.Index, np.ndarray]:
        """Aggregate window probabilities into one probability vector per sequence."""
        seq_str = pd.Series(sequence_ids.astype(str))
        if seq_order is None:
            unique_seqs = pd.Index(seq_str.unique(), name=self.extractor_.sequence_col)
        else:
            unique_seqs = pd.Index([str(s) for s in seq_order], name=self.extractor_.sequence_col)
        n_classes = window_proba.shape[1]
        agg = np.zeros((len(unique_seqs), n_classes), dtype=np.float32)
        groups = seq_str.groupby(seq_str, sort=False).indices
        for i, seq_id in enumerate(unique_seqs):
            pos = groups.get(str(seq_id))
            if pos is None or len(pos) == 0:
                agg[i] = 1.0 / max(1, n_classes)
                continue
            sub = window_proba[pos]
            if self.sequence_aggregation == "last_window":
                agg[i] = sub[-1]
            elif self.sequence_aggregation == "majority_vote":
                votes = np.bincount(sub.argmax(axis=1), minlength=n_classes).astype(np.float32)
                agg[i] = (votes + 1e-3 * sub.mean(axis=0)) / (votes.sum() + 1e-3)
            else:
                agg[i] = sub.mean(axis=0)
        return unique_seqs, agg

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        seq_col = self.extractor_.sequence_col
        seq_order = X[seq_col].astype(str).unique()
        chunks = self.extractor_.transform_chunks(X)
        win_proba = self.predict_window_proba(chunks)
        _, seq_proba = self.aggregate_window_proba(win_proba, chunks["sequence_ids"], seq_order=seq_order)
        return seq_proba

    def predict(self, X: pd.DataFrame) -> pd.Series:
        seq_col = self.extractor_.sequence_col
        seq_order = pd.Index(X[seq_col].astype(str).unique(), name=seq_col)
        proba = self.predict_proba(X)
        labels = self.le_.inverse_transform(proba.argmax(axis=1))
        return pd.Series(labels, index=seq_order, name=self.primary_target)

    def score(self, X: pd.DataFrame, y: Any, sample_weight=None) -> float:
        if getattr(self, "fit_failed_", False):
            return float(self.invalid_candidate_score)
        try:
            preds = self.predict(X)
            labels, _ = self._extract_sequence_labels(X, y)
            labels = labels.reindex(preds.index)
            if self.primary_target == "bfrb":
                return float(competition_score(labels, preds)["competition_score"])
            return float(f1_score(labels, preds, average="macro", zero_division=0))
        except Exception as exc:
            if self.invalid_candidate_policy == "raise":
                raise
            warnings.warn(f"Candidate scoring failed: {exc}", RuntimeWarning)
            return float(self.invalid_candidate_score)

    # -- ensemble bundle save / load (weights.pt + config.json + oof/holdout CSV + manifest.json) --
    @staticmethod
    def _serialize_proba_frame(
        proba: np.ndarray,
        classes: Sequence[str],
        sequence_ids: Sequence[str],
        y_true: Optional[Sequence[Any]] = None,
    ) -> pd.DataFrame:
        data: Dict[str, Any] = {SEQ_COL: [str(s) for s in sequence_ids]}
        if y_true is not None:
            data["y_true"] = [str(v) for v in y_true]
        for j, cls_name in enumerate(classes):
            data[f"proba::{cls_name}"] = np.asarray(proba[:, j], dtype=np.float64)
        return pd.DataFrame(data)

    @staticmethod
    def _extract_proba_matrix(df: pd.DataFrame) -> Tuple[pd.Index, List[str], np.ndarray, Optional[pd.Series]]:
        proba_cols = [c for c in df.columns if c.startswith("proba::")]
        classes = [c[len("proba::"):] for c in proba_cols]
        seq_ids = pd.Index(df[SEQ_COL].astype(str), name=SEQ_COL)
        mat = df[proba_cols].to_numpy(dtype=np.float32) if proba_cols else np.zeros((len(df), 0), dtype=np.float32)
        y_true = pd.Series(df["y_true"].astype(str).to_numpy(), index=seq_ids) if "y_true" in df.columns else None
        return seq_ids, classes, mat, y_true

    def save_bundle(
        self,
        bundle_dir: Any,
        *,
        oof_proba: Optional[np.ndarray] = None,
        oof_sequence_ids: Optional[Sequence[str]] = None,
        oof_y: Optional[Sequence[Any]] = None,
        holdout_proba: Optional[np.ndarray] = None,
        holdout_sequence_ids: Optional[Sequence[str]] = None,
        holdout_y: Optional[Sequence[Any]] = None,
        cv_score: Optional[float] = None,
        holdout_score: Optional[float] = None,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Persist weights, config, scaler state, OOF/holdout probabilities, and manifest for ensembling."""
        if getattr(self, "fit_failed_", False) or not hasattr(self, "model_"):
            raise RuntimeError("Cannot save bundle from an unfitted or failed estimator.")
        b_dir = Path(bundle_dir)
        b_dir.mkdir(parents=True, exist_ok=True)

        classes = [str(c) for c in self.classes_]
        branch_specs = {str(k): [int(v[0]), int(v[1])] for k, v in self.branch_specs_.items()}

        weights_payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.model_.state_dict().items()},
            "branch_specs": {str(k): (int(v[0]), int(v[1])) for k, v in self.branch_specs_.items()},
            "static_dim": int(self.static_dim_),
            "classes": classes,
        }
        weights_path = b_dir / "weights.pt"
        torch.save(weights_payload, weights_path)

        raw_params = self.get_params(deep=True)
        leaf_params = {
            k: v for k, v in raw_params.items()
            if k not in {"extractor", "augmentor", "extractor__signal_descriptors"}
        }
        ext = self.extractor_
        extractor_state = {
            "scalers": {k: [np.asarray(m).tolist(), np.asarray(s).tolist()] for k, (m, s) in ext.scalers_.items()},
            "static_scaler": [np.asarray(ext.static_scaler_[0]).tolist(), np.asarray(ext.static_scaler_[1]).tolist()],
            "static_names": list(ext.static_names_),
            "descriptor_feature_names": list(ext.descriptor_feature_names_),
            "channel_names": {k: list(v) for k, v in getattr(ext, "channel_names_", {}).items()},
            "rates": {k: float(v) for k, v in getattr(ext, "rates_", {}).items()},
        }
        config_payload = {
            "bundle_format": "multibranch_bundle_v1",
            "estimator_params": leaf_params,
            "branch_specs": branch_specs,
            "static_dim": int(self.static_dim_),
            "classes": classes,
            "primary_target": str(self.primary_target),
            "modalities": str(ext.modalities),
            "extractor_state": extractor_state,
        }
        config_path = b_dir / "config.json"
        config_path.write_text(json.dumps(config_payload, indent=2, default=str), encoding="utf-8")

        files_written: Dict[str, str] = {
            "weights": weights_path.name,
            "config": config_path.name,
        }
        if oof_proba is not None and oof_sequence_ids is not None:
            oof_df = self._serialize_proba_frame(oof_proba, classes, oof_sequence_ids, oof_y)
            oof_path = b_dir / "oof_proba.csv"
            oof_df.to_csv(oof_path, index=False)
            files_written["oof_proba"] = oof_path.name
        if holdout_proba is not None and holdout_sequence_ids is not None:
            ho_df = self._serialize_proba_frame(holdout_proba, classes, holdout_sequence_ids, holdout_y)
            ho_path = b_dir / "holdout_proba.csv"
            ho_df.to_csv(ho_path, index=False)
            files_written["holdout_proba"] = ho_path.name

        manifest_payload: Dict[str, Any] = {
            "bundle_format": "multibranch_bundle_v1",
            "bundle_dir": str(b_dir),
            "arch": str(self.arch),
            "imu_arch": self.imu_arch,
            "thm_arch": self.thm_arch,
            "tof_arch": self.tof_arch,
            "fusion_type": str(self.fusion_type),
            "modalities": str(ext.modalities),
            "classes": classes,
            "primary_target": str(self.primary_target),
            "cv_score": float(cv_score) if cv_score is not None and np.isfinite(cv_score) else None,
            "holdout_score": float(holdout_score) if holdout_score is not None and np.isfinite(holdout_score) else None,
            "pretraining_mode": str(self.pretraining_mode),
            "pretraining_epochs": int(self.pretraining_epochs),
            "files": files_written,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if extra_meta:
            manifest_payload["extra"] = dict(extra_meta)
        manifest_path = b_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, default=str), encoding="utf-8")
        return b_dir

    @classmethod
    def load_bundle(cls, bundle_dir: Any, device: str = "auto") -> "MultiBranchTSAIClassifier":
        """Restore a trained ``MultiBranchTSAIClassifier`` from ``weights.pt`` + ``config.json``."""
        b_dir = Path(bundle_dir)
        cfg = json.loads((b_dir / "config.json").read_text(encoding="utf-8"))
        try:
            payload = torch.load(b_dir / "weights.pt", map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(b_dir / "weights.pt", map_location="cpu")

        est = cls(
            extractor=MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions()),
            augmentor=TSAugmentor(),
        )
        valid_keys = set(est.get_params(deep=True))
        restored_params: Dict[str, Any] = {}
        tuple_keys = {"lag_diff_scales", "window_seconds_list", "tof_invalid_sentinels",
                      "tsfresh_fft_bands", "crop_frac_range"}
        for k, v in cfg.get("estimator_params", {}).items():
            if k not in valid_keys:
                continue
            leaf = k.split("__")[-1]
            if leaf in tuple_keys and isinstance(v, list):
                v = tuple(tuple(x) if isinstance(x, list) else x for x in v)
            restored_params[k] = v
        restored_params["device"] = device
        est.set_params(**restored_params)
        est.device_ = est._resolve_device()
        est.extractor_, est.augmentor_ = est._build_subcomponents()

        ext_state = cfg["extractor_state"]
        est.extractor_.scalers_ = {
            k: (np.asarray(pair[0], dtype=np.float32), np.asarray(pair[1], dtype=np.float32))
            for k, pair in ext_state["scalers"].items()
        }
        ss0, ss1 = ext_state["static_scaler"]
        est.extractor_.static_scaler_ = (np.asarray(ss0, dtype=np.float32), np.asarray(ss1, dtype=np.float32))
        est.extractor_.static_names_ = list(ext_state["static_names"])
        est.extractor_.descriptor_feature_names_ = list(ext_state["descriptor_feature_names"])
        est.extractor_.channel_names_ = {k: list(v) for k, v in ext_state.get("channel_names", {}).items()}
        est.extractor_.rates_ = {k: float(v) for k, v in ext_state.get("rates", {}).items()}

        classes = [str(c) for c in cfg["classes"]]
        est.le_ = LabelEncoder()
        est.le_.classes_ = np.asarray(classes, dtype=object)
        est.classes_ = est.le_.classes_
        est.descriptor_feature_names_ = list(est.extractor_.descriptor_feature_names_)
        est.static_feature_names_ = list(est.extractor_.static_names_)

        branch_specs = {str(k): (int(v[0]), int(v[1])) for k, v in cfg["branch_specs"].items()}
        static_dim = int(cfg["static_dim"])
        est.branch_specs_ = branch_specs
        est.static_dim_ = static_dim
        for head_name in ("gesture", "orientation", "phase"):
            weight_key = f"aux_{head_name}_head.weight"
            setattr(est, f"aux_{head_name}_classes_",
                    int(payload["state_dict"][weight_key].shape[0]) if weight_key in payload["state_dict"] else 0)
        est.model_ = est._build_net(branch_specs, static_dim, len(classes))
        est.model_.load_state_dict({k: v.to(est.device_) for k, v in payload["state_dict"].items()}, strict=True)
        est.model_.eval()
        est.fit_failed_ = False
        est.fit_error_ = None
        return est


def routed_sensor_ensemble_proba(all_sensor_proba, imu_only_proba, sensor_present, all_sensor_weight):
    """Geometric logit blend; sequences without thm/tof use IMU-only probabilities."""
    all_sensor_proba = np.asarray(all_sensor_proba, dtype=np.float64)
    imu_only_proba = np.asarray(imu_only_proba, dtype=np.float64)
    sensor_present = np.asarray(sensor_present, dtype=bool).reshape(-1)
    if all_sensor_proba.shape != imu_only_proba.shape:
        raise ValueError("all-sensor and IMU-only probability shapes differ")
    if len(sensor_present) != len(all_sensor_proba):
        raise ValueError("sensor_present length differs from probabilities")
    weight = float(np.clip(all_sensor_weight, 0.0, 1.0))
    blended_logits = (
        weight * np.log(np.clip(all_sensor_proba, 1e-12, 1.0))
        + (1.0 - weight) * np.log(np.clip(imu_only_proba, 1e-12, 1.0))
    )
    blended_logits = blended_logits - blended_logits.max(axis=1, keepdims=True)
    blended = np.exp(blended_logits)
    blended = blended / blended.sum(axis=1, keepdims=True)
    routed = np.where(sensor_present[:, None], blended, imu_only_proba)
    routed = routed / routed.sum(axis=1, keepdims=True)
    return routed.astype(np.float32)


class RoutedSensorEnsemblePredictor:
    """CMI gateway callable routing IMU-only sequences to the IMU twin."""

    def __init__(self, all_sensor_classifier, imu_only_classifier, all_sensor_weight):
        self.all_sensor_classifier = all_sensor_classifier
        self.imu_only_classifier = imu_only_classifier
        self.all_sensor_weight = float(all_sensor_weight)
        self.classes_ = np.asarray(all_sensor_classifier.classes_, dtype=object)
        imu_classes = np.asarray(imu_only_classifier.classes_, dtype=object)
        if list(self.classes_) != list(imu_classes):
            raise ValueError("all-sensor and IMU-only classes do not align")
        self.predicted_count = 0
        self.__name__ = "predict"

    def __call__(self, sequence_df, demo_df=None):
        sequence_frame = sequence_df.to_pandas() if hasattr(sequence_df, "to_pandas") else sequence_df.copy()
        sequence_frame = sequence_frame.copy()
        if demo_df is not None:
            demo_frame = demo_df.to_pandas() if hasattr(demo_df, "to_pandas") else demo_df.copy()
            if "subject" in sequence_frame.columns and "subject" in demo_frame.columns:
                sequence_frame = sequence_frame.merge(
                    demo_frame, on="subject", how="left", suffixes=("", "_demo")
                )
        if "sequence_id" not in sequence_frame.columns:
            sequence_frame["sequence_id"] = "test_seq"
        if "sequence_counter" not in sequence_frame.columns:
            sequence_frame["sequence_counter"] = range(len(sequence_frame))
        default_columns = [
            ("subject", "test_subject"), ("gesture", "non_bfrb"),
            ("orientation", "Unknown"), ("sequence_type", "Non-Target"),
            ("is_target", 0), ("bfrb", "non_bfrb"),
            ("gesture_position", "Unknown"), ("gesture_action", "non_bfrb"),
        ]
        for column_name, default_value in default_columns:
            if column_name not in sequence_frame.columns:
                sequence_frame[column_name] = default_value
        sensor_columns = [
            column_name for column_name in sequence_frame.columns
            if column_name.startswith(("thm_", "tof_"))
        ]
        sensor_present = bool(
            sensor_columns and sequence_frame[sensor_columns].notna().to_numpy().any()
        )
        try:
            imu_only_proba = self.imu_only_classifier.predict_proba(sequence_frame)
            if sensor_present:
                all_sensor_proba = self.all_sensor_classifier.predict_proba(sequence_frame)
                routed_proba = routed_sensor_ensemble_proba(
                    all_sensor_proba, imu_only_proba, [True], self.all_sensor_weight
                )
            else:
                routed_proba = imu_only_proba
            prediction = str(self.classes_[int(np.argmax(routed_proba[0]))])
        except Exception as exception:
            print("predict fallback:", repr(exception), flush=True)
            prediction = "non_bfrb"
        self.predicted_count += 1
        if self.predicted_count % 200 == 0:
            print("predicted", self.predicted_count, flush=True)
        return "Text on phone" if prediction == "non_bfrb" else prediction


class WeightedRoutedEnsemblePredictor(RoutedSensorEnsemblePredictor):
    """Geometric blend of weighted all-sensor members plus IMU routing."""

    def __init__(self, all_sensor_classifiers, all_sensor_weights, imu_only_classifier, all_sensor_weight):
        super().__init__(all_sensor_classifiers[0], imu_only_classifier, all_sensor_weight)
        self.all_sensor_classifiers = list(all_sensor_classifiers)
        weights = np.asarray(all_sensor_weights, dtype=float)
        self.all_sensor_weights = weights / weights.sum()

    def __call__(self, sequence_df, demo_df=None):
        # Reuse frame preparation by temporarily swapping in a combined proxy:
        # simplest correct route: compute each member on prepared frame via parent logic duplicated minimally.
        sequence_frame = sequence_df.to_pandas() if hasattr(sequence_df, "to_pandas") else sequence_df.copy()
        sequence_frame = sequence_frame.copy()
        if demo_df is not None:
            demo_frame = demo_df.to_pandas() if hasattr(demo_df, "to_pandas") else demo_df.copy()
            if "subject" in sequence_frame.columns and "subject" in demo_frame.columns:
                sequence_frame = sequence_frame.merge(demo_frame, on="subject", how="left", suffixes=("", "_demo"))
        if "sequence_id" not in sequence_frame.columns:
            sequence_frame["sequence_id"] = "test_seq"
        if "sequence_counter" not in sequence_frame.columns:
            sequence_frame["sequence_counter"] = range(len(sequence_frame))
        for column_name, default_value in [("subject","test_subject"),("gesture","non_bfrb"),("orientation","Unknown"),("sequence_type","Non-Target"),("is_target",0),("bfrb","non_bfrb"),("gesture_position","Unknown"),("gesture_action","non_bfrb")]:
            if column_name not in sequence_frame.columns:
                sequence_frame[column_name] = default_value
        sensor_columns = [c for c in sequence_frame.columns if c.startswith(("thm_","tof_"))]
        sensor_present = bool(sensor_columns and sequence_frame[sensor_columns].notna().to_numpy().any())
        try:
            imu_proba = self.imu_only_classifier.predict_proba(sequence_frame)
            if sensor_present:
                logs = None
                for classifier, weight in zip(self.all_sensor_classifiers, self.all_sensor_weights):
                    proba = classifier.predict_proba(sequence_frame)
                    term = weight * np.log(np.clip(proba, 1e-12, 1.0))
                    logs = term if logs is None else logs + term
                all_proba = np.exp(logs - logs.max(axis=1, keepdims=True))
                all_proba = all_proba / all_proba.sum(axis=1, keepdims=True)
                routed = routed_sensor_ensemble_proba(all_proba, imu_proba, [True], self.all_sensor_weight)
            else:
                routed = imu_proba
            prediction = str(self.classes_[int(np.argmax(routed[0]))])
        except Exception as exception:
            print("predict fallback:", repr(exception), flush=True)
            prediction = "non_bfrb"
        self.predicted_count += 1
        if self.predicted_count % 200 == 0:
            print("predicted", self.predicted_count, flush=True)
        return "Text on phone" if prediction == "non_bfrb" else prediction


def _concat_chunk_dicts(dicts: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if len(dicts) == 1:
        return dict(dicts[0])
    first = dicts[0]
    out = dict(first)
    out["branches"] = {
        k: np.concatenate([d["branches"][k] for d in dicts], axis=0)
        for k in first["branches"]
    }
    out["masks"] = {
        k: np.concatenate([d["masks"][k] for d in dicts], axis=0)
        for k in first["masks"]
    }
    for key in ("present", "static", "sequence_ids", "window_index", "obs_axes", "q_obs", "row_present",
                "window_starts_s", "sequence_durations_s", "thm_seq_baseline"):
        if key in first:
            out[key] = np.concatenate([d[key] for d in dicts], axis=0)
    for key in ("obs_thm", "obs_tof"):
        if key in first:
            out[key] = np.concatenate([d[key] for d in dicts], axis=0)
    return out


# Alias for backward compatibility
AdvancedMultiBranchSequenceClassifier = MultiBranchTSAIClassifier


# ---------------------------------------------------------------------------
# 6b. Multi-Model & Hierarchical Ensemble (2..5+ models, saved bundles or E2E)
# ---------------------------------------------------------------------------

ENSEMBLE_MODES = ("soft_vote", "stacking", "hierarchical", "logit_blend", "modality_routed_logit_blend")
POSTPROCESS_MODES = ("none", "hungarian_subject", "hungarian_composite")
ENSEMBLE_WEIGHT_MODES = ("equal", "oof_opt", "fixed")

DEFAULT_ENSEMBLE_MODEL_SPECS: Tuple[Dict[str, Any], ...] = (
    {"name": "multimodal_inception", "arch": "InceptionTimePlus", "extractor__modalities": "all", "fusion_type": "attention"},
    {"name": "imu_specialist_conv", "arch": "Conv1d", "extractor__modalities": "imu", "fusion_type": "concat"},
    {"name": "multimodal_resnet", "arch": "ResNetPlus", "extractor__modalities": "all", "fusion_type": "gated"},
    {"name": "imu_specialist_resnet", "arch": "ResNetPlus", "extractor__modalities": "imu", "fusion_type": "concat"},
    {"name": "multimodal_fcn", "arch": "FCNPlus", "extractor__modalities": "all", "fusion_type": "attention"},
)


class MultiBranchEnsemble(BaseSequenceClassifier):
    """Scalable 2-to-5+ model ensemble supporting end-to-end training or saved bundles.

    Supports three blending regimes selectable via ``ensemble_mode``:

    * ``'soft_vote'``: Normalized weighted average over member probability distributions.
    * ``'stacking'``: Out-of-fold ``LogisticRegression`` meta-learner over member class
      probabilities and sequence modality availability (THM/ToF presence).
    * ``'hierarchical'``: Competition-aware two-stage routing — Stage 1 blends ``P(bfrb)``
      across members with optional IMU-specialist boost when THM/ToF are absent and tunes
      ``binary_threshold`` on OOF predictions; Stage 2 predicts the highest-scoring BFRB
      gesture when Stage 1 fires above threshold, otherwise ``'non_bfrb'``.
    """

    def __init__(
        self,
        bundle_dirs: Optional[Any] = None,
        estimators: Optional[Any] = None,
        model_specs: Optional[Any] = None,
        base_estimator_params: Optional[Mapping[str, Any]] = None,
        n_models: int = 3,
        use_saved_bundles: bool = False,
        ensemble_mode: str = "hierarchical",
        postprocess_mode: str = "none",
        model_weights_mode: str = "oof_opt",
        model_weights: Optional[Any] = None,
        binary_threshold: Any = "auto",
        imu_specialist_boost: float = 0.25,
        meta_C: float = 1.0,
        cv_splits: int = 3,
        base_epochs: Optional[int] = None,
        base_batch_size: Optional[int] = None,
        sequence_col: str = SEQ_COL,
        primary_target: str = "bfrb",
        validation_group_column: Optional[str] = "subject",
        invalid_candidate_policy: str = "penalize",
        invalid_candidate_score: float = -1.0,
        verbose: int = 0,
        random_state: int = 42,
        device: str = "auto",
    ):
        self.bundle_dirs = bundle_dirs
        self.estimators = estimators
        self.model_specs = model_specs
        self.base_estimator_params = base_estimator_params
        self.n_models = n_models
        self.use_saved_bundles = use_saved_bundles
        self.ensemble_mode = ensemble_mode
        self.postprocess_mode = postprocess_mode
        self.model_weights_mode = model_weights_mode
        self.model_weights = model_weights
        self.binary_threshold = binary_threshold
        self.imu_specialist_boost = imu_specialist_boost
        self.meta_C = meta_C
        self.cv_splits = cv_splits
        self.base_epochs = base_epochs
        self.base_batch_size = base_batch_size
        self.sequence_col = sequence_col
        self.primary_target = primary_target
        self.validation_group_column = validation_group_column
        self.invalid_candidate_policy = invalid_candidate_policy
        self.invalid_candidate_score = invalid_candidate_score
        self.verbose = verbose
        self.random_state = random_state
        self.device = device

    def set_params(self, **params):
        cleaned = {}
        for k, v in params.items():
            if k in {"bundle_dirs", "model_specs", "model_weights", "base_estimator_params"} and isinstance(v, str):
                if v.startswith(("[", "{", "(")):
                    v = _structured(v)
                elif "|" in v:
                    parts = [p.strip() for p in v.split("|") if p.strip()]
                    v = [float(p) for p in parts] if k == "model_weights" else parts
            cleaned[k] = v
        return super().set_params(**cleaned)

    def validate(self):
        if str(self.ensemble_mode) not in ENSEMBLE_MODES:
            raise InvalidParams(f"ensemble_mode must be one of {ENSEMBLE_MODES}, got {self.ensemble_mode!r}")
        if str(self.postprocess_mode) not in POSTPROCESS_MODES:
            raise InvalidParams(f"postprocess_mode must be one of {POSTPROCESS_MODES}, got {self.postprocess_mode!r}")
        if str(self.model_weights_mode) not in ENSEMBLE_WEIGHT_MODES:
            raise InvalidParams(f"model_weights_mode must be one of {ENSEMBLE_WEIGHT_MODES}")
        if int(self.n_models) < 2:
            raise InvalidParams("n_models must be >= 2 for ensembling")
        if int(self.cv_splits) < 2 and not bool(self.use_saved_bundles):
            raise InvalidParams("cv_splits must be >= 2 for end-to-end OOF blending")
        if float(self.imu_specialist_boost) < 0.0:
            raise InvalidParams("imu_specialist_boost must be >= 0.0")
        if float(self.meta_C) <= 0.0:
            raise InvalidParams("meta_C must be > 0.0")
        if isinstance(self.binary_threshold, str):
            if self.binary_threshold != "auto":
                try:
                    t = float(self.binary_threshold)
                except ValueError as exc:
                    raise InvalidParams("binary_threshold must be 'auto' or in (0, 1)") from exc
                if not 0.0 < t < 1.0:
                    raise InvalidParams("binary_threshold must be in (0, 1)")
        elif self.binary_threshold is not None:
            t = float(self.binary_threshold)
            if not 0.0 < t < 1.0:
                raise InvalidParams("binary_threshold must be in (0, 1)")
        return self

    def _sequence_modality_flags(self, X: pd.DataFrame, seq_order: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        thm_cols = [c for c in THM_COLUMNS if c in X.columns]
        tof_cols = [c for c in TOF_COLUMNS if c in X.columns]
        groups = X.groupby(X[self.sequence_col].astype(str), sort=False).indices
        has_thm = np.zeros(len(seq_order), dtype=bool)
        has_tof = np.zeros(len(seq_order), dtype=bool)
        thm_row_ok = X[thm_cols].notna().any(axis=1).to_numpy() if thm_cols else np.zeros(len(X), dtype=bool)
        tof_row_ok = X[tof_cols].notna().any(axis=1).to_numpy() if tof_cols else np.zeros(len(X), dtype=bool)
        for i, sid in enumerate(seq_order):
            pos = groups.get(str(sid))
            if pos is not None and len(pos):
                has_thm[i] = bool(thm_row_ok[pos].any())
                has_tof[i] = bool(tof_row_ok[pos].any())
        return has_thm, has_tof

    @staticmethod
    def _align_proba(proba: np.ndarray, src_classes: Sequence[str], target_classes: Sequence[str]) -> np.ndarray:
        out = np.zeros((proba.shape[0], len(target_classes)), dtype=np.float64)
        idx_map = {str(c): j for j, c in enumerate(target_classes)}
        for j_src, cls_name in enumerate(src_classes):
            j_dst = idx_map.get(str(cls_name))
            if j_dst is not None:
                out[:, j_dst] = proba[:, j_src]
        row_sum = out.sum(axis=1, keepdims=True)
        out = np.where(row_sum > 0, out / np.maximum(row_sum, 1e-12), 1.0 / max(1, len(target_classes)))
        return out

    @staticmethod
    def _build_default_member(
        spec: Mapping[str, Any],
        base_params: Optional[Mapping[str, Any]],
        *,
        base_epochs: Optional[int],
        base_batch_size: Optional[int],
        primary_target: str,
        random_state: int,
        device: str,
        verbose: int,
    ) -> MultiBranchTSAIClassifier:
        est = MultiBranchTSAIClassifier(
            extractor=MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions()),
            augmentor=TSAugmentor(),
        )
        merged: Dict[str, Any] = {}
        if base_params:
            merged.update({k: v for k, v in base_params.items() if k not in {"name"}})
        for k, v in spec.items():
            if k == "name":
                continue
            merged[k] = v
        merged["primary_target"] = primary_target
        merged["random_state"] = int(random_state)
        merged["device"] = device
        merged.setdefault("validation_split", 0.0)
        if verbose <= 0:
            merged.setdefault("verbose", 0)
        if base_epochs is not None:
            merged["epochs"] = int(base_epochs)
        if base_batch_size is not None:
            merged["batch_size"] = int(base_batch_size)
        valid_keys = set(est.get_params(deep=True))
        filtered = {k: v for k, v in merged.items() if k in valid_keys}
        est.set_params(**filtered)
        return est

    def _resolve_members(self) -> Tuple[List[Any], List[str], List[bool]]:
        n = int(self.n_models)
        if bool(self.use_saved_bundles):
            if not self.bundle_dirs:
                raise InvalidParams("bundle_dirs must be provided when use_saved_bundles=True")
            dirs = list(_structured(self.bundle_dirs))[:n]
            if len(dirs) < 2:
                raise InvalidParams("At least 2 bundle_dirs are required for ensembling")
            members, names, is_imu = [], [], []
            for i, d in enumerate(dirs):
                m = MultiBranchTSAIClassifier.load_bundle(d, device=self.device)
                members.append(m)
                names.append(f"bundle_{i+1}_{Path(d).name}")
                is_imu.append(getattr(m.extractor_, "modalities", "all") == "imu")
            return members, names, is_imu

        if self.estimators is not None:
            raw_ests = list(self.estimators)
            if len(raw_ests) < n:
                raise InvalidParams(f"Expected at least n_models={n} estimators, got {len(raw_ests)}")
            members, names, is_imu = [], [], []
            for i in range(n):
                est = clone(raw_ests[i])
                step = est.named_steps["estimator"] if hasattr(est, "named_steps") else est
                names.append(f"est_{i+1}_{type(step).__name__}")
                ext = getattr(step, "extractor", None)
                is_imu.append(getattr(ext, "modalities", "all") == "imu")
                members.append(est)
            return members, names, is_imu

        raw_specs = list(_structured(self.model_specs)) if self.model_specs is not None else list(DEFAULT_ENSEMBLE_MODEL_SPECS)
        members, names, is_imu = [], [], []
        for i in range(n):
            spec = dict(raw_specs[i % len(raw_specs)])
            name = spec.get("name") or f"model_{i+1}_{spec.get('arch', 'InceptionTimePlus')}"
            if i >= len(raw_specs):
                name = f"{name}_seed{i+1}"
            m = self._build_default_member(
                spec,
                self.base_estimator_params,
                base_epochs=self.base_epochs,
                base_batch_size=self.base_batch_size,
                primary_target=self.primary_target,
                random_state=int(self.random_state or 42) + i,
                device=self.device,
                verbose=int(self.verbose),
            )
            members.append(m)
            names.append(str(name))
            is_imu.append(getattr(m.extractor, "modalities", "all") == "imu")
        return members, names, is_imu

    def _effective_row_weights(self, has_thm: np.ndarray, has_tof: np.ndarray) -> np.ndarray:
        k = len(self.members_)
        base_w = np.asarray(self.model_weights_, dtype=np.float64)[None, :]
        w = np.repeat(base_w, len(has_thm), axis=0)
        imu_only_seq = ~(has_thm | has_tof)
        boost = float(self.imu_specialist_boost)
        if boost > 0 and imu_only_seq.any():
            for idx_m, flag in enumerate(self.is_imu_specialist_):
                if flag:
                    w[imu_only_seq, idx_m] *= (1.0 + boost)
        w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        return w / w_sum

    def _optimize_weights(
        self, oof_list: List[np.ndarray], y_idx: np.ndarray,
        has_thm: np.ndarray, has_tof: np.ndarray,
    ) -> np.ndarray:
        k = len(oof_list)
        if str(self.model_weights_mode) == "fixed" and self.model_weights is not None:
            raw = np.asarray(list(_structured(self.model_weights))[:k], dtype=np.float64)
            if len(raw) == k and raw.sum() > 0:
                return raw / raw.sum()
        if str(self.model_weights_mode) == "equal":
            return np.full(k, 1.0 / k, dtype=np.float64)

        from scipy.optimize import minimize

        def _nll(w_vec: np.ndarray) -> float:
            w_norm = w_vec / max(w_vec.sum(), 1e-12)
            blend = np.zeros_like(oof_list[0], dtype=np.float64)
            for j, mat in enumerate(oof_list):
                blend += w_norm[j] * mat
            p_true = np.clip(blend[np.arange(len(y_idx)), y_idx], 1e-7, 1.0)
            return float(-np.mean(np.log(p_true)))

        init = np.full(k, 1.0 / k, dtype=np.float64)
        res = minimize(
            _nll,
            init,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=({"type": "eq", "fun": self._weights_sum_to_one},),
        )
        w_opt = np.clip(res.x if res.success else init, 0.0, 1.0)
        if w_opt.sum() <= 0:
            return init
        return w_opt / w_opt.sum()

    @staticmethod
    def _weights_sum_to_one(weights: np.ndarray) -> float:
        return float(np.sum(weights) - 1.0)

    def _tune_binary_threshold(
        self, proba: np.ndarray, y_true_str: pd.Series, classes: Sequence[str],
    ) -> float:
        if self.binary_threshold not in {None, "auto"}:
            return float(self.binary_threshold)
        if "non_bfrb" not in set(classes):
            return 0.5
        non_idx = list(classes).index("non_bfrb")
        p_bfrb = 1.0 - proba[:, non_idx]
        target_mask = np.ones(len(classes), dtype=bool)
        target_mask[non_idx] = False
        best_thr = 0.5
        best_score = -1.0
        for thr in np.linspace(0.15, 0.85, 29):
            preds = []
            for i in range(len(p_bfrb)):
                if p_bfrb[i] < thr:
                    preds.append("non_bfrb")
                else:
                    sub = np.where(target_mask, proba[i], -1.0)
                    preds.append(str(classes[int(np.argmax(sub))]))
            sc = competition_score(y_true_str, pd.Series(preds, index=y_true_str.index))["competition_score"]
            if sc > best_score:
                best_score = sc
                best_thr = float(thr)
        return best_thr

    def _combine_member_probas(
        self,
        member_probas: List[np.ndarray],
        has_thm: np.ndarray,
        has_tof: np.ndarray,
    ) -> np.ndarray:
        row_w = self._effective_row_weights(has_thm, has_tof)  # (N, K)
        blended = np.zeros_like(member_probas[0], dtype=np.float64)
        for j, mat in enumerate(member_probas):
            blended += row_w[:, j:j + 1] * mat

        mode = str(self.ensemble_mode)
        if mode in {"logit_blend", "modality_routed_logit_blend"}:
            from scipy.special import softmax as _sp_softmax
            eff_w = row_w.copy()
            if mode == "modality_routed_logit_blend" and any(self.is_imu_specialist_):
                imu_only_rows = (~has_thm) & (~has_tof)
                if imu_only_rows.any():
                    imu_mask = np.asarray(self.is_imu_specialist_, dtype=np.float64)[None, :]
                    routed = eff_w[imu_only_rows] * imu_mask
                    r_sum = routed.sum(axis=1, keepdims=True)
                    eff_w[imu_only_rows] = np.where(r_sum > 1e-12, routed / np.maximum(r_sum, 1e-12), eff_w[imu_only_rows])
            logits = np.zeros_like(member_probas[0], dtype=np.float64)
            for j, mat in enumerate(member_probas):
                logits += eff_w[:, j:j + 1] * np.log(np.clip(mat, 1e-7, 1.0))
            return _sp_softmax(logits, axis=1).astype(np.float32)

        if mode == "stacking" and getattr(self, "meta_clf_", None) is not None:
            feats = np.hstack(member_probas + [has_thm.astype(np.float64)[:, None], has_tof.astype(np.float64)[:, None]])
            meta_p = self.meta_clf_.predict_proba(feats)
            # Align LogisticRegression classes_ back to self.classes_
            return self._align_proba(meta_p, [str(c) for c in self.meta_clf_.classes_], self.classes_).astype(np.float32)

        if mode == "hierarchical" and "non_bfrb" in set(self.classes_):
            non_idx = list(self.classes_).index("non_bfrb")
            thr = float(self.binary_threshold_)
            p_bfrb = np.clip(1.0 - blended[:, non_idx], 0.0, 1.0)
            target_idx = [i for i in range(len(self.classes_)) if i != non_idx]
            out = blended.copy()
            # Recalibrate probability mass across non_bfrb vs target around tuned binary threshold
            for i in range(len(out)):
                if p_bfrb[i] < thr:
                    # Push probability below 0.5 for targets while keeping conditional ranking intact
                    non_mass = max(0.51, out[i, non_idx])
                    rem = max(1e-6, 1.0 - non_mass)
                    t_vals = out[i, target_idx]
                    t_sum = max(1e-12, float(t_vals.sum()))
                    out[i, non_idx] = non_mass
                    out[i, target_idx] = rem * (t_vals / t_sum)
                else:
                    # Ensure argmax falls on best target gesture when Stage 1 fires
                    t_vals = out[i, target_idx]
                    t_sum = max(1e-12, float(t_vals.sum()))
                    rem = min(out[i, non_idx], 0.49 * (1.0 - p_bfrb[i] + 1e-6))
                    out[i, non_idx] = rem
                    out[i, target_idx] = (1.0 - rem) * (t_vals / t_sum)
            return out.astype(np.float32)

        row_sum = np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
        return (blended / row_sum).astype(np.float32)

    def fit(self, X: pd.DataFrame, y: Any):
        self.fit_failed_ = False
        self.fit_error_ = None
        try:
            return self._fit_impl(X, y)
        except Exception as exc:
            if self.invalid_candidate_policy == "raise":
                raise
            self.fit_failed_ = True
            self.fit_error_ = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Ensemble candidate skipped: {self.fit_error_}", RuntimeWarning)
            return self

    def _fit_impl(self, X: pd.DataFrame, y: Any):
        self.validate()
        seq_order = pd.Index(X[self.sequence_col].astype(str).unique(), name=self.sequence_col)
        ref_helper = MultiBranchTSAIClassifier(
            extractor=MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions()),
            primary_target=self.primary_target,
            validation_group_column=self.validation_group_column,
        )
        seq_labels, seq_groups = ref_helper._extract_sequence_labels(X, y)
        seq_labels = seq_labels.reindex(seq_order)
        self.le_ = LabelEncoder().fit(seq_labels.to_numpy())
        self.classes_ = np.asarray([str(c) for c in self.le_.classes_], dtype=object)

        members, member_names, is_imu = self._resolve_members()
        self.members_ = members
        self.member_names_ = member_names
        self.is_imu_specialist_ = is_imu
        has_thm, has_tof = self._sequence_modality_flags(X, seq_order)
        oof_probas: List[np.ndarray] = []

        if bool(self.use_saved_bundles):
            dirs = list(_structured(self.bundle_dirs))[:len(members)]
            for b_dir, est in zip(dirs, members):
                oof_file = Path(b_dir) / "oof_proba.csv"
                loaded_oof = None
                if oof_file.exists():
                    s_ids, cls_s, mat, _ = MultiBranchTSAIClassifier._extract_proba_matrix(pd.read_csv(oof_file))
                    if set(seq_order).issubset(set(s_ids)):
                        df_m = pd.DataFrame(mat, index=s_ids)
                        aligned_m = df_m.reindex(seq_order).to_numpy(dtype=np.float64)
                        loaded_oof = self._align_proba(aligned_m, cls_s, self.classes_)
                if loaded_oof is None:
                    raw_p = est.predict_proba(X)
                    loaded_oof = self._align_proba(raw_p, [str(c) for c in est.classes_], self.classes_)
                oof_probas.append(loaded_oof)
        else:
            # Generate true out-of-fold probabilities across members
            n_seq = len(seq_order)
            n_splits = min(int(self.cv_splits), max(2, n_seq))
            if seq_groups is not None and seq_groups.nunique() >= n_splits:
                splitter = GroupKFold(n_splits=n_splits)
                split_iter = list(splitter.split(seq_order, seq_labels, groups=seq_groups.reindex(seq_order)))
            else:
                from sklearn.model_selection import StratifiedKFold
                try:
                    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(self.random_state or 42))
                    split_iter = list(splitter.split(seq_order, seq_labels))
                except ValueError:
                    from sklearn.model_selection import KFold
                    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(self.random_state or 42))
                    split_iter = list(splitter.split(seq_order))

            seq_col_series = X[self.sequence_col].astype(str)
            oof_probas = [np.zeros((n_seq, len(self.classes_)), dtype=np.float64) for _ in members]
            for tr_idx, va_idx in split_iter:
                tr_seqs = set(seq_order[tr_idx].astype(str))
                va_seqs = seq_order[va_idx]
                X_tr_f = X.loc[seq_col_series.isin(tr_seqs)]
                X_va_f = X.loc[seq_col_series.isin(set(va_seqs.astype(str)))]
                y_tr_f = y.loc[X_tr_f.index] if isinstance(y, (pd.DataFrame, pd.Series)) and len(y) == len(X) else y
                for k_i, est in enumerate(members):
                    fold_est = clone(est)
                    fold_est.fit(X_tr_f, y_tr_f)
                    if getattr(fold_est, "fit_failed_", False):
                        raise RuntimeError(f"Ensemble member {member_names[k_i]} failed on OOF fold: {fold_est.fit_error_}")
                    p_va = fold_est.predict_proba(X_va_f)
                    # Align X_va_f unique sequence order back to va_idx
                    va_actual = pd.Index(X_va_f[self.sequence_col].astype(str).unique())
                    p_df = pd.DataFrame(
                        self._align_proba(p_va, [str(c) for c in fold_est.classes_], self.classes_),
                        index=va_actual,
                    )
                    oof_probas[k_i][va_idx] = p_df.reindex(va_seqs).to_numpy(dtype=np.float64)

            # Fit final members on full training data
            for k_i, est in enumerate(members):
                est.fit(X, y)
                if getattr(est, "fit_failed_", False):
                    raise RuntimeError(f"Final fit failed for member {member_names[k_i]}: {est.fit_error_}")

        self.oof_sequence_ids_ = seq_order
        self.oof_member_probas_ = oof_probas
        y_idx = self.le_.transform(seq_labels.to_numpy())
        self.model_weights_ = self._optimize_weights(oof_probas, y_idx, has_thm, has_tof)

        self.meta_clf_ = None
        if str(self.ensemble_mode) == "stacking":
            from sklearn.linear_model import LogisticRegression
            feats = np.hstack(oof_probas + [has_thm.astype(np.float64)[:, None], has_tof.astype(np.float64)[:, None]])
            self.meta_clf_ = LogisticRegression(C=float(self.meta_C), max_iter=1000, random_state=int(self.random_state or 42))
            self.meta_clf_.fit(feats, seq_labels.to_numpy())

        self.binary_threshold_ = 0.5
        pre_blend = self._combine_member_probas(oof_probas, has_thm, has_tof)
        if str(self.ensemble_mode) == "hierarchical":
            # Tune threshold on raw weighted blend (prior to step adjustment)
            row_w = self._effective_row_weights(has_thm, has_tof)
            raw_blend = sum(row_w[:, j:j + 1] * mat for j, mat in enumerate(oof_probas))
            self.binary_threshold_ = self._tune_binary_threshold(raw_blend, seq_labels, self.classes_)
            self.oof_proba_ = self._combine_member_probas(oof_probas, has_thm, has_tof)
        else:
            self.oof_proba_ = pre_blend

        self.oof_y_ = seq_labels.to_numpy()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if getattr(self, "fit_failed_", False) or not hasattr(self, "members_"):
            raise RuntimeError(f"Ensemble was not fitted: {getattr(self, 'fit_error_', 'unfitted')}")
        seq_order = pd.Index(X[self.sequence_col].astype(str).unique(), name=self.sequence_col)
        has_thm, has_tof = self._sequence_modality_flags(X, seq_order)
        member_probas = [
            self._align_proba(est.predict_proba(X), [str(c) for c in est.classes_], self.classes_)
            for est in self.members_
        ]
        return self._combine_member_probas(member_probas, has_thm, has_tof)

    def _apply_hungarian_postprocess(
        self, proba: np.ndarray, X: pd.DataFrame, seq_order: pd.Index,
    ) -> np.ndarray:
        """Enforce per-subject (or subject x orientation) non-repeating gesture assignments via Hungarian matching."""
        mode = str(self.postprocess_mode)
        if mode == "none" or len(proba) == 0:
            return proba.argmax(axis=1)
        from scipy.optimize import linear_sum_assignment
        preds = proba.argmax(axis=1).copy()
        grp_col = self.validation_group_column or "subject"
        if grp_col not in X.columns:
            return preds
        seq_str = X[self.sequence_col].astype(str)
        subj_map = X.groupby(seq_str, sort=False)[grp_col].first().reindex(seq_order).astype(str)
        if mode == "hungarian_composite" and "orientation" in X.columns:
            orient_map = X.groupby(seq_str, sort=False)["orientation"].first().reindex(seq_order).astype(str)
            group_keys = subj_map + "||" + orient_map
        else:
            group_keys = subj_map
        n_classes = proba.shape[1]
        for _, pos in pd.Series(group_keys.to_numpy()).groupby(group_keys.to_numpy(), sort=False).groups.items():
            idx = np.asarray(list(pos), dtype=int)
            if len(idx) < 2:
                continue
            sub_p = np.clip(proba[idx], 1e-9, 1.0)
            # Tile columns if a subject has more sequences than classes so linear_sum_assignment covers every row
            reps = int(math.ceil(len(idx) / max(1, n_classes)))
            cost = -np.log(np.tile(sub_p, (1, reps)))
            r_ind, c_ind = linear_sum_assignment(cost)
            preds[idx[r_ind]] = c_ind % n_classes
        return preds

    def predict(self, X: pd.DataFrame) -> pd.Series:
        seq_order = pd.Index(X[self.sequence_col].astype(str).unique(), name=self.sequence_col)
        proba = self.predict_proba(X)
        pred_idx = self._apply_hungarian_postprocess(proba, X, seq_order)
        labels = np.asarray(self.classes_)[pred_idx]
        return pd.Series(labels, index=seq_order, name=self.primary_target)

    def score(self, X: pd.DataFrame, y: Any, sample_weight=None) -> float:
        if getattr(self, "fit_failed_", False):
            return float(self.invalid_candidate_score)
        try:
            preds = self.predict(X)
            ref_helper = MultiBranchTSAIClassifier(
                extractor=MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions()),
                primary_target=self.primary_target,
                validation_group_column=self.validation_group_column,
            )
            labels, _ = ref_helper._extract_sequence_labels(X, y)
            labels = labels.reindex(preds.index)
            if self.primary_target == "bfrb":
                return float(competition_score(labels, preds)["competition_score"])
            return float(f1_score(labels, preds, average="macro", zero_division=0))
        except Exception as exc:
            if self.invalid_candidate_policy == "raise":
                raise
            warnings.warn(f"Ensemble scoring failed: {exc}", RuntimeWarning)
            return float(self.invalid_candidate_score)

    def summarize_members(self) -> pd.DataFrame:
        """Return a summary table of member weights, modalities, and OOF competition/macro-F1."""
        rows = []
        y_true = pd.Series(self.oof_y_, index=self.oof_sequence_ids_)
        for k_i, (name, w, is_imu, mat) in enumerate(zip(
            self.member_names_, self.model_weights_, self.is_imu_specialist_, self.oof_member_probas_
        )):
            preds = pd.Series(np.asarray(self.classes_)[mat.argmax(axis=1)], index=self.oof_sequence_ids_)
            sc = competition_score(y_true, preds) if self.primary_target == "bfrb" else {
                "competition_score": float(f1_score(y_true, preds, average="macro", zero_division=0)),
                "binary_f1": np.nan, "gesture_f1": np.nan,
            }
            rows.append({
                "slot": k_i + 1,
                "member": name,
                "imu_specialist": bool(is_imu),
                "weight": float(w),
                "oof_score": float(sc["competition_score"]),
                "oof_binary_f1": float(sc["binary_f1"]),
                "oof_gesture_f1": float(sc["gesture_f1"]),
            })
        ens_preds = pd.Series(np.asarray(self.classes_)[self.oof_proba_.argmax(axis=1)], index=self.oof_sequence_ids_)
        ens_sc = competition_score(y_true, ens_preds) if self.primary_target == "bfrb" else {
            "competition_score": float(f1_score(y_true, ens_preds, average="macro", zero_division=0)),
            "binary_f1": np.nan, "gesture_f1": np.nan,
        }
        rows.append({
            "slot": 0,
            "member": f"ENSEMBLE ({self.ensemble_mode})",
            "imu_specialist": False,
            "weight": 1.0,
            "oof_score": float(ens_sc["competition_score"]),
            "oof_binary_f1": float(ens_sc["binary_f1"]),
            "oof_gesture_f1": float(ens_sc["gesture_f1"]),
        })
        return pd.DataFrame(rows)

    def save_bundle(
        self,
        bundle_dir: Any,
        *,
        holdout_proba: Optional[np.ndarray] = None,
        holdout_sequence_ids: Optional[Sequence[str]] = None,
        holdout_y: Optional[Sequence[Any]] = None,
        cv_score: Optional[float] = None,
        holdout_score: Optional[float] = None,
        **kwargs,
    ) -> Path:
        """Persist ensemble config, member bundles, OOF/holdout probabilities, and manifest."""
        b_dir = Path(bundle_dir)
        b_dir.mkdir(parents=True, exist_ok=True)
        classes = [str(c) for c in self.classes_]
        member_dirs: List[str] = []
        if not bool(self.use_saved_bundles):
            for k_i, est in enumerate(self.members_):
                step = est.named_steps["estimator"] if hasattr(est, "named_steps") else est
                if hasattr(step, "save_bundle"):
                    m_dir = b_dir / f"member_{k_i+1}"
                    step.save_bundle(
                        m_dir,
                        oof_proba=self.oof_member_probas_[k_i],
                        oof_sequence_ids=self.oof_sequence_ids_,
                        oof_y=self.oof_y_,
                    )
                    member_dirs.append(str(m_dir))
        else:
            member_dirs = [str(d) for d in list(_structured(self.bundle_dirs))[:len(self.members_)]]

        MultiBranchTSAIClassifier._serialize_proba_frame(
            self.oof_proba_, classes, self.oof_sequence_ids_, self.oof_y_
        ).to_csv(b_dir / "oof_proba.csv", index=False)
        if holdout_proba is not None and holdout_sequence_ids is not None:
            MultiBranchTSAIClassifier._serialize_proba_frame(
                holdout_proba, classes, holdout_sequence_ids, holdout_y
            ).to_csv(b_dir / "holdout_proba.csv", index=False)

        self.summarize_members().to_csv(b_dir / "member_summary.csv", index=False)
        cfg = {
            "bundle_format": "multibranch_ensemble_v1",
            "ensemble_mode": str(self.ensemble_mode),
            "model_weights_mode": str(self.model_weights_mode),
            "model_weights": [float(w) for w in self.model_weights_],
            "binary_threshold": float(self.binary_threshold_),
            "imu_specialist_boost": float(self.imu_specialist_boost),
            "n_models": int(len(self.members_)),
            "member_names": list(self.member_names_),
            "member_dirs": member_dirs,
            "classes": classes,
            "cv_score": float(cv_score) if cv_score is not None and np.isfinite(cv_score) else None,
            "holdout_score": float(holdout_score) if holdout_score is not None and np.isfinite(holdout_score) else None,
        }
        (b_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        (b_dir / "manifest.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
        return b_dir


Ensemble = MultiBranchEnsemble


# ---------------------------------------------------------------------------
# 7. Competition Scorer (Original + 50% Hidden-Test Nullification Simulation)
# ---------------------------------------------------------------------------

def competition_score(
    y_true_gesture: Any, y_pred: Any,
    y_true_binary: Optional[Any] = None,
    target_only_macro: bool = True,
) -> Dict[str, float]:
    """Compute the exact CMI competition metric: ``(binary_f1 + gesture_f1) / 2.0``.

    * ``binary_f1`` is the binary F1 for BFRB (``!= 'non_bfrb'``) vs everyday (``'non_bfrb'``).
    * ``gesture_f1`` is the macro F1 across the target BFRB gesture classes.
    """
    if isinstance(y_true_gesture, pd.Series) and isinstance(y_pred, pd.Series) and y_true_gesture.index.equals(y_pred.index):
        y_true_s = y_true_gesture.astype(str)
        y_pred_s = y_pred.astype(str)
    elif isinstance(y_true_gesture, pd.Series) and isinstance(y_pred, pd.Series) and set(y_pred.index).issubset(set(y_true_gesture.index)):
        y_pred_s = y_pred.astype(str)
        y_true_s = y_true_gesture.reindex(y_pred.index).astype(str)
    else:
        y_true_s = pd.Series(np.asarray(y_true_gesture)).astype(str)
        y_pred_s = pd.Series(np.asarray(y_pred)).astype(str)

    pred_binary = (y_pred_s != "non_bfrb").astype(int)
    if y_true_binary is not None:
        true_binary = pd.Series(np.asarray(y_true_binary), index=y_true_s.index).astype(int)
    else:
        true_binary = (y_true_s != "non_bfrb").astype(int)

    binary_f1 = float(f1_score(true_binary, pred_binary, average="binary", pos_label=1, zero_division=0))

    if target_only_macro and (true_binary == 1).any():
        mask = true_binary == 1
        target_classes = np.unique(y_true_s[mask])
        gesture_f1 = float(f1_score(
            y_true_s[mask], y_pred_s[mask],
            labels=target_classes, average="macro", zero_division=0,
        ))
    else:
        gesture_f1 = float(f1_score(y_true_s, y_pred_s, average="macro", zero_division=0))

    comp = (binary_f1 + gesture_f1) / 2.0
    return {
        "competition_score": float(comp),
        "binary_f1": float(binary_f1),
        "gesture_f1": float(gesture_f1),
    }


def _sequence_level_truth(y_df: Any, target_col: str, seq_index: Optional[pd.Index] = None) -> pd.DataFrame:
    if isinstance(y_df, pd.DataFrame):
        if SEQ_COL in y_df.columns:
            seq_y = y_df.groupby(y_df[SEQ_COL].astype(str), sort=False).first()
        else:
            seq_y = y_df.copy()
            seq_y.index = seq_y.index.astype(str)
    elif isinstance(y_df, pd.Series):
        seq_y = pd.DataFrame({target_col: y_df.astype(str)})
        seq_y.index = seq_y.index.astype(str)
    else:
        arr = np.asarray(y_df)
        idx = seq_index if seq_index is not None else pd.Index([str(i) for i in range(len(arr))])
        seq_y = pd.DataFrame({target_col: arr}, index=idx.astype(str))
    if seq_index is not None:
        seq_y = seq_y.reindex(seq_index.astype(str))
    return seq_y


def evaluate_holdout(
    y_test_df: Any,
    y_pred: Any,
    target_col: str = "bfrb",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate holdout predictions using the competition metric."""
    pred_index = y_pred.index if isinstance(y_pred, pd.Series) else None
    seq_y = _sequence_level_truth(y_test_df, target_col, seq_index=pred_index)
    y_true = seq_y[target_col].astype(str)
    y_pred_s = pd.Series(np.asarray(y_pred), index=y_true.index, name=target_col).astype(str)
    y_true_bin = seq_y["is_target"].astype(int) if "is_target" in seq_y.columns else None

    macro_f1 = float(f1_score(y_true, y_pred_s, average="macro", zero_division=0))
    results: Dict[str, Any] = {"macro_f1": macro_f1}

    if target_col == "bfrb":
        comp = competition_score(y_true, y_pred_s, y_true_binary=y_true_bin)
        results.update(comp)
    else:
        results.update({
            "competition_score": macro_f1,
            "binary_f1": macro_f1,
            "gesture_f1": macro_f1,
        })

    if verbose:
        print(f"Holdout Competition Score: {results['competition_score']:.4f} "
              f"(Binary F1: {results['binary_f1']:.4f}, Gesture Macro F1: {results['gesture_f1']:.4f}, "
              f"Overall Macro F1: {results['macro_f1']:.4f})")
        print(classification_report(y_true, y_pred_s, zero_division=0))

    return results


def make_competition_scorer(target_col: str = "bfrb"):
    """Build an sklearn scorer callable ``(estimator, X, y) -> float``."""
    def _scorer(estimator, X, y, sample_weight=None) -> float:
        est = estimator.named_steps["estimator"] if hasattr(estimator, "named_steps") and "estimator" in estimator.named_steps else estimator
        if getattr(est, "fit_failed_", False):
            return float(getattr(est, "invalid_candidate_score", -1.0))
        try:
            preds = estimator.predict(X)
            seq_y = _sequence_level_truth(y, target_col, seq_index=preds.index if isinstance(preds, pd.Series) else None)
            y_true = seq_y[target_col].astype(str)
            y_bin = seq_y["is_target"].astype(int) if "is_target" in seq_y.columns else None
            if target_col == "bfrb":
                return float(competition_score(y_true, preds, y_true_binary=y_bin)["competition_score"])
            return float(f1_score(y_true, preds, average="macro", zero_division=0))
        except Exception as exc:
            if getattr(est, "invalid_candidate_policy", "penalize") == "raise":
                raise
            warnings.warn(f"Scorer failed: {exc}", RuntimeWarning)
            return float(getattr(est, "invalid_candidate_score", -1.0))
    return _scorer


def candidate_score(estimator, X, y, sample_weight=None) -> float:
    """Default CV scorer delegating to the fitted estimator's competition score."""
    est = estimator.named_steps["estimator"] if hasattr(estimator, "named_steps") and "estimator" in estimator.named_steps else estimator
    return float(est.score(X, y, sample_weight=sample_weight))


# ---------------------------------------------------------------------------
# 8. Search Space (ONE Unified Declarative Block -> Grid / Bayes / Evo / Best)
# ---------------------------------------------------------------------------
# ECat, EInt, and EFloat are imported from ``search_drivers`` (shared with base_utils).


def _encode_skopt_item(val: Any) -> Any:
    """Encode non-scalar objects (tuples, lists, dicts) as JSON strings for skopt Categorical."""
    if isinstance(val, (tuple, list, dict)):
        return json.dumps(val)
    if isinstance(val, (set, frozenset)):
        return json.dumps(sorted(val, key=repr))
    return val


def _decode_skopt_params(params: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = _structured(v)
    return out


class ParamSpec:
    """Single-source hyperparameter declaration for Best, Grid, Bayesian, and Evolutionary modes.

    Parameters
    ----------
    default : Any
        Value placed in ``BEST_PARAMS``.
    grid : Sequence[Any]
        Candidate list placed in ``GRID_PARAM_SPACE``.
    kind : {'cat', 'int', 'float', 'log_float'}
        Dimension kind for Bayesian (``skopt``) and Evolutionary (``ECat``/``EInt``/``EFloat``) spaces.
    bounds : Optional[Tuple[float, float]]
        Explicit ``(low, high)`` range for ``int``, ``float``, or ``log_float`` dimensions.
        Defaults to ``(min(grid), max(grid))`` when omitted.
    choices : Optional[Sequence[Any]]
        Explicit categorical choices for Bayesian/Evolutionary spaces when different from ``grid``.
    """

    def __init__(
        self,
        default: Any,
        grid: Sequence[Any],
        kind: str = "cat",
        bounds: Optional[Tuple[Any, Any]] = None,
        choices: Optional[Sequence[Any]] = None,
    ):
        if kind not in {"cat", "int", "float", "log_float"}:
            raise ValueError(f"ParamSpec kind must be 'cat', 'int', 'float', or 'log_float'; got {kind!r}")
        self.default = default
        self.grid = list(grid)
        if not self.grid:
            raise ValueError("ParamSpec grid must contain at least one value")
        self.kind = kind
        self.bounds = bounds
        self.choices = list(choices) if choices is not None else list(self.grid)

    def _numeric_bounds(self) -> Tuple[float, float]:
        if self.bounds is not None:
            return float(self.bounds[0]), float(self.bounds[1])
        nums = [float(x) for x in self.grid if x is not None]
        return min(nums), max(nums)

    def to_grid(self) -> List[Any]:
        return list(self.grid)

    def to_evo(self):
        if self.kind == "cat":
            return ECat(self.choices)
        lo, hi = self._numeric_bounds()
        if lo == hi:
            return ECat([int(lo) if self.kind == "int" else float(lo)])
        if self.kind == "int":
            return EInt(int(round(lo)), int(round(hi)))
        dist = "log-uniform" if self.kind == "log_float" else "uniform"
        return EFloat(float(lo), float(hi), distribution=dist)

    def to_skopt(self, skopt_available: bool = SKOPT_AVAILABLE):
        if not skopt_available or SkCategorical is None:
            return None
        if self.kind == "cat":
            encoded = [_encode_skopt_item(c) for c in self.choices]
            return SkCategorical(encoded)
        lo, hi = self._numeric_bounds()
        if lo == hi:
            return SkCategorical([int(round(lo)) if self.kind == "int" else float(lo)])
        if self.kind == "int":
            return SkInteger(int(round(lo)), int(round(hi)))
        prior = "log-uniform" if self.kind == "log_float" else "uniform"
        return SkReal(float(lo), float(hi), prior=prior)


PS = Spec = ParamSpec


def compile_unified_search_space(
    unified_space: Mapping[str, Any],
    *,
    skopt_available: bool = SKOPT_AVAILABLE,
) -> Tuple[Dict[str, Any], Dict[str, List[Any]], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Compile ONE consolidated ``UNIFIED_PARAM_SPACE`` dictionary into all search views.

    Returns ``(BEST_PARAMS, GRID_PARAM_SPACE, BAYESIAN_PARAM_SPACE, EVOLUTIONARY_PARAM_SPACE, EVOLUTIONARY_SEARCH_SPACE)``.
    """
    best_params: Dict[str, Any] = {}
    grid_space: Dict[str, List[Any]] = {}
    bayes_space: Dict[str, Any] = {}
    evo_space: Dict[str, Any] = {}

    for key, raw_spec in unified_space.items():
        if isinstance(raw_spec, ParamSpec):
            spec = raw_spec
        elif isinstance(raw_spec, Mapping):
            spec = ParamSpec(
                default=raw_spec["default"],
                grid=raw_spec.get("grid", [raw_spec["default"]]),
                kind=raw_spec.get("kind", "cat"),
                bounds=raw_spec.get("bounds"),
                choices=raw_spec.get("choices"),
            )
        elif isinstance(raw_spec, (list, tuple)):
            spec = ParamSpec(default=raw_spec[0], grid=list(raw_spec), kind="cat")
        else:
            spec = ParamSpec(default=raw_spec, grid=[raw_spec], kind="cat")

        best_params[key] = spec.default
        grid_space[key] = spec.to_grid()
        evo_space[key] = spec.to_evo()
        if skopt_available and SkCategorical is not None:
            b_dim = spec.to_skopt(skopt_available=True)
            if b_dim is not None:
                bayes_space[key] = b_dim

    return best_params, grid_space, bayes_space, evo_space, dict(evo_space)


def prepare_bayesian_space(space: Mapping[str, Any], skopt_available: bool = SKOPT_AVAILABLE) -> Dict[str, Any]:
    if not skopt_available or SkCategorical is None:
        return {}
    out: Dict[str, Any] = {}
    for k, v in space.items():
        if isinstance(v, ParamSpec):
            out[k] = v.to_skopt(skopt_available=True)
        elif isinstance(v, SkCategorical):
            # Notebook spaces already contain skopt Categorical dimensions whose
            # categories may be tuples/lists/dicts (bands, crop ranges, ...).
            # skopt treats a tuple category as an array in space.distance(),
            # crashing ask() with "truth value of an array ... is ambiguous".
            # JSON-encode structured categories; _decode_skopt_params restores them.
            out[k] = SkCategorical([_encode_skopt_item(c) for c in v.categories])
        elif isinstance(v, (list, tuple)):
            out[k] = SkCategorical([_encode_skopt_item(x) for x in v])
        else:
            out[k] = v
    return out


def prepare_evolutionary_space(space: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in space.items():
        if isinstance(v, ParamSpec):
            out[k] = v.to_evo()
        elif isinstance(v, (ECat, EInt, EFloat)):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = ECat(v)
        else:
            out[k] = ECat([v])
    return out


def inactive_parameters_for_candidate(params: Mapping[str, Any]) -> set:
    """Return the set of full parameter keys that have no effect under ``params``."""
    p = {
        (k[len("estimator__"):] if k.startswith("estimator__") else k): _structured(v)
        for k, v in params.items()
    }
    prefix = "estimator__" if any(k.startswith("estimator__") for k in params) else ""
    inactive: set = set()

    # 1. Signal descriptor inactive tuning parameters
    descriptor_kwargs = {
        k[len("extractor__signal_descriptors__"):]: v
        for k, v in p.items()
        if k.startswith("extractor__signal_descriptors__")
    }
    try:
        descriptor_opts = SignalDescriptorOptions(**descriptor_kwargs)
        for name in inactive_descriptor_parameters(descriptor_opts):
            inactive.add(f"{prefix}extractor__{name}")
    except Exception:
        pass

    # 2. Static backend (tsfel / tsfresh / catch22 / tsflex / seglearn / sktime / none)
    backend = p.get("extractor__static_backend", "tsfel")
    if backend in {"none", None}:
        for name in ("static_channels", "tsfel_domains", "tsfel_features", "tsfresh_profile", "tsfresh_fft_bands"):
            inactive.add(f"{prefix}extractor__{name}")
    elif backend == "tsfel":
        for name in ("tsfresh_profile", "tsfresh_fft_bands"):
            inactive.add(f"{prefix}extractor__{name}")
    elif backend == "tsfresh":
        for name in ("tsfel_domains", "tsfel_features"):
            inactive.add(f"{prefix}extractor__{name}")
    else:
        for name in ("tsfel_domains", "tsfel_features", "tsfresh_profile", "tsfresh_fft_bands"):
            inactive.add(f"{prefix}extractor__{name}")

    # 3. Modality disables & preprocessing toggles
    if not p.get("extractor__canonicalize_handedness", False):
        inactive.add(f"{prefix}extractor__handedness_col")
    if not p.get("extractor__filter_problematic_sequences", False):
        inactive.update({
            f"{prefix}extractor__ideal_skew_threshold",
            f"{prefix}extractor__problematic_features_threshold",
        })
    mods_str = p.get("extractor__modalities", "all")
    try:
        active_mods = _pipe_modes(mods_str, MODALITIES, name="modalities") or set(MODALITIES)
    except Exception:
        active_mods = set(MODALITIES)
    if p.get("extractor__thm_modes", "centered_diff") is None or "thm" not in active_mods:
        inactive.add(f"{prefix}extractor__thm_target_sampling_rate")
        inactive.add(f"{prefix}extractor__thermal_features")
        inactive.add(f"{prefix}thm_arch")
    tof_modes = p.get("extractor__tof_modes", "pooled_stats|sensor_stats")
    if tof_modes is None or "tof" not in active_mods:
        for name in ("extractor__tof_target_sampling_rate", "extractor__tof_fill_mode",
                     "extractor__tof_spike_threshold", "extractor__tof_invalid_sentinels",
                     "extractor__tof_spatial_features", "extractor__tof_temporal_features",
                     "tof_arch", "tof_spatial_mode", "tof_spatial_filters", "tof_spatial_kernel"):
            inactive.add(f"{prefix}{name}")
    else:
        try:
            parsed_tof = _pipe_modes(tof_modes, TOF_MODE_SET, name="tof_modes")
            if "raw" not in parsed_tof or p.get("tof_spatial_mode", "auto") == "flat":
                inactive.add(f"{prefix}tof_spatial_filters")
                inactive.add(f"{prefix}tof_spatial_kernel")
            if "raw" not in parsed_tof:
                inactive.add(f"{prefix}extractor__tof_spatial_features")
        except Exception:
            pass

    # 4. Augmentation inactive knobs
    aug_prob = float(p.get("augmentor__prob", 0.0) or 0.0)
    per_prob = float(p.get("augmentor__per_aug_prob", 0.5) or 0.0)
    n_copies = int(p.get("augmentor__n_copies", 1) or 0)
    if aug_prob <= 0 or per_prob <= 0 or n_copies <= 0:
        for name in (
            "per_aug_prob", "augmentations", "n_copies",
            "jitter_sigma", "noise_std", "scaling_sigma",
            "warp_sigma", "warp_num_knots",
            "time_warp_max_speed_ratio", "time_warp_n_speed_change",
            "time_shift_frac", "crop_frac_range",
            "temporal_num_masks", "temporal_mask_frac", "temporal_mask_fill",
            "channel_drop_prob",
        ):
            if name != "prob":
                inactive.add(f"{prefix}augmentor__{name}")
    else:
        try:
            aug = TSAugmentor(**{
                k[len("augmentor__"):]: v for k, v in p.items() if k.startswith("augmentor__")
            })
            allowed = aug.allowed_ops()
            op_params = {
                "jitter": ("jitter_sigma",),
                "noise": ("noise_std",),
                "scaling": ("scaling_sigma",),
                "magnitude_warp": ("warp_sigma", "warp_num_knots"),
                "time_warp": ("time_warp_max_speed_ratio", "time_warp_n_speed_change"),
                "time_shift": ("time_shift_frac",),
                "crop": ("crop_frac_range",),
                "temporal_mask": ("temporal_num_masks", "temporal_mask_frac", "temporal_mask_fill"),
                "channel_drop": ("channel_drop_prob",),
            }
            for op, fields in op_params.items():
                if op not in allowed:
                    for f in fields:
                        inactive.add(f"{prefix}augmentor__{f}")
            if float(p.get("augmentor__warp_sigma", 0.0) or 0.0) <= 0:
                inactive.add(f"{prefix}augmentor__warp_num_knots")
            if float(p.get("augmentor__time_warp_max_speed_ratio", 1.0) or 1.0) <= 1.0:
                inactive.add(f"{prefix}augmentor__time_warp_n_speed_change")
            if int(p.get("augmentor__temporal_num_masks", 0) or 0) <= 0 or float(p.get("augmentor__temporal_mask_frac", 0.0) or 0.0) <= 0:
                inactive.add(f"{prefix}augmentor__temporal_mask_fill")
        except Exception:
            pass

    # 5. Network / optimizer / scheduler inactive knobs
    if p.get("pooling_mode", "default") != "attention":
        inactive.add(f"{prefix}attention_units")
    if str(p.get("optimizer_name", "adamw")).lower() != "sgd":
        inactive.add(f"{prefix}momentum")
    if str(p.get("loss_name", "cross_entropy")).lower() != "focal":
        inactive.add(f"{prefix}focal_gamma")
    use_sched = bool(p.get("use_lr_scheduler", True))
    sched_type = str(p.get("lr_scheduler_type", "cosine")).lower() if use_sched else "none"
    if not use_sched or sched_type == "none":
        for name in ("lr_scheduler_type", "lr_factor", "lr_patience", "min_lr", "cosine_t_max", "warmup_epochs"):
            if not use_sched or name != "lr_scheduler_type":
                inactive.add(f"{prefix}{name}")
    elif sched_type == "cosine":
        inactive.add(f"{prefix}lr_factor")
        inactive.add(f"{prefix}lr_patience")
    elif sched_type == "plateau":
        inactive.add(f"{prefix}cosine_t_max")
    elif sched_type == "onecycle":
        for name in ("lr_factor", "lr_patience", "min_lr", "cosine_t_max", "warmup_epochs"):
            inactive.add(f"{prefix}{name}")
    if int(p.get("early_stopping_patience", 10) or 0) <= 0:
        inactive.add(f"{prefix}restore_best_weights")

    # 6. Architecture-specific tsai backbone knobs
    base_arch = p.get("arch", "InceptionTimePlus")
    active_archs = {p.get("imu_arch") or base_arch}
    if p.get("extractor__thm_modes", "centered_diff") is not None:
        active_archs.add(p.get("thm_arch") or base_arch)
    if p.get("extractor__tof_modes", "pooled_stats|sensor_stats") is not None:
        active_archs.add(p.get("tof_arch") or base_arch)

    if not (active_archs & {"Conv1d", "InceptionTimePlus", "TCN", "TSTPlus", "GRUPlus", "LSTMPlus"}):
        inactive.add(f"{prefix}branch_depth")
        inactive.add(f"{prefix}conv_dropout")
    if not (active_archs & {"Conv1d", "InceptionTimePlus", "FCNPlus", "TCN"}):
        inactive.add(f"{prefix}branch_kernel_size")
    if "InceptionTimePlus" not in active_archs:
        inactive.add(f"{prefix}inception_bottleneck")
        inactive.add(f"{prefix}inception_residual")
    if not (active_archs & {"InceptionTimePlus", "ResNetPlus", "FCNPlus"}):
        inactive.add(f"{prefix}conv_coord")
    if not (active_archs & {"InceptionTimePlus", "ResNetPlus"}):
        inactive.add(f"{prefix}branch_sa")
        inactive.add(f"{prefix}branch_se")
    if "FCNPlus" not in active_archs:
        inactive.add(f"{prefix}fcn_separable")
        inactive.add(f"{prefix}fcn_residual")
    if "XCMPlus" not in active_archs:
        inactive.add(f"{prefix}xcm_window_perc")
    if "TSTPlus" not in active_archs:
        for name in ("tst_d_ff_mult", "tst_attn_dropout", "tst_res_attention", "tst_pre_norm", "tst_pe"):
            inactive.add(f"{prefix}{name}")
    if not (active_archs & {"GRUPlus", "LSTMPlus"}):
        inactive.add(f"{prefix}rnn_bidirectional")

    # 7. Pretraining & masked-signal SSL knobs (all disabled when pretraining_epochs <= 0)
    pre_epochs = int(p.get("pretraining_epochs", 0) or 0)
    pre_mode = str(p.get("pretraining_mode", "none") or "none").lower()
    if pre_epochs <= 0 or pre_mode == "none":
        for name in (
            "pretraining_source", "pretraining_label_column",
            "pretraining_learning_rate", "pretraining_batch_size",
            "pretraining_validation_split", "pretraining_early_stopping_patience",
            "ssl_mask_ratio", "ssl_span_length", "ssl_decoder_units",
            "ssl_decoder_dropout", "ssl_loss_name",
            "ssl_resample_mask_each_epoch", "ssl_mask_modalities_together",
        ):
            inactive.add(f"{prefix}{name}")
    elif pre_mode == "supervised":
        for name in (
            "ssl_mask_ratio", "ssl_span_length", "ssl_decoder_units",
            "ssl_decoder_dropout", "ssl_loss_name",
            "ssl_resample_mask_each_epoch", "ssl_mask_modalities_together",
        ):
            inactive.add(f"{prefix}{name}")
    elif pre_mode == "masked_ssl":
        inactive.add(f"{prefix}pretraining_label_column")
    if int(p.get("finetuning_head_epochs", 0) or 0) <= 0:
        inactive.add(f"{prefix}finetuning_head_learning_rate")

    return inactive


def candidate_error(params: Mapping[str, Any], base_params: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Return an error string if ``params`` is invalid, or ``None`` if valid."""
    merged = dict(base_params or {})
    merged.update(_decode_skopt_params(params))
    try:
        is_ensemble = ("ensemble_mode" in merged or "estimator__ensemble_mode" in merged)
        clf = (
            MultiBranchEnsemble()
            if is_ensemble else
            MultiBranchTSAIClassifier(
                extractor=MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions()),
                augmentor=TSAugmentor(),
            )
        )
        valid_keys = set(clf.get_params(deep=True))
        filtered = {
            (k[len("estimator__"):] if k.startswith("estimator__") else k): v
            for k, v in merged.items()
            if (k[len("estimator__"):] if k.startswith("estimator__") else k) in valid_keys
        }
        clf.set_params(**filtered)
        clf.validate()
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _canonical_candidate_key(params: Mapping[str, Any], base_params: Optional[Mapping[str, Any]] = None) -> str:
    merged = dict(base_params or {})
    merged.update(_decode_skopt_params(params))
    inactive = inactive_parameters_for_candidate(merged)
    active_items = {}
    for k in sorted(params.keys()):
        if k in inactive:
            active_items[k] = "__INACTIVE__"
        else:
            val = _structured(params[k])
            active_items[k] = val
    return json.dumps(active_items, sort_keys=True, default=str)


def deduplicate_param_grid(
    param_grid: Any,
    base_params: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, List[Any]]]:
    """Expand, validate, and deduplicate a parameter grid by pruning inactive parameter duplicates."""
    raw_candidates = list(ParameterGrid(param_grid))
    seen: set = set()
    unique: List[Dict[str, List[Any]]] = []
    for cand in raw_candidates:
        if candidate_error(cand, base_params=base_params) is not None:
            continue
        sig = _canonical_candidate_key(cand, base_params=base_params)
        if sig in seen:
            continue
        seen.add(sig)
        unique.append({k: [v] for k, v in cand.items()})
    if not unique and raw_candidates:
        # Keep first candidate if all were filtered so GridSearchCV still runs and logs failure
        first = raw_candidates[0]
        unique.append({k: [v] for k, v in first.items()})
    return unique


# ---------------------------------------------------------------------------
# 9. Search Drivers, Validation Runner, Permutation Importance, Synthetic Data
# ---------------------------------------------------------------------------

def _finalize_search_results(
    search: Any,
    all_params: List[Dict[str, Any]],
    all_fold_scores: List[List[float]],
    all_times: List[float],
    X: pd.DataFrame,
    y: Any,
    all_fold_times: Optional[List[List[float]]] = None,
    all_fold_budget_stopped: Optional[List[List[bool]]] = None,
    all_candidate_details: Optional[List[List[Dict[str, Any]]]] = None,
    all_candidate_metadata: Optional[List[Dict[str, Any]]] = None,
):
    """Populate ``cv_results_``, select the best candidate index/score/params, and refit if requested."""
    mean_scores = np.array([float(np.mean(s)) for s in all_fold_scores], dtype=float)
    std_scores = np.array([float(np.std(s)) for s in all_fold_scores], dtype=float)
    ranks = (len(mean_scores) - np.argsort(np.argsort(mean_scores))).astype(int)
    n_splits = len(all_fold_scores[0]) if all_fold_scores else 1
    search.cv_results_ = {
        "params": all_params,
        "mean_test_score": mean_scores,
        "std_test_score": std_scores,
        "rank_test_score": ranks,
        "mean_fit_time": np.array(all_times, dtype=float),
    }
    for split_i in range(n_splits):
        search.cv_results_[f"split{split_i}_test_score"] = np.array(
            [s[split_i] for s in all_fold_scores], dtype=float,
        )
    # Per-fold runtimes for the fold-time distribution visualisation.
    # Candidates restored from an old checkpoint carry NaN fold times
    # (never recorded); the plot ignores non-finite entries.
    if all_fold_times is None:
        all_fold_times = [[float("nan")] * len(scores) for scores in all_fold_scores]
    if all_fold_budget_stopped is None:
        all_fold_budget_stopped = [[False] * len(scores) for scores in all_fold_scores]
    search.cv_results_["fold_times"] = all_fold_times
    search.cv_results_["fold_budget_stopped"] = all_fold_budget_stopped
    if all_candidate_details is None:
        all_candidate_details = [[_model_timing_details(None) for _ in scores] for scores in all_fold_scores]
    search.cv_results_["candidate_details"] = all_candidate_details
    if all_candidate_metadata is None:
        all_candidate_metadata = [
            {"generation": None, "position": index + 1, "cached": False}
            for index in range(len(all_params))
        ]
    search.cv_results_["candidate_metadata"] = all_candidate_metadata
    search.cv_results_["candidate_generation"] = [
        metadata.get("generation") for metadata in all_candidate_metadata
    ]
    search.cv_results_["candidate_position"] = [
        metadata.get("position", index + 1)
        for index, metadata in enumerate(all_candidate_metadata)
    ]
    search.cv_results_["candidate_cached"] = [
        bool(metadata.get("cached", False)) for metadata in all_candidate_metadata
    ]
    for result_key, detail_key in (("candidate_extraction_times","extraction_seconds"),("candidate_fit_times","fit_seconds"),("candidate_total_times","total_seconds"),("candidate_extraction_stopped","extraction_timed_out"),("candidate_fit_stopped","fit_stopped")):
        search.cv_results_[result_key] = [[detail.get(detail_key) for detail in details] for details in all_candidate_details]
    for split_i in range(n_splits):
        search.cv_results_[f"split{split_i}_fit_time"] = np.array(
            [times[split_i] if split_i < len(times) else float("nan")
             for times in all_fold_times], dtype=float,
        )
        search.cv_results_[f"split{split_i}_budget_stopped"] = np.array(
            [bool(flags[split_i]) if split_i < len(flags) else False
             for flags in all_fold_budget_stopped], dtype=bool,
        )

    if callable(search.refit):
        best_idx = int(search.refit(search.cv_results_))
    else:
        finite = np.flatnonzero(np.isfinite(mean_scores))
        best_idx = int(finite[int(np.argmax(mean_scores[finite]))]) if len(finite) else 0
    search.best_index_ = int(best_idx)
    search.best_params_ = dict(all_params[search.best_index_])
    search.best_score_ = float(mean_scores[search.best_index_])

    if search.refit:
        search.best_estimator_ = clone(search.estimator).set_params(**search.best_params_)
        search.best_estimator_.fit(X, y)
    return search


def _gpu_parallel_plan(n_jobs: int, gpu_count: int, n_splits: int) -> Tuple[int, bool, bool]:
    requested_workers = int(gpu_count) if int(n_jobs or 1) == -1 else int(n_jobs or 1)
    gpu_workers = min(requested_workers, int(gpu_count)) if gpu_count >= 1 else 1
    gpu_workers = max(1, gpu_workers)
    return (
        gpu_workers,
        gpu_workers > 1 and n_splits > 1,
        gpu_workers > 1 and n_splits == 1,
    )


def _model_budget_stopped(model: Any) -> bool:
    """True when the fitted estimator (or pipeline step) hit its time budget."""
    if model is None:
        return False
    if bool(getattr(model, "timed_out_", False)):
        return True
    named_steps = getattr(model, "named_steps", None)
    if isinstance(named_steps, dict):
        return any(bool(getattr(step, "timed_out_", False)) for step in named_steps.values())
    return False


def _model_timing_details(model):
    step=model
    named_steps=getattr(model,"named_steps",None)
    if isinstance(named_steps,dict) and named_steps:
        step=next(reversed(named_steps.values()))
    extraction=float(getattr(step,"extraction_seconds_",float("nan")))
    fit=float(getattr(step,"training_budget_elapsed_seconds_",float("nan")))
    if getattr(step,"extraction_timed_out_",False): fit=float("nan")
    total=getattr(step,"total_seconds_",None)
    total=float(total) if total is not None else (extraction if fit!=fit else extraction+fit)
    return {"extraction_seconds":extraction,"fit_seconds":fit,"total_seconds":total,
            "extraction_timed_out":bool(getattr(step,"extraction_timed_out_",False)),
            "extraction_cap_seconds":getattr(step,"extraction_cap_seconds_",getattr(step,"max_extraction_seconds",None)),
            "training_cap_seconds":getattr(step,"training_cap_seconds_",getattr(step,"max_candidate_seconds",None)),
            "fit_stopped":bool(getattr(step,"timed_out_",False)),
            "cache_stats_delta":dict(getattr(step,"cache_stats_delta_",{}) or {}),
            "speed_cache_bytes":_speed_cache_bytes(),"ram_status":_format_ram_status()}

def _candidate_fold_metrics(model: Any, X_va: pd.DataFrame, y_va: Any) -> Dict[str, Any]:
    """IMU-only, per-subject variance, calibration and behaviour from proba.

    One extra sequence-level inference per fold (extraction is cached).
    Every field is best-effort: failures return NaNs, never break scoring.
    IMU-only = validation sequences with no thermopile and no time-of-flight
    readings at all (true IMU-only sequences, count logged alongside).
    """
    metrics: Dict[str, Any] = {
        "imu_only_score": float("nan"), "imu_only_count": 0,
        "subject_score_variance": float("nan"), "subject_score_std": float("nan"),
        "subject_count": 0, "calibration_ece": float("nan"),
        "brier_score": float("nan"), "log_loss": float("nan"),
        "binary_f1": float("nan"), "gesture_f1": float("nan"),
        "behaviour_mean_proba": None, "trainable_params": None,
    }
    try:
        step = model
        named_steps = getattr(model, "named_steps", None)
        if isinstance(named_steps, dict) and named_steps:
            step = next(reversed(named_steps.values()))
        torch_model = getattr(step, "model_", None)
        if torch_model is not None and hasattr(torch_model, "parameters"):
            metrics["trainable_params"] = int(sum(
                parameter.numel() for parameter in torch_model.parameters()
                if parameter.requires_grad))
        proba = np.asarray(model.predict_proba(X_va), dtype=float)
        classes = [str(c) for c in getattr(step, "classes_", getattr(model, "classes_", []))]
        if proba.ndim != 2 or not classes or proba.shape[1] != len(classes):
            return metrics
        seq_order = pd.Index(X_va[SEQ_COL].astype(str).unique(), name=SEQ_COL)
        if len(seq_order) != proba.shape[0]:
            return metrics
        seq_y = _sequence_level_truth(y_va, "bfrb", seq_index=seq_order)
        y_true = seq_y["bfrb"].astype(str)
        y_pred = pd.Series(np.asarray(classes)[proba.argmax(axis=1)],
                           index=seq_order, name="bfrb")
        components = competition_score(y_true, y_pred)
        metrics["binary_f1"] = float(components["binary_f1"])
        metrics["gesture_f1"] = float(components["gesture_f1"])
        metrics["behaviour_mean_proba"] = [float(v) for v in proba.mean(axis=0)]
        clipped = np.clip(proba, 1e-12, 1.0)
        class_index = {name: j for j, name in enumerate(classes)}
        true_index = np.array([class_index.get(str(v), -1) for v in y_true])
        known = true_index >= 0
        if known.any():
            one_hot = np.zeros_like(clipped)
            one_hot[np.arange(len(true_index))[known], true_index[known]] = 1.0
            metrics["brier_score"] = float(np.mean(np.sum((clipped - one_hot) ** 2, axis=1)))
            metrics["log_loss"] = float(-np.mean(np.log(
                clipped[np.arange(len(true_index))[known], true_index[known]])))
            confidence = clipped.max(axis=1)
            correct = (proba.argmax(axis=1) == true_index).astype(float)
            ece = 0.0
            for bin_low in np.linspace(0.0, 0.9, 10):
                in_bin = (confidence > bin_low) & (confidence <= bin_low + 0.1)
                if in_bin.any():
                    ece += float(in_bin.mean()) * abs(
                        float(correct[in_bin].mean()) - float(confidence[in_bin].mean()))
            metrics["calibration_ece"] = float(ece)
        thm_columns = [c for c in X_va.columns if str(c).startswith("thm_")]
        tof_columns = [c for c in X_va.columns if str(c).startswith("tof_")]
        sequence_ids = X_va[SEQ_COL].astype(str)
        has_thm = (X_va[thm_columns].notna().any(axis=1).groupby(sequence_ids).max()
                   .reindex(seq_order).fillna(False).to_numpy(dtype=bool)
                   if thm_columns else np.zeros(len(seq_order), dtype=bool))
        has_tof = (X_va[tof_columns].notna().any(axis=1).groupby(sequence_ids).max()
                   .reindex(seq_order).fillna(False).to_numpy(dtype=bool)
                   if tof_columns else np.zeros(len(seq_order), dtype=bool))
        imu_only = ~(has_thm | has_tof)
        metrics["imu_only_count"] = int(imu_only.sum())
        metrics["has_thm_fraction"] = float(has_thm.mean()) if len(has_thm) else float("nan")
        metrics["has_tof_fraction"] = float(has_tof.mean()) if len(has_tof) else float("nan")
        if imu_only.sum() >= 2:
            metrics["imu_only_score"] = float(competition_score(
                y_true[imu_only], y_pred[imu_only])["competition_score"])
        if "subject" in X_va.columns:
            subject_map = (X_va.groupby(sequence_ids, sort=False)["subject"].first()
                           .reindex(seq_order).astype(str))
            subject_scores = []
            for subject_value in subject_map.unique():
                subject_mask = (subject_map == subject_value).to_numpy()
                if subject_mask.sum() >= 2:
                    subject_scores.append(float(competition_score(
                        y_true[subject_mask], y_pred[subject_mask])["competition_score"]))
            metrics["subject_count"] = len(subject_scores)
            if len(subject_scores) >= 2:
                metrics["subject_score_variance"] = float(np.var(subject_scores))
                metrics["subject_score_std"] = float(np.std(subject_scores))
    except Exception as exc:  # metrics must never break candidate scoring
        warnings.warn(f"Candidate fold metrics failed: {exc}", RuntimeWarning)
    return metrics


def _evaluate_cv_fold(
    estimator: Any,
    params: Mapping[str, Any],
    X: pd.DataFrame,
    y: Any,
    split: Tuple[np.ndarray, np.ndarray],
    scorer: Any,
    error_score: float,
    device: Optional[str],
) -> Tuple[float, float, bool]:
    train_idx, val_idx = split
    model = None
    fold_started = time.monotonic()
    try:
        if device and torch.cuda.is_available():
            torch.cuda.set_device(device)
            torch.backends.cudnn.benchmark = True
        X_tr = X.loc[X.index[train_idx]]
        X_va = X.loc[X.index[val_idx]]
        y_tr = y.loc[y.index[train_idx]] if isinstance(y, (pd.DataFrame, pd.Series)) and len(y) == len(X) else y
        y_va = y.loc[y.index[val_idx]] if isinstance(y, (pd.DataFrame, pd.Series)) and len(y) == len(X) else y
        model = clone(estimator).set_params(**params)
        if device:
            try:
                model.set_params(estimator__device=device)
            except Exception:
                try:
                    model.set_params(device=device)
                except Exception:
                    pass
        model.fit(X_tr, y_tr)
        score = float(scorer(model, X_va, y_va))
        budget_stopped = _model_budget_stopped(model)
        details = _model_timing_details(model)
        details.update(_candidate_fold_metrics(model, X_va, y_va))
        if details["extraction_timed_out"]:
            return float(error_score), time.monotonic() - fold_started, True, details
        if score < 0 and "Timeout" in str(getattr(model, "fit_error_", "")):
            return 0.0, time.monotonic() - fold_started, True, details
        return score, time.monotonic() - fold_started, budget_stopped, details
    except ExtractionTimeoutError as exc:
        warnings.warn(f"Fold extraction timed out, censored error score: {exc}", RuntimeWarning)
        return float(error_score), time.monotonic() - fold_started, True, _model_timing_details(model)
    except TimeoutError as exc:
        warnings.warn(f"Fold timed out, penalised valid score 0.0: {exc}", RuntimeWarning)
        return 0.0, time.monotonic() - fold_started, True, _model_timing_details(model)
    except Exception as exc:
        # print as well as warn: notebook warning filters must not hide the
        # reason a candidate scored error_score (v35: 33 silent -1s).
        print(f"[Candidate failure] fold evaluation failed: {type(exc).__name__}: {exc}", flush=True)
        warnings.warn(f"Fold evaluation failed: {exc}", RuntimeWarning)
        return float(error_score), time.monotonic() - fold_started, _model_budget_stopped(model), _model_timing_details(model)
    finally:
        # Bayes v40 kernel died (no Python traceback, candidate 13 epoch 2)
        # after 12 candidates with augmentation opened and 2 folds in
        # parallel: release the fold model and cached GPU/RAM allocations
        # before the next candidate instead of letting them accumulate.
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _evaluate_candidate_cv(
    estimator: Any,
    params: Mapping[str, Any],
    X: pd.DataFrame,
    y: Any,
    groups: Optional[Any],
    cv: Any,
    scoring: Any,
    error_score: float = -1.0,
    device_override: Optional[str] = None,
    fold_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    fold_devices: Optional[Sequence[str]] = None,
) -> Tuple[List[float], float, List[float], List[bool]]:
    decoded = _decode_skopt_params(params)
    splits = list(fold_splits) if fold_splits is not None else list(cv.split(X, y, groups))
    err = candidate_error(decoded, base_params=estimator.get_params(deep=True))
    if err is not None:
        print(f"Candidate skipped: invalid before CV ({err})", flush=True)
        warnings.warn(f"Candidate skipped: invalid before CV ({err})", RuntimeWarning)
        return ([float(error_score)] * len(splits), 0.0,
                [float("nan")] * len(splits), [False] * len(splits),
                [_model_timing_details(None) for _ in splits])

    t0 = time.time()
    scorer = scoring if callable(scoring) else candidate_score

    if fold_devices and len(splits) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(len(fold_devices), len(splits))) as executor:
            futures = [
                executor.submit(
                    _evaluate_cv_fold, estimator, decoded, X, y, split, scorer,
                    error_score, fold_devices[i % len(fold_devices)],
                )
                for i, split in enumerate(splits)
            ]
            fold_results = [future.result() for future in futures]
    else:
        fold_results = [
            _evaluate_cv_fold(estimator, decoded, X, y, split, scorer, error_score, device_override)
            for split in splits
        ]
    fold_scores = [result[0] for result in fold_results]
    fold_times = [float(result[1]) for result in fold_results]
    fold_budget_stopped = [bool(result[2]) for result in fold_results]
    fold_details = [result[3] for result in fold_results]
    return fold_scores, time.time() - t0, fold_times, fold_budget_stopped, fold_details


def _evaluate_grid_candidate(task: Tuple[Any, ...]) -> Tuple[List[float], float, List[float], List[bool]]:
    (
        estimator, params, X, y, groups, cv, scoring, error_score,
        fold_splits, fold_devices, device_override,
    ) = task
    return _evaluate_candidate_cv(
        estimator, params, X, y, groups, cv, scoring,
        error_score=error_score,
        device_override=device_override,
        fold_splits=fold_splits,
        fold_devices=fold_devices,
    )


def _evaluate_bayes_candidate_thread(task: Tuple[Any, ...]) -> Tuple[List[float], float, List[float], List[bool]]:
    estimator, decoded, device, X, y, groups, cv, scoring, error_score, fold_splits = task
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
            torch.backends.cudnn.benchmark = True
        return _evaluate_candidate_cv(
            estimator, decoded, X, y, groups, cv, scoring,
            error_score=error_score,
            device_override=device,
            fold_splits=fold_splits,
        )
    except Exception as exc:
        warnings.warn(f"Parallel candidate failed ({exc}); penalised valid score", RuntimeWarning)
        return ([0.0] * len(fold_splits), 0.0,
                [float("nan")] * len(fold_splits), [False] * len(fold_splits),
                [_model_timing_details(None) for _ in fold_splits])


def _save_bayes_search_checkpoint(
    path: Optional[str],
    keys: Sequence[str],
    x_obs: Sequence[Sequence[Any]],
    y_obs: Sequence[float],
    all_params: Sequence[Mapping[str, Any]],
    all_fold_scores: Sequence[Sequence[float]],
    all_times: Sequence[float],
    n_iter: int,
    random_state: int,
) -> None:
    if not path:
        return
    try:
        _write_bayes_checkpoint(path, {
            "keys": list(keys), "x_obs": list(x_obs), "y_obs": list(y_obs),
            "params": list(all_params), "fold_scores": list(all_fold_scores),
            "times": list(all_times), "n_iter": n_iter,
            "best_score": max((-v for v in y_obs), default=None),
            "random_state": random_state,
            "cache_version": CACHE_VERSION,
            "cache_fingerprint": speed_cache_fingerprint(),
            "space_keys": list(keys),
            "saved_at": time.time(),
        })
    except Exception as exc:
        warnings.warn(f"Bayes checkpoint write failed: {exc}", RuntimeWarning)



def _save_evolution_checkpoint(
    path: Optional[str],
    generations_recorded: Sequence[int],
    candidate_indices: Sequence[int],
    all_params: Sequence[Mapping[str, Any]],
    all_fold_scores: Sequence[Sequence[float]],
    all_times: Sequence[float],
    all_fold_times: Sequence[Sequence[float]],
    random_state: int,
    all_candidate_details: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    candidate_cached: Optional[Sequence[bool]] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    candidate_fidelity: Optional[Sequence[str]] = None,
    candidate_metadata: Optional[Sequence[Mapping[str, Any]]] = None,
) -> None:
    """Atomically checkpoint evolution progress after every candidate.

    Bayes already checkpointed per candidate; evolution did not, so the
    v6 RAM death lost every result. Same atomic write as Bayes.
    """
    if not path:
        return
    try:
        scores = [float(np.nanmean(fold_scores)) if len(fold_scores) else float("nan")
                  for fold_scores in all_fold_scores]
        finite_scores = [score for score in scores if np.isfinite(score)]
        best_index = (int(np.nanargmax(scores)) if finite_scores else None)
        _write_bayes_checkpoint(path, {
            "generations": [int(v) for v in generations_recorded],
            "candidate_indices": [int(v) for v in candidate_indices],
            "candidate_cached": [bool(v) for v in (candidate_cached or [])],
            "params": list(all_params),
            "fold_scores": [list(v) for v in all_fold_scores],
            "scores": scores,
            "times": list(all_times),
            "fold_times": [list(v) for v in all_fold_times],
            "candidate_details": [[dict(d) for d in details] for details in (all_candidate_details or [])],
            "candidate_extraction_times": [[d.get("extraction_seconds") for d in details] for details in (all_candidate_details or [])],
            "candidate_fit_times": [[d.get("fit_seconds") for d in details] for details in (all_candidate_details or [])],
            "candidate_total_times": [[d.get("total_seconds") for d in details] for details in (all_candidate_details or [])],
            "candidate_extraction_stopped": [[bool(d.get("extraction_timed_out")) for d in details] for details in (all_candidate_details or [])],
            "candidate_fit_stopped": [[bool(d.get("fit_stopped")) for d in details] for details in (all_candidate_details or [])],
            "best_score": scores[best_index] if best_index is not None else None,
            "best_params": dict(all_params[best_index]) if best_index is not None else None,
            "best_generation": int(generations_recorded[best_index]) if best_index is not None else None,
            "random_state": random_state,
            "rng_state": dict(rng_state) if rng_state is not None else None,
            "candidate_fidelity": [str(v) for v in (candidate_fidelity or [])],
            "candidate_metadata": [dict(m) for m in (candidate_metadata or [])],
            "cache_version": CACHE_VERSION,
            "cache_fingerprint": speed_cache_fingerprint(),
            "saved_at": time.time(),
        })
    except Exception as exc:
        warnings.warn(f"Evolution checkpoint write failed: {exc}", RuntimeWarning)


def format_evolution_candidate_parameters(
    generation: int,
    generations: int,
    candidate_index: int,
    population_size: int,
    candidate_params: Mapping[str, Any],
) -> str:
    """One greppable log line naming a GA candidate and all its parameters."""
    decoded_params = _decode_skopt_params(candidate_params)
    architecture = decoded_params.get("estimator__arch", decoded_params.get("arch"))
    candidate_name = f" | {architecture}" if architecture is not None else ""
    return (
        f"[GA gen {generation}/{generations} | cand {candidate_index}/{population_size}"
        f"{candidate_name}] params={json.dumps(decoded_params, default=str)}"
    )


def clip_seed_to_evolutionary_space(seed, space, rng):
    """Copy a Bayes candidate into the pruned evolutionary space."""
    clipped = {}
    for key, descriptor in space.items():
        value = seed.get(key) if isinstance(seed, Mapping) else None
        choices = getattr(descriptor, "choices", None)
        if choices is not None:
            if isinstance(value, list):
                value = tuple(value)
            clipped[key] = value if value in choices else descriptor.sample(rng)
        elif hasattr(descriptor, "lower") and hasattr(descriptor, "upper"):
            try:
                clipped[key] = type(descriptor.lower)(min(max(value, descriptor.lower), descriptor.upper))
            except (TypeError, ValueError):
                clipped[key] = descriptor.sample(rng)
        else:
            clipped[key] = value if value is not None else descriptor.sample(rng)
    return clipped


def nsga2_ranks(scores: Sequence[float], times: Sequence[float],
                variances: Sequence[float]) -> List[int]:
    """NSGA-II non-dominated ranks: maximise score, minimise time/variance."""
    count = len(scores)
    if PYMOO_AVAILABLE and count:
        objectives = np.column_stack([
            -np.asarray(scores, dtype=float),
            np.asarray(times, dtype=float),
            np.asarray(variances, dtype=float),
        ])
        fronts = NonDominatedSorting().do(objectives, only_non_dominated_front=False)
        pymoo_ranks = [0] * count
        for rank, front in enumerate(fronts):
            for index in front:
                pymoo_ranks[int(index)] = int(rank)
        return pymoo_ranks
    ranks = [0] * count
    remaining = list(range(count))
    rank = 0
    while remaining:
        front = []
        for index in remaining:
            dominated = False
            for other in remaining:
                if other == index:
                    continue
                no_worse = (float(scores[other]) >= float(scores[index])
                            and float(times[other]) <= float(times[index])
                            and float(variances[other]) <= float(variances[index]))
                strictly_better = (float(scores[other]) > float(scores[index])
                                   or float(times[other]) < float(times[index])
                                   or float(variances[other]) < float(variances[index]))
                if no_worse and strictly_better:
                    dominated = True
                    break
            if not dominated:
                front.append(index)
        for index in front:
            ranks[index] = rank
        remaining = [index for index in remaining if index not in front]
        rank += 1
    return ranks



def deap_nsga2_indices(scores: Sequence[float], times: Sequence[float],
                       variances: Sequence[float], count: int) -> Optional[List[int]]:
    """DEAP selNSGA2 ordering (score maximise, time/variance minimise), or None."""
    if not DEAP_AVAILABLE or not len(scores):
        return None
    if not hasattr(deap_creator, "CMIFitnessMulti"):
        deap_creator.create("CMIFitnessMulti", deap_base.Fitness, weights=(1.0, -1.0, -1.0))
    if not hasattr(deap_creator, "CMIIndividual"):
        deap_creator.create("CMIIndividual", list, fitness=deap_creator.CMIFitnessMulti)
    individuals = []
    for index in range(len(scores)):
        individual = deap_creator.CMIIndividual([index])
        individual.fitness.values = (float(scores[index]), float(times[index]), float(variances[index]))
        individuals.append(individual)
    selected = deap_tools.selNSGA2(individuals, k=min(int(count), len(individuals)))
    return [int(individual[0]) for individual in selected]


def architecture_name_from_params(params: Mapping[str, Any]) -> str:
    """Read architecture gene from candidate params."""
    decoded = _decode_skopt_params(params)
    return str(decoded.get("estimator__arch", decoded.get("arch", "unknown")))


class MultiBranchGASearchCV(BaseGASearchCV):
    """Genetic / Evolutionary hyperparameter search with hierarchical inactive-parameter caching."""

    def __init__(
        self,
        estimator: Any,
        param_space: Optional[Mapping[str, Any]] = None,
        cv: Any = None,
        scoring: Any = None,
        population_size: int = 10,
        generations: int = 2,
        tournament_size: int = 3,
        crossover_prob: float = 0.7,
        mutation_prob: float = 0.2,
        elitism: bool = True,
        refit: Any = True,
        random_state: int = 42,
        verbose: int = 1,
        error_score: float = -1.0,
        n_jobs: int = -1,
        *,
        param_grid: Optional[Mapping[str, Any]] = None,
        crossover_probability: Optional[float] = None,
        mutation_probability: Optional[float] = None,
        return_train_score: bool = True,
        initial_population: Optional[Sequence[Mapping[str, Any]]] = None,
        checkpoint_path: Optional[str] = None,
        ram_guard_min_available_gb: float = 2.0,
        elite_reevaluation_folds: int = 0,
        elite_reevaluation_count: int = 3,
        candidate_time_plot_dir: Optional[str] = None,
        multi_fidelity_enabled: bool = False,
        multi_fidelity_screen_folds: int = 1,
        multi_fidelity_promote_fraction: float = 0.5,
        multi_fidelity_exploration_fraction: float = 0.1,
        multi_fidelity_screen_epoch_fraction: float = 0.5,
        multi_fidelity_full_from_generation: Optional[int] = None,
        surrogate_enabled: bool = False,
        surrogate_start_generation: int = 3,
        surrogate_oversample_factor: int = 3,
        surrogate_exploration_fraction: float = 0.2,
        search_space_pruning_enabled: bool = False,
        search_space_pruning_start_generation: int = 4,
        search_space_pruning_keep_fraction: float = 0.5,
        resume_from_checkpoint: bool = False,
        island_speciation_enabled: bool = False,
        island_count: int = 3,
        migration_interval: int = 2,
        steady_state_replacement_fraction: float = 0.7,
        nsga2_enabled: bool = False,
        novelty_enabled: bool = False,
        elitism_count: int = 3,
        elite_species_top_count: int = 2,
        screen_fit_cap_seconds: Optional[float] = None,
        elite_fit_cap_seconds: Optional[float] = None,
        extraction_cap_seconds: Optional[float] = None,
    ):
        self.estimator = estimator
        self.checkpoint_path = checkpoint_path
        self.ram_guard_min_available_gb = ram_guard_min_available_gb
        self.elite_reevaluation_folds = elite_reevaluation_folds
        self.elite_reevaluation_count = elite_reevaluation_count
        self.candidate_time_plot_dir = candidate_time_plot_dir
        self.multi_fidelity_enabled = multi_fidelity_enabled
        self.multi_fidelity_screen_folds = multi_fidelity_screen_folds
        self.multi_fidelity_promote_fraction = multi_fidelity_promote_fraction
        self.multi_fidelity_exploration_fraction = multi_fidelity_exploration_fraction
        self.multi_fidelity_screen_epoch_fraction = multi_fidelity_screen_epoch_fraction
        self.multi_fidelity_full_from_generation = multi_fidelity_full_from_generation
        self.surrogate_enabled = surrogate_enabled
        self.surrogate_start_generation = surrogate_start_generation
        self.surrogate_oversample_factor = surrogate_oversample_factor
        self.surrogate_exploration_fraction = surrogate_exploration_fraction
        self.search_space_pruning_enabled = search_space_pruning_enabled
        self.search_space_pruning_start_generation = search_space_pruning_start_generation
        self.search_space_pruning_keep_fraction = search_space_pruning_keep_fraction
        self.resume_from_checkpoint = resume_from_checkpoint
        self.island_speciation_enabled = island_speciation_enabled
        self.island_count = island_count
        self.migration_interval = migration_interval
        self.steady_state_replacement_fraction = steady_state_replacement_fraction
        self.nsga2_enabled = nsga2_enabled
        self.novelty_enabled = novelty_enabled
        self.elitism_count = elitism_count
        self.elite_species_top_count = elite_species_top_count
        self.screen_fit_cap_seconds = screen_fit_cap_seconds
        self.elite_fit_cap_seconds = elite_fit_cap_seconds
        self.extraction_cap_seconds = extraction_cap_seconds
        self.initial_population = initial_population
        self.param_space = param_space if param_space is not None else param_grid
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_probability if crossover_probability is not None else crossover_prob
        self.mutation_prob = mutation_probability if mutation_probability is not None else mutation_prob
        self.crossover_probability = crossover_probability
        self.mutation_probability = mutation_probability
        self.elitism = elitism
        self.refit = refit
        self.random_state = random_state
        self.verbose = verbose
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.return_train_score = return_train_score

    def _sample_individual(self, space: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
        base = self.estimator.get_params(deep=True)
        for _ in range(25):
            cand = {k: v.sample(rng) for k, v in space.items()}
            if candidate_error(cand, base_params=base) is None:
                return cand
        return {k: v.sample(rng) for k, v in space.items()}

    def _crossover(self, p1: Mapping[str, Any], p2: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
        return {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in p1}

    def _mutate(self, ind: Mapping[str, Any], space: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
        out = dict(ind)
        m_prob = float(self.mutation_probability if self.mutation_probability is not None else self.mutation_prob)
        for k, desc in space.items():
            if rng.random() < m_prob:
                out[k] = desc.mutate(out[k], rng)
        return out

    def fit(self, X: pd.DataFrame, y: Any, groups: Optional[Any] = None):
        rng = np.random.default_rng(int(self.random_state or 42))
        raw_space = self.param_space if self.param_space is not None else self.param_grid
        space = prepare_evolutionary_space(raw_space)
        cv = self.cv or GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=int(self.random_state or 42))
        cv_splits = list(cv.split(X, y, groups))
        if not cv_splits:
            raise ValueError("Evolutionary search requires at least one CV split")
        base_params = self.estimator.get_params(deep=True)

        pop_size = max(2, int(self.population_size))
        n_gen = max(0, int(self.generations))
        seeds = list(self.initial_population or [])
        population = [clip_seed_to_evolutionary_space(seed, space, rng) for seed in seeds[:pop_size]]
        while len(population) < pop_size:
            population.append(self._sample_individual(space, rng))
        if self.verbose and seeds:
            print(f"[GA] seeded {len(population[:len(seeds)])} initial individuals from Bayes candidates", flush=True)
        novelty_enabled = bool(getattr(self, "novelty_enabled", False)) and NOVELTY_AVAILABLE
        if getattr(self, "novelty_enabled", False) and not NOVELTY_AVAILABLE:
            raise ImportError("novelty_evolution_utils is required for novelty_enabled")
        novelty_config = _novelty.NoveltyEvolutionConfig(
            tournament_size=max(1, int(self.tournament_size)),
            elite_count=max(0, int(getattr(self, "elitism_count", 3) or 0)),
            island_count=max(1, int(getattr(self, "island_count", 3) or 3)),
            migration_interval_generations=max(1, int(getattr(self, "migration_interval", 2) or 2)),
            base_mutation_rate=float(self.mutation_probability
                                     if self.mutation_probability is not None
                                     else self.mutation_prob),
        ) if novelty_enabled else None
        island_ids = (_novelty.assign_islands(population, novelty_config)
                      if novelty_enabled else [0] * len(population))
        mutation_rates = [float(novelty_config.base_mutation_rate)] * len(population) if novelty_enabled else []
        population_metadata: List[Dict[str, Any]] = []
        if novelty_enabled:
            for position, params in enumerate(population, start=1):
                population_metadata.append(_novelty.child_metadata(
                    0, position, [], island_ids[position - 1],
                    _novelty.species_key(params), mutation_rates[position - 1], []))
                population_metadata[-1]["operator"] = "seed" if position <= len(seeds) else "initial"
        metadata_by_position: Dict[Tuple[int, int], Dict[str, Any]] = {}
        novelty_by_generation: Dict[int, Dict[str, Any]] = {}
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_workers, parallel_folds, parallel_candidates = _gpu_parallel_plan(
            self.n_jobs, gpu_count, len(cv_splits))
        devices = tuple(f"cuda:{i}" for i in range(gpu_workers)) if gpu_count else ()
        if self.verbose and int(self.verbose) > 0:
            worker_label = f"{gpu_workers} GPU worker(s)" if gpu_count else "CPU"
            parallel_axis = "folds" if parallel_folds else "candidates" if parallel_candidates else "serially"
            print(f"[GA] evaluating {parallel_axis} with {worker_label}", flush=True)

        cache: Dict[str, Tuple[List[float], float, List[float], List[bool]]] = {}
        all_params: List[Dict[str, Any]] = []
        all_fold_scores: List[List[float]] = []
        all_times: List[float] = []
        all_fold_times: List[List[float]] = []
        all_fold_budget_stopped: List[List[bool]] = []
        all_candidate_details: List[List[Dict[str, Any]]] = []
        generations_recorded: List[int] = []
        candidate_indices_recorded: List[int] = []
        candidate_cached_recorded: List[bool] = []
        all_candidate_metadata: List[Dict[str, Any]] = []
        all_candidate_fidelity: List[str] = []
        # Checkpoint after every candidate, like Bayes: a kernel death
        # then loses at most the candidate that was running.
        checkpoint_path = self.checkpoint_path or os.environ.get("CMI_EVOLUTION_CHECKPOINT")
        if checkpoint_path is None and Path("/kaggle/working").exists():
            checkpoint_path = "/kaggle/working/evolution_checkpoint.json"
        self.checkpoint_path_ = checkpoint_path
        self.resumed_candidate_count_ = 0
        if getattr(self, "resume_from_checkpoint", False) and checkpoint_path:
            resumed = _read_bayes_checkpoint(str(checkpoint_path))
            if resumed and resumed.get("cache_version") == CACHE_VERSION:
                resumed_fidelities = resumed.get("candidate_fidelity", [])
                for resumed_index, (resumed_params, resumed_scores, resumed_time) in enumerate(zip(
                        resumed.get("params", []), resumed.get("fold_scores", []),
                        resumed.get("times", []))):
                    resumed_fidelity = (resumed_fidelities[resumed_index]
                                        if resumed_index < len(resumed_fidelities) else "full")
                    if (resumed_fidelity == "full" and resumed_scores
                            and float(np.mean(resumed_scores)) > float(self.error_score)):
                        resumed_key = _canonical_candidate_key(resumed_params, base_params=base_params)
                        cache[resumed_key + "|full|1.0|" + str(len(resumed_scores))] = (
                            [float(v) for v in resumed_scores], float(resumed_time or 0.0),
                            [float("nan")] * len(resumed_scores), [False] * len(resumed_scores),
                            [_model_timing_details(None) for _ in resumed_scores])
                        self.resumed_candidate_count_ += 1
                if self.verbose and self.resumed_candidate_count_:
                    print(f"[GA resume] loaded {self.resumed_candidate_count_} cached candidates from checkpoint", flush=True)

        def evaluate_pop(pop: List[Dict[str, Any]], gen_idx: int, splits=None,
                         fidelity: str = "full", record_indices="all",
                         epoch_fraction: float = 1.0, return_results: bool = False):
            active_splits = list(splits) if splits is not None else list(cv_splits)
            use_parallel_candidates = bool(parallel_candidates or (len(active_splits) == 1 and gpu_workers > 1))
            use_parallel_folds = bool(parallel_folds and len(active_splits) > 1)
            pending: Dict[str, Tuple[Dict[str, Any], List[int]]] = {}
            results: List[Optional[Tuple[List[float], float, List[float], List[bool]]]] = [None] * len(pop)
            cache_hits = [False] * len(pop)
            for cand_idx, cand in enumerate(pop, start=1):
                sig = (_canonical_candidate_key(cand, base_params=base_params)
                       + f"|{fidelity}|{float(epoch_fraction)}|{len(active_splits)}"
                       + f"|fitcap={getattr(self, 'screen_fit_cap_seconds', None)}"
                       + f"|extcap={getattr(self, 'extraction_cap_seconds', None)}")
                if sig in cache:
                    results[cand_idx - 1] = cache[sig]
                    cache_hits[cand_idx - 1] = True
                elif sig in pending:
                    pending[sig][1].append(cand_idx - 1)
                    cache_hits[cand_idx - 1] = True
                else:
                    eval_cand = dict(cand)
                    if getattr(self, "screen_fit_cap_seconds", None) is not None:
                        eval_cand["estimator__max_candidate_seconds"] = float(self.screen_fit_cap_seconds)
                    if getattr(self, "extraction_cap_seconds", None) is not None:
                        eval_cand["estimator__max_extraction_seconds"] = float(self.extraction_cap_seconds)
                    if float(epoch_fraction) < 1.0:
                        for epoch_key in ("estimator__epochs", "epochs"):
                            epoch_value = eval_cand.get(epoch_key, base_params.get(epoch_key))
                            if epoch_value is not None:
                                eval_cand[epoch_key] = max(1, int(math.ceil(float(epoch_value) * float(epoch_fraction))))
                        for cap_key in ("estimator__max_candidate_seconds", "max_candidate_seconds"):
                            cap_value = eval_cand.get(cap_key, base_params.get(cap_key))
                            if cap_value is not None:
                                eval_cand[cap_key] = float(cap_value) * float(epoch_fraction)
                    pending[sig] = (eval_cand, [cand_idx - 1])

            if self.verbose and int(self.verbose) > 0:
                for cand_idx, cand in enumerate(pop, start=1):
                    print(
                        format_evolution_candidate_parameters(
                            gen_idx, n_gen, cand_idx, len(pop), cand),
                        flush=True,
                    )

            pending_items = list(pending.items())
            if use_parallel_candidates and pending_items:
                # Single-split searches evaluate candidates in parallel;
                # folds-parallel searches (Keith: keep two folds parallel)
                # take the sequential-candidate path below and checkpoint
                # as each candidate finishes.
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(gpu_workers, len(pending_items))) as executor:
                    futures = [
                        executor.submit(
                            _evaluate_candidate_cv,
                            self.estimator, cand, X, y, groups, cv, self.scoring,
                            error_score=float(self.error_score),
                            device_override=devices[index % gpu_workers],
                            fold_splits=active_splits,
                        )
                        for index, (_, (cand, _)) in enumerate(pending_items)
                    ]
                    evaluated = [future.result() for future in futures]
                for (sig, (_, indices)), result in zip(pending_items, evaluated):
                    if float(np.mean(result[0])) > float(self.error_score):  # never cache failures
                        cache[sig] = result
                    for index in indices:
                        results[index] = result
            else:
                for sig, (cand, indices) in pending_items:
                    first_index = indices[0]
                    _guard_ram_before_candidate(
                        f"gen {gen_idx}/{n_gen} cand {first_index + 1}/{len(pop)}",
                        min_available_gb=float(self.ram_guard_min_available_gb),
                    )
                    result = _evaluate_candidate_cv(
                        self.estimator, cand, X, y, groups, cv, self.scoring,
                        error_score=float(self.error_score),
                        device_override=devices[0] if devices and not use_parallel_folds else None,
                        fold_splits=active_splits,
                        fold_devices=devices if use_parallel_folds else None,
                    )
                    if float(np.mean(result[0])) > float(self.error_score):  # never cache failures
                        cache[sig] = result
                    for index in indices:
                        results[index] = result
                    # Record + checkpoint this candidate now, before the
                    # next one starts. Cached positions before it record
                    # first so all_params stays in population order.
                    if record_indices is not None:
                        for earlier_index in range(first_index):
                            if results[earlier_index] is not None:
                                record_candidate(gen_idx, pop, results, cache_hits, earlier_index,
                                                 record_index=(earlier_index if record_indices == "all" else record_indices[earlier_index]),
                                                 fidelity=fidelity, population_size=len(pop) if record_indices == "all" else pop_size)
                        record_candidate(gen_idx, pop, results, cache_hits, first_index,
                                         record_index=(first_index if record_indices == "all" else record_indices[first_index]),
                                         fidelity=fidelity, population_size=len(pop) if record_indices == "all" else pop_size)

            means: List[float] = []
            for cand_idx in range(1, len(pop) + 1):
                if record_indices is None:
                    mean_sc = float(np.mean(results[cand_idx - 1][0]))
                else:
                    mean_sc = record_candidate(
                        gen_idx, pop, results, cache_hits, cand_idx - 1,
                        record_index=(cand_idx - 1 if record_indices == "all" else record_indices[cand_idx - 1]),
                        fidelity=fidelity,
                        population_size=len(pop) if record_indices == "all" else pop_size)
                means.append(mean_sc)
            if self.verbose and int(self.verbose) > 0:
                generation_delta = {}
                for details in all_candidate_details:
                    for detail in details:
                        for key, value in (detail.get("cache_stats_delta") or {}).items():
                            generation_delta[key] = generation_delta.get(key, 0) + int(value)
                print(f"[GA gen {gen_idx} cache] {format_speed_cache_delta(generation_delta)} {_format_ram_status()}", flush=True)
            plot_dir = self.candidate_time_plot_dir or ("/kaggle/working" if Path("/kaggle/working").exists() else None)
            if plot_dir and record_indices is not None:
                try:
                    from fold_time_utils import plot_candidate_time_distributions
                    extraction_values = [d.get("extraction_seconds") for details in all_candidate_details for d in details]
                    fit_values = [d.get("fit_seconds") for details in all_candidate_details for d in details]
                    total_values = [d.get("total_seconds") for details in all_candidate_details for d in details]
                    if any(v is not None and np.isfinite(v) for v in extraction_values) and any(v is not None and np.isfinite(v) for v in fit_values):
                        plot_candidate_time_distributions(extraction_values, fit_values, total_values,
                            [bool(d.get("extraction_timed_out")) for details in all_candidate_details for d in details],
                            [bool(d.get("fit_stopped")) for details in all_candidate_details for d in details], plot_dir)
                except Exception as exc:
                    warnings.warn(f"Candidate time plots failed: {exc}", RuntimeWarning)
            if return_results:
                return means, results, cache_hits
            return means

        def evaluate_pop_staged(pop: List[Dict[str, Any]], gen_idx: int) -> List[float]:
            screen_folds = max(1, int(getattr(self, "multi_fidelity_screen_folds", 1) or 1))
            if not getattr(self, "multi_fidelity_enabled", False) or len(cv_splits) <= screen_folds:
                return evaluate_pop(pop, gen_idx)
            full_from_generation = getattr(self, "multi_fidelity_full_from_generation", None)
            if full_from_generation is not None and gen_idx >= int(full_from_generation):
                if self.verbose and int(self.verbose) > 0:
                    print(f"[GA gen {gen_idx} multi-fidelity] full {len(cv_splits)}-fold generation", flush=True)
                return evaluate_pop(pop, gen_idx)
            screen_means, screen_results, screen_cache_hits = evaluate_pop(
                pop, gen_idx, splits=cv_splits[:screen_folds], fidelity="screen",
                record_indices=None,
                epoch_fraction=float(getattr(self, "multi_fidelity_screen_epoch_fraction", 0.5) or 0.5),
                return_results=True)
            promoted = [] if full_from_generation is not None else promoted_candidate_indices(
                screen_means,
                promote_fraction=float(getattr(self, "multi_fidelity_promote_fraction", 0.5) or 0.5),
                exploration_fraction=float(getattr(self, "multi_fidelity_exploration_fraction", 0.0) or 0.0),
                rng=rng)
            if self.verbose and int(self.verbose) > 0:
                plan = staged_fold_plan(len(pop), len(cv_splits), screen_folds,
                                        float(getattr(self, "multi_fidelity_promote_fraction", 0.5) or 0.5))
                print(f"[GA gen {gen_idx} multi-fidelity] screen {screen_folds} fold, promoted {promoted} "
                      f"full_from_generation={full_from_generation} fits {plan['staged_fits']}/{plan['full_fits']}", flush=True)
            fitness = list(screen_means)
            promoted_pop = [pop[index] for index in promoted]
            promoted_means = evaluate_pop(promoted_pop, gen_idx, fidelity="full",
                                          record_indices=promoted)
            for index, mean_score in zip(promoted, promoted_means):
                fitness[index] = mean_score
            for index in range(len(pop)):
                if index in promoted:
                    continue
                fold_scores, elapsed, fold_times, fold_stopped, fold_details = screen_results[index]
                expanded_scores = [float(fold_scores[i % len(fold_scores)]) for i in range(len(cv_splits))]
                expanded_result = (expanded_scores, float(elapsed),
                                   list(fold_times) + [float("nan")] * (len(cv_splits) - len(fold_times)),
                                   list(fold_stopped) + [False] * (len(cv_splits) - len(fold_stopped)),
                                   list(fold_details) + [_model_timing_details(None)] * (len(cv_splits) - len(fold_details)))
                record_candidate(gen_idx, pop, [expanded_result if i == index else None for i in range(len(pop))],
                                 screen_cache_hits, index, record_index=index,
                                 fidelity="screen_only", population_size=len(pop))
            return fitness

        recorded_positions = set()

        def record_candidate(gen_idx, pop, results, cache_hits, index, record_index=None, fidelity="full", population_size=None):
            """Append one candidate to results, print RAM, checkpoint.

            Idempotent per (generation, position): the sequential path
            records each candidate as it finishes, the final sweep then
            only records cached/duplicate positions not yet recorded.
            Returns the candidate mean score either way.
            """
            result = results[index]
            if result is None:
                raise RuntimeError("Evolutionary candidate evaluation produced no result")
            fold_scores, elapsed, fold_times, fold_budget_stopped, fold_details = result
            candidate_status = "scored"
            if novelty_enabled and any(bool(d.get("extraction_timed_out")) for d in fold_details):
                # Capped extraction is censored, never a -1 failure score.
                fold_scores = [float("nan")] * len(fold_scores)
                candidate_status = "censored_extraction_cap"
            elif any(bool(d.get("fit_stopped")) for d in fold_details):
                candidate_status = "censored_fit_cap"
            mean_sc = float(np.nanmean(fold_scores)) if len(fold_scores) else float("nan")
            recorded_index = int(index if record_index is None else record_index)
            position = (gen_idx, recorded_index)
            if position in recorded_positions:
                return mean_sc
            recorded_positions.add(position)
            cand = pop[index]
            cached_hit = cache_hits[index]
            decoded = _decode_skopt_params(cand)
            all_params.append(decoded)
            all_fold_scores.append(fold_scores)
            all_times.append(elapsed)
            generations_recorded.append(int(gen_idx))
            candidate_indices_recorded.append(int(recorded_index + 1))
            candidate_cached_recorded.append(bool(cached_hit))
            all_candidate_fidelity.append(str(fidelity))
            sidecar_metadata = dict(metadata_by_position.get((int(gen_idx), int(recorded_index)), {}))
            sidecar_metadata.update(
                {"generation": int(gen_idx), "position": int(recorded_index + 1),
                 "cached": bool(cached_hit), "fidelity": str(fidelity),
                 "status": candidate_status,
                 "extraction_fingerprint": extraction_cache_fingerprint(decoded)}
            )
            all_candidate_metadata.append(sidecar_metadata)
            # Cached elites were not re-evaluated this generation;
            # NaN keeps the fold-time graph counting each real fold once.
            if cached_hit:
                all_fold_times.append([float("nan")] * len(fold_times))
                all_fold_budget_stopped.append([False] * len(fold_times))
                all_candidate_details.append([_model_timing_details(None) for _ in fold_times])
            else:
                all_fold_times.append(fold_times)
                all_fold_budget_stopped.append(fold_budget_stopped)
                all_candidate_details.append(fold_details)
            _save_evolution_checkpoint(
                checkpoint_path, generations_recorded, candidate_indices_recorded,
                all_params, all_fold_scores, all_times, all_fold_times,
                int(self.random_state or 42), all_candidate_details,
                candidate_cached=candidate_cached_recorded,
                rng_state=rng.bit_generator.state,
                candidate_fidelity=all_candidate_fidelity,
                candidate_metadata=all_candidate_metadata,
            )
            if self.verbose and int(self.verbose) > 0:
                tag = " (cached)" if cached_hit else ""
                print(
                    f"[GA gen {gen_idx}/{n_gen} | cand {recorded_index + 1}/{population_size or len(pop)}] "
                    f"cv_score={mean_sc:.4f} ({elapsed:.1f}s){tag}",
                    flush=True,
                )
                print(
                    f"[RAM gen {gen_idx}/{n_gen} | cand {recorded_index + 1}/{population_size or len(pop)}] "
                    f"{_format_ram_status()}",
                    flush=True,
                )
                if fold_details:
                    detail = fold_details[0]
                    print(f"[candidate time] t_extract={detail.get('extraction_seconds')}s t_fit={detail.get('fit_seconds')}s t_total={detail.get('total_seconds')}s {format_speed_cache_delta(detail.get('cache_stats_delta') or {})}", flush=True)
            return mean_sc

        def register_and_annotate_generation(gen_idx, current_population, current_fitness):
            for position, metadata in enumerate(population_metadata):
                metadata_by_position[(int(gen_idx), position)] = metadata
            if not novelty_enabled:
                return None
            archive_params = all_params[:-len(current_population)] if len(all_params) >= len(current_population) else []
            novelty_values = _novelty.novelty_scores(
                current_population, archive_params, novelty_config, space=space)
            current_times = [float(v) if np.isfinite(v) else 1e9
                             for v in all_times[-len(current_population):]]
            current_variances = []
            for details in all_candidate_details[-len(current_population):]:
                subject_variance = details[0].get("subject_score_variance") if details else None
                current_variances.append(
                    float(subject_variance) if subject_variance is not None
                    and np.isfinite(subject_variance) else 1e9)
            selection_fitness = [float(v) if np.isfinite(v) else -1e9 for v in current_fitness]
            objective_ranks = nsga2_ranks(selection_fitness, current_times, current_variances)
            scores = _novelty.selection_scores(
                current_population, selection_fitness, novelty_values,
                objective_ranks, gen_idx, novelty_config)
            fitness_weight, novelty_weight = _novelty.blend_weights(gen_idx, novelty_config)
            for position, metadata in enumerate(population_metadata):
                metadata.update({
                    "novelty_score": float(novelty_values[position]),
                    "blended_score": float(scores.blended_score[position]),
                    "fitness_percentile": float(scores.fitness_percentile[position]),
                    "novelty_percentile": float(scores.novelty_percentile[position]),
                    "sharing_penalty": float(scores.sharing_penalty[position]),
                    "nsga2_rank": int(objective_ranks[position]),
                    "raw_score": float(current_fitness[position]),
                })
            for metadata, recorded in zip(population_metadata,
                                          all_candidate_metadata[-len(current_population):]):
                recorded.update(metadata)
            novelty_by_generation[int(gen_idx)] = {
                "scores": scores, "novelty": novelty_values,
                "objective_ranks": objective_ranks,
                "selection_fitness": selection_fitness,
            }
            finite_fitness = [float(v) for v in current_fitness if np.isfinite(v)]
            censored_count = sum(
                1 for m in all_candidate_metadata[-len(current_population):]
                if str(m.get("status", "")).startswith("censored"))
            if self.verbose and int(self.verbose) > 0:
                print(f"[GA gen {gen_idx} novelty] blend fitness={fitness_weight} "
                      f"novelty={novelty_weight} best={max(finite_fitness) if finite_fitness else float('nan'):.4f} "
                      f"mean={float(np.mean(finite_fitness)) if finite_fitness else float('nan'):.4f} "
                      f"mean_novelty={float(np.mean(novelty_values)):.4f} censored={censored_count} "
                      f"species={len({_novelty.species_key(params) for params in current_population})}",
                      flush=True)
                for metadata in population_metadata:
                    print("[CandidateRecord] " + json.dumps(metadata, default=str), flush=True)
            if checkpoint_path:
                _save_evolution_checkpoint(
                    checkpoint_path, generations_recorded, candidate_indices_recorded,
                    all_params, all_fold_scores, all_times, all_fold_times,
                    int(self.random_state or 42), all_candidate_details,
                    candidate_cached=candidate_cached_recorded,
                    rng_state=rng.bit_generator.state,
                    candidate_fidelity=all_candidate_fidelity,
                    candidate_metadata=all_candidate_metadata)
                checkpoint_file = Path(str(checkpoint_path))
                generation_snapshot = checkpoint_file.with_name(
                    f"evolution_checkpoint_gen{int(gen_idx):02d}.json")
                try:
                    shutil.copyfile(checkpoint_file, generation_snapshot)
                except Exception as exc:
                    warnings.warn(f"Generation checkpoint snapshot failed: {exc}", RuntimeWarning)
            return scores

        for position, metadata in enumerate(population_metadata):
            metadata_by_position[(0, position)] = metadata
        fitness = evaluate_pop_staged(population, 0)
        register_and_annotate_generation(0, population, fitness)
        c_prob = float(self.crossover_probability if self.crossover_probability is not None else self.crossover_prob)
        search_space_pruned = False
        for gen_i in range(1, n_gen + 1):
            if (getattr(self, "search_space_pruning_enabled", False) and not search_space_pruned
                    and gen_i >= int(getattr(self, "search_space_pruning_start_generation", 4) or 4)
                    and all_params):
                space = prune_search_space(
                    space, all_params,
                    [float(np.mean(scores)) for scores in all_fold_scores],
                    keep_fraction=float(getattr(self, "search_space_pruning_keep_fraction", 0.5) or 0.5))
                search_space_pruned = True
                if self.verbose and int(self.verbose) > 0:
                    print(f"[GA gen {gen_i}] search space pruned around best historical candidates", flush=True)
            if novelty_enabled:
                generation_state = novelty_by_generation[gen_i - 1]
                selection = generation_state["scores"]
                objective_ranks = generation_state["objective_ranks"]
                selection_fitness = generation_state["selection_fitness"]
                next_population: List[Dict[str, Any]] = []
                next_metadata: List[Dict[str, Any]] = []
                next_island_ids: List[int] = []
                next_mutation_rates: List[float] = []
                for elite_index in _novelty.elite_indices(selection, island_ids, novelty_config):
                    slot = len(next_population) + 1
                    next_population.append(dict(population[elite_index]))
                    elite_metadata = _novelty.child_metadata(
                        gen_i, slot, [population_metadata[elite_index]["candidate_id"]],
                        island_ids[elite_index],
                        _novelty.species_key(population[elite_index]),
                        mutation_rates[elite_index], [])
                    elite_metadata["operator"] = "elite_carry"
                    next_metadata.append(elite_metadata)
                    next_island_ids.append(int(island_ids[elite_index]))
                    next_mutation_rates.append(float(mutation_rates[elite_index]))
                migration = _novelty.migration_plan(
                    selection, island_ids, gen_i, novelty_config)
                migration_by_target = {entry["to_island"]: entry for entry in migration}
                migrated_targets = set()
                while len(next_population) < pop_size:
                    slot = len(next_population) + 1
                    child_island = (slot - 1) % novelty_config.island_count
                    if child_island in migration_by_target and child_island not in migrated_targets:
                        entry = migration_by_target[child_island]
                        source_index = int(entry["source_index"])
                        child = dict(population[source_index])
                        child_rate = float(mutation_rates[source_index])
                        child_metadata = _novelty.child_metadata(
                            gen_i, slot,
                            [population_metadata[source_index]["candidate_id"]],
                            child_island, _novelty.species_key(child), child_rate, [],
                            migrated_from_island=int(entry["from_island"]))
                        child_metadata["operator"] = "migration"
                        migrated_targets.add(child_island)
                    else:
                        island_pool = _novelty.island_pool(island_ids, child_island) or list(range(len(population)))
                        parent_one_index = _novelty.tournament_winner(
                            island_pool, selection, selection_fitness,
                            objective_ranks, rng, novelty_config)
                        species_pool = _novelty.same_species_pool(
                            population, island_ids, parent_one_index)
                        parent_two_pool = species_pool if len(species_pool) >= 2 else island_pool
                        parent_two_index = _novelty.tournament_winner(
                            parent_two_pool, selection, selection_fitness,
                            objective_ranks, rng, novelty_config)
                        crossed = bool(rng.random() < float(
                            self.crossover_probability
                            if self.crossover_probability is not None else self.crossover_prob))
                        if crossed:
                            child = _novelty.uniform_crossover(
                                population[parent_one_index],
                                population[parent_two_index], rng)
                            parent_ids = [population_metadata[parent_one_index]["candidate_id"],
                                          population_metadata[parent_two_index]["candidate_id"]]
                            child_rate = _novelty.inherit_mutation_rate(
                                mutation_rates[parent_one_index],
                                mutation_rates[parent_two_index], rng, novelty_config)
                        else:
                            child = dict(population[parent_one_index])
                            parent_ids = [population_metadata[parent_one_index]["candidate_id"]]
                            child_rate = _novelty.adapt_mutation_rate(
                                mutation_rates[parent_one_index], rng, novelty_config)
                        child = _novelty.mutate_params(
                            child, space, child_rate, rng, novelty_config)
                        child, repairs = _novelty.repair_params(
                            child, space, rng, novelty_config)
                        child_metadata = _novelty.child_metadata(
                            gen_i, slot, parent_ids, child_island,
                            _novelty.species_key(child), child_rate, repairs)
                        child_metadata["operator"] = (
                            "crossover_mutation" if crossed else "mutation")
                    next_population.append(child)
                    next_metadata.append(child_metadata)
                    next_island_ids.append(int(child_island))
                    next_mutation_rates.append(float(child_rate))
                population = next_population
                population_metadata = next_metadata
                island_ids = next_island_ids
                mutation_rates = next_mutation_rates
                for position, metadata in enumerate(population_metadata):
                    metadata_by_position[(int(gen_i), position)] = metadata
                if self.verbose and int(self.verbose) > 0:
                    print(f"[GA gen {gen_i} novelty] elites={novelty_config.elite_count} "
                          f"migration={migration} mean_mutation_rate="
                          f"{float(np.mean(mutation_rates)):.3f}", flush=True)
                fitness = evaluate_pop_staged(population, gen_i)
                register_and_annotate_generation(gen_i, population, fitness)
                continue
            next_pop: List[Dict[str, Any]] = []
            strategy_enabled = bool(getattr(self, "island_speciation_enabled", False)
                                    or getattr(self, "nsga2_enabled", False))
            current_times = [float(value) if np.isfinite(value) else 1e9
                             for value in all_times[-len(population):]]
            current_variances = [float(np.var(scores)) if scores else 1e9
                                 for scores in all_fold_scores[-len(population):]]
            objective_ranks = (nsga2_ranks(fitness, current_times, current_variances)
                               if getattr(self, "nsga2_enabled", False)
                               else [0] * len(population))
            ranked_indices = sorted(range(len(population)),
                                    key=lambda index: (objective_ranks[index], -float(fitness[index])))
            if strategy_enabled and getattr(self, "nsga2_enabled", False):
                deap_order = deap_nsga2_indices(fitness, current_times, current_variances, len(population))
                if deap_order:
                    ranked_indices = deap_order + [index for index in ranked_indices if index not in deap_order]
            if strategy_enabled and population:
                # Speciation: retain the best individual of each architecture.
                retained_indices: List[int] = []
                seen_architectures = set()
                for index in ranked_indices:
                    architecture = architecture_name_from_params(population[index])
                    if architecture not in seen_architectures:
                        seen_architectures.add(architecture)
                        retained_indices.append(index)
                # Steady-state: retain the best fraction, replace the rest with children.
                replacement_fraction = float(getattr(self, "steady_state_replacement_fraction", 0.7) or 0.7)
                retained_target = max(len(retained_indices),
                                      int(round(pop_size * (1.0 - replacement_fraction))))
                for index in ranked_indices:
                    if len(retained_indices) >= retained_target:
                        break
                    if index not in retained_indices:
                        retained_indices.append(index)
                next_pop.extend(dict(population[index]) for index in retained_indices[:pop_size])
                if self.verbose and int(self.verbose) > 0:
                    print(f"[GA gen {gen_i} strategy] island/speciation/steady-state/NSGA-II "
                          f"retained={retained_indices} ranks={objective_ranks}", flush=True)
            elif self.elitism and len(population):
                best_i = int(np.argmax(fitness))
                next_pop.append(dict(population[best_i]))
            needed_children = pop_size - len(next_pop)
            surrogate_active = bool(
                getattr(self, "surrogate_enabled", False)
                and gen_i >= int(getattr(self, "surrogate_start_generation", 3) or 3)
                and len(all_params) >= 8)
            target_children = needed_children * max(1, int(getattr(self, "surrogate_oversample_factor", 3) or 3)) if surrogate_active else needed_children
            generated_children: List[Dict[str, Any]] = []
            while len(generated_children) < target_children:
                child_index = len(generated_children)
                if strategy_enabled:
                    island_count = max(1, int(getattr(self, "island_count", 3) or 3))
                    island = child_index % island_count
                    island_pool = [index for index in range(len(population))
                                   if index % island_count == island] or list(range(len(population)))
                    t_size = min(len(island_pool), max(2, int(self.tournament_size)))
                    tournament = list(rng.choice(island_pool, size=t_size, replace=False))
                    parent1_index = min(tournament,
                                        key=lambda index: (objective_ranks[index], -float(fitness[index])))
                    migration_interval = max(1, int(getattr(self, "migration_interval", 2) or 2))
                    if gen_i % migration_interval == 0 and child_index < island_count:
                        neighbour_pool = [index for index in range(len(population))
                                          if index % island_count == (island + 1) % island_count]
                        parent2_index = min(neighbour_pool or island_pool,
                                            key=lambda index: (objective_ranks[index], -float(fitness[index])))
                    else:
                        parent1_architecture = architecture_name_from_params(population[parent1_index])
                        species_pool = [index for index in island_pool
                                        if architecture_name_from_params(population[index]) == parent1_architecture]
                        parent_pool = species_pool if len(species_pool) >= 2 else island_pool
                        t_size = min(len(parent_pool), max(2, int(self.tournament_size)))
                        tournament = list(rng.choice(parent_pool, size=t_size, replace=False))
                        parent2_index = min(tournament,
                                            key=lambda index: (objective_ranks[index], -float(fitness[index])))
                    p1 = population[int(parent1_index)]
                    p2 = population[int(parent2_index)]
                else:
                    t_size = min(len(population), max(2, int(self.tournament_size)))
                    idx1 = rng.choice(len(population), size=t_size, replace=False)
                    p1 = population[int(idx1[int(np.argmax([fitness[i] for i in idx1]))])]
                    idx2 = rng.choice(len(population), size=t_size, replace=False)
                    p2 = population[int(idx2[int(np.argmax([fitness[i] for i in idx2]))])]
                child = self._crossover(p1, p2, rng) if rng.random() < c_prob else dict(p1)
                child = self._mutate(child, space, rng)
                generated_children.append(child)
            if surrogate_active:
                generated_children = select_surrogate_offspring(
                    generated_children, all_params,
                    [float(np.mean(scores)) for scores in all_fold_scores],
                    keep_count=needed_children,
                    exploration_fraction=float(getattr(self, "surrogate_exploration_fraction", 0.2) or 0.2),
                    rng=rng)
            next_pop.extend(generated_children[:needed_children])
            population = next_pop
            fitness = evaluate_pop_staged(population, gen_i)

        # Elite re-evaluation (Keith, 29 Dec): search fitness is cheap
        # (1 fold), so re-score the top distinct elites on more folds
        # before the final pick. Logged separately from search fitness;
        # the elite winner, not the 1-fold winner, is refit.
        self.elite_reevaluation_results_ = []
        elite_winner_index = None
        elite_folds = int(self.elite_reevaluation_folds or 0)
        has_screen_only = any(fidelity == "screen_only" for fidelity in all_candidate_fidelity)
        if elite_folds >= 2 and all_params and (elite_folds > len(cv_splits) or has_screen_only):
            search_means = [float(np.nanmean(scores)) if len(scores) else float("nan")
                            for scores in all_fold_scores]
            ranked = sorted(
                (i for i in range(len(all_params)) if np.isfinite(search_means[i])),
                key=lambda i: search_means[i], reverse=True)
            elite_indices: List[int] = []
            elite_selection_reasons: Dict[int, str] = {}
            seen_keys = set()
            for index in ranked:
                key = _canonical_candidate_key(all_params[index], base_params=base_params)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                elite_indices.append(index)
                elite_selection_reasons[index] = "top12" if novelty_enabled else "top"
                if len(elite_indices) >= max(1, int(self.elite_reevaluation_count or 1)):
                    break
            if novelty_enabled and int(getattr(self, "elite_species_top_count", 0) or 0) > 0:
                species_counts: Dict[Tuple[str, str], int] = {}
                for index in ranked:
                    species = _novelty.species_key(all_params[index])
                    if species_counts.get(species, 0) >= int(self.elite_species_top_count):
                        continue
                    species_counts[species] = species_counts.get(species, 0) + 1
                    if index in elite_indices:
                        continue
                    key = _canonical_candidate_key(all_params[index], base_params=base_params)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    elite_indices.append(index)
                    elite_selection_reasons[index] = f"species_top{int(self.elite_species_top_count)}:{species[0]}|{species[1]}"
                if self.verbose and int(self.verbose) > 0:
                    print(f"[Elite re-evaluation] top{int(self.elite_reevaluation_count or 1)} "
                          f"+ top{int(self.elite_species_top_count)} per species = "
                          f"{len(elite_indices)} elites", flush=True)
            n_groups = int(pd.Series(groups).nunique()) if groups is not None else 0
            if groups is not None and n_groups >= elite_folds:
                elite_splits = list(GroupKFold(n_splits=elite_folds).split(X, y, groups))
            else:
                elite_splits = list(KFold(n_splits=elite_folds, shuffle=True,
                                          random_state=int(self.random_state or 42)).split(X, y))
            for rank, index in enumerate(elite_indices, start=1):
                _guard_ram_before_candidate(
                    f"elite re-evaluation {rank}/{len(elite_indices)}",
                    min_available_gb=float(self.ram_guard_min_available_gb),
                )
                if self.verbose and int(self.verbose) > 0:
                    print(
                        f"[Elite re-evaluation {rank}/{len(elite_indices)}] candidate "
                        f"{index + 1} search_score={search_means[index]:.4f} "
                        f"({len(cv_splits)} fold) -> re-scoring on {elite_folds} folds",
                        flush=True,
                    )
                elite_params = dict(all_params[index])
                if getattr(self, "elite_fit_cap_seconds", None) is not None:
                    elite_params["estimator__max_candidate_seconds"] = float(self.elite_fit_cap_seconds)
                if getattr(self, "extraction_cap_seconds", None) is not None:
                    elite_params["estimator__max_extraction_seconds"] = float(self.extraction_cap_seconds)
                elite_cache_key = (_canonical_candidate_key(elite_params, base_params=base_params)
                                   + f"|full|1.0|{elite_folds}")
                if elite_folds == len(cv_splits) and elite_cache_key in cache:
                    fold_scores, elapsed, _, _, _ = cache[elite_cache_key]
                    if self.verbose and int(self.verbose) > 0:
                        print(f"[Elite re-evaluation {rank}/{len(elite_indices)}] cached full result", flush=True)
                else:
                    fold_scores, elapsed, _, _, _ = _evaluate_candidate_cv(
                        self.estimator, elite_params, X, y, groups, cv, self.scoring,
                        error_score=float(self.error_score),
                        fold_splits=elite_splits,
                        fold_devices=devices if len(devices) > 1 else None,
                    )
                elite_mean = float(np.mean(fold_scores))
                self.elite_reevaluation_results_.append({
                    "candidate_index": int(index),
                    "search_score": search_means[index],
                    "search_folds": len(cv_splits),
                    "elite_fold_scores": [float(v) for v in fold_scores],
                    "elite_mean_score": elite_mean,
                    "elite_folds": elite_folds,
                    "elapsed_seconds": float(elapsed),
                    "params": dict(all_params[index]),
                    "selection_reason": elite_selection_reasons.get(index, "top"),
                    "candidate_id": (all_candidate_metadata[index].get("candidate_id")
                                     if index < len(all_candidate_metadata) else None),
                })
                if self.verbose and int(self.verbose) > 0:
                    print(
                        f"[Elite re-evaluation {rank}/{len(elite_indices)}] candidate "
                        f"{index + 1} elite_score={elite_mean:.4f} over {elite_folds} folds "
                        f"fold_scores={[round(float(v), 4) for v in fold_scores]}",
                        flush=True,
                    )
            if self.elite_reevaluation_results_:
                winner = max(self.elite_reevaluation_results_,
                             key=lambda row: row["elite_mean_score"])
                elite_winner_index = int(winner["candidate_index"])
                self.elite_best_score_ = float(winner["elite_mean_score"])
                if self.verbose and int(self.verbose) > 0:
                    print(
                        f"[Elite re-evaluation] final pick candidate "
                        f"{elite_winner_index + 1} elite_score={self.elite_best_score_:.4f} "
                        f"over {elite_folds} folds (separate from search fitness)",
                        flush=True,
                    )

        original_refit = self.refit
        if elite_winner_index is not None and original_refit and not callable(original_refit):
            self.refit = False  # refit elite winner below, not 1-fold winner
        try:
            result = _finalize_search_results(
                self, all_params, all_fold_scores, all_times, X, y,
                all_fold_times=all_fold_times,
                all_fold_budget_stopped=all_fold_budget_stopped,
                all_candidate_details=all_candidate_details,
                all_candidate_metadata=all_candidate_metadata,
            )
        finally:
            self.refit = original_refit
        if elite_winner_index is not None:
            self.search_best_score_ = float(self.best_score_)
            self.best_index_ = int(elite_winner_index)
            self.best_params_ = dict(all_params[elite_winner_index])
            self.best_score_ = float(self.elite_best_score_)
            if original_refit and not callable(original_refit):
                self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_)
                self.best_estimator_.fit(X, y)
        return result

# Inherits predict / predict_proba / score from BaseSearchCV via BaseGASearchCV
GASearchCV = MultiBranchGASearchCV
HierarchicalGASearchCV = MultiBranchGASearchCV


# Point 6 GPU-pinned scheduling is shared by grid, Bayesian, and evolutionary search.


def _bayes_space_preflight(
    keys: Sequence[str],
    dimensions: Sequence[Any],
    reference_point: Sequence[Any],
    base_params: Mapping[str, Any],
) -> List[str]:
    """List categorical choices that are invalid against the reference point.

    v35 root cause: the notebook ``acc_modes`` space offered 32 combos of
    raw/smoothed/velocity/displacement/jerk while the extractor only accepts
    {raw, linear, jerk}; 28/32 categories were invalid before CV and each
    silently consumed one of the 37 Bayes iterations as a 0.0s -1.  Swapping
    each multi-choice category into the (valid) reference point surfaces such
    vocabulary mismatches up front.  A category flagged here can still be
    valid in combination with other non-reference choices (cross-constraints),
    so this reports rather than prunes; the ask loop in ``fit`` is what
    guarantees invalid proposals never spend the evaluation budget.
    """
    problems: List[str] = []
    reference = _decode_skopt_params(dict(zip(keys, reference_point)))
    ref_err = candidate_error(reference, base_params=base_params)
    if ref_err is not None:
        problems.append(f"reference/initial point is invalid: {ref_err}")
    for key, dim in zip(keys, dimensions):
        categories = getattr(dim, "categories", None)
        if not categories or len(categories) < 2:
            continue
        for category in categories:
            trial = dict(reference)
            trial[key] = _decode_skopt_params({key: category})[key]
            err = candidate_error(trial, base_params=base_params)
            if err is not None:
                problems.append(f"{key}={category!r}: {err}")
    return problems


class MultiBranchSearchCV(BaseSearchCV):
    """Multibranch grid/Bayesian search with shared GPU-aware CV evaluation.

    Iteration 0 deterministically evaluates the clean baseline starting point:
    augmentations switched off (0.0), minimal regularization (weight_decay=0.0,
    label_smoothing=0.0), all dropouts set to 0.0, and the first option of each
    Categorical dimension (or explicit ``x0`` if provided) for Bayesian mode.
    """

    def __init__(
        self,
        estimator: Any,
        search_spaces: Optional[Mapping[str, Any]] = None,
        n_iter: int = 10,
        cv: Any = None,
        scoring: Any = None,
        refit: Any = True,
        random_state: int = 42,
        verbose: int = 0,
        error_score: Any = -1.0,
        n_jobs: int = 1,
        *,
        optimizer_kwargs: Optional[Mapping[str, Any]] = None,
        pre_dispatch: Any = "n_jobs",
        return_train_score: bool = True,
        x0: Optional[Mapping[str, Any]] = None,
        checkpoint_path: Optional[str] = None,
        resume_from_checkpoint: bool = False,
        search_mode: str = "bayes",
    ):
        self.estimator = estimator
        self.search_spaces = search_spaces
        self.n_iter = n_iter
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.random_state = random_state
        self.verbose = verbose
        self.error_score = error_score
        self.n_jobs = n_jobs
        self.optimizer_kwargs = optimizer_kwargs
        self.pre_dispatch = pre_dispatch
        self.return_train_score = return_train_score
        self.x0 = x0
        self.checkpoint_path = checkpoint_path
        self.resume_from_checkpoint = resume_from_checkpoint
        self.search_mode = search_mode

    @staticmethod
    def _default_starting_point(keys: Sequence[str], dimensions: Sequence[Any], base_params: Mapping[str, Any], user_x0: Optional[Mapping[str, Any]] = None) -> List[Any]:
        """Construct the iteration-0 point with augmentations off, minimal regularization, and dropout=0."""
        point: List[Any] = []
        for k, dim in zip(keys, dimensions):
            is_zero_baseline = (
                "augmentor__" in k
                or "dropout" in k
                or k.endswith(("weight_decay", "label_smoothing"))
            )
            if user_x0 is not None and k in user_x0:
                val = user_x0[k]
                if hasattr(dim, "categories"):
                    cats = list(dim.categories)
                    if val in cats:
                        point.append(val)
                        continue
                    enc = json.dumps(val, sort_keys=True)
                    if enc in cats:
                        point.append(enc)
                        continue
                point.append(val)
                continue
            if hasattr(dim, "categories"):
                cats = list(dim.categories)
                if is_zero_baseline:
                    if 0.0 in cats:
                        point.append(0.0)
                        continue
                    if 0 in cats:
                        point.append(0)
                        continue
                point.append(cats[0])
            else:
                low, high = getattr(dim, "low", 0.0), getattr(dim, "high", 1.0)
                is_int = isinstance(low, (int, np.integer)) and isinstance(high, (int, np.integer))
                if is_zero_baseline and low <= 0 <= high:
                    point.append(int(0) if is_int else 0.0)
                elif k in base_params and isinstance(base_params[k], (int, float, np.number)) and low <= float(base_params[k]) <= high:
                    point.append(int(round(float(base_params[k]))) if is_int else float(base_params[k]))
                else:
                    point.append(int(low) if is_int else float(low))
        return point

    def _fit_grid(self, X: pd.DataFrame, y: Any, groups: Optional[Any]):
        cv = self.cv or GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        cv_splits = list(cv.split(X, y, groups))
        all_params = list(ParameterGrid(self.search_spaces))
        if not all_params:
            raise ValueError("Parameter grid must contain at least one candidate")

        base_params = self.estimator.get_params(deep=True)
        if self.error_score == "raise":
            invalid = [candidate_error(params, base_params=base_params) for params in all_params]
            first_error = next((error for error in invalid if error is not None), None)
            if first_error is not None:
                raise InvalidParams(first_error)

        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_workers, parallel_folds, parallel_candidates = _gpu_parallel_plan(
            self.n_jobs, gpu_count, len(cv_splits))
        devices = tuple(f"cuda:{i}" for i in range(gpu_workers)) if gpu_count else ()
        error_score = -1.0 if self.error_score == "raise" else float(self.error_score)
        fold_devices = devices if parallel_folds else None
        results: List[Tuple[List[float], float, List[float], List[bool]]] = []

        if parallel_candidates:
            from concurrent.futures import ThreadPoolExecutor

            for start in range(0, len(all_params), gpu_workers):
                batch = all_params[start:start + gpu_workers]
                tasks = [
                    (
                        self.estimator, params, X, y, groups, cv, self.scoring,
                        error_score, cv_splits, fold_devices, devices[i],
                    )
                    for i, params in enumerate(batch)
                ]
                with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
                    results.extend(executor.map(_evaluate_grid_candidate, tasks))
        else:
            tasks = [
                (
                    self.estimator, params, X, y, groups, cv, self.scoring,
                    error_score, cv_splits, fold_devices, None,
                )
                for params in all_params
            ]
            results = [_evaluate_grid_candidate(task) for task in tasks]

        all_fold_scores = [result[0] for result in results]
        all_times = [result[1] for result in results]
        all_fold_times = [result[2] for result in results]
        all_fold_budget_stopped = [result[3] for result in results]
        all_candidate_details = [result[4] for result in results]
        if self.verbose and int(self.verbose) > 0:
            print(f"[Grid] evaluated {len(all_params)} candidates using {gpu_workers} GPU worker(s)", flush=True)
        return _finalize_search_results(
            self, all_params, all_fold_scores, all_times, X, y,
            all_fold_times=all_fold_times,
            all_fold_budget_stopped=all_fold_budget_stopped,
            all_candidate_details=all_candidate_details,
        )

    def fit(self, X: pd.DataFrame, y: Any, groups: Optional[Any] = None):
        if self.search_mode == "grid":
            return self._fit_grid(X, y, groups)
        if self.search_mode != "bayes":
            raise ValueError("search_mode must be 'bayes' or 'grid'")
        _require(SKOPT_AVAILABLE, "scikit-optimize")
        from skopt import Optimizer

        cv = self.cv or GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=int(self.random_state or 42))
        cv_splits = list(cv.split(X, y, groups))
        space_dict = prepare_bayesian_space(self.search_spaces, skopt_available=True)
        keys = list(space_dict.keys())
        dimensions = [space_dict[k] for k in keys]
        opt_kwargs = dict(self.optimizer_kwargs or {})
        opt_kwargs.setdefault("random_state", int(self.random_state or 42))
        base_params = self.estimator.get_params(deep=True)
        err_sc = -1.0 if self.error_score == "raise" else float(self.error_score)
        total_iters = max(1, int(self.n_iter))

        # Point 16: checkpoint after every candidate; resume via x0/y0 tell.
        # Resume must never replay stale failures: a checkpoint from an older
        # CACHE_VERSION is ignored outright, and individual rows that scored
        # error_score (or no longer validate, e.g. v35's invalid acc_modes
        # proposals) are dropped so they cannot consume the new budget or
        # poison the GP with penalty tells.
        ckpt = self.checkpoint_path or os.environ.get("CMI_BAYES_CHECKPOINT")
        if ckpt is None and Path("/kaggle/working").exists():
            ckpt = "/kaggle/working/bayes_checkpoint.json"
        resumed: List[Tuple[List[Any], float, Dict[str, Any], List[float], float]] = []
        if ckpt and self.resume_from_checkpoint:
            saved = _read_bayes_checkpoint(ckpt)
            if saved and saved.get("cache_version") != CACHE_VERSION:
                print(f"[Bayes resume] ignoring checkpoint {ckpt}: cache_version "
                      f"{saved.get('cache_version')!r} != {CACHE_VERSION!r} (stale run, not replayed)", flush=True)
            elif saved and saved.get("keys") == keys and saved.get("x_obs"):
                rows = zip(saved["x_obs"], saved.get("y_obs", []), saved.get("params", []),
                           saved.get("fold_scores", []), saved.get("times", []))
                dropped = 0
                for xp, yp, params, fold_scores, elapsed in rows:
                    mean_sc = float(np.mean(fold_scores)) if fold_scores else -float(yp)
                    if mean_sc <= err_sc or candidate_error(params, base_params=base_params) is not None:
                        dropped += 1
                        continue
                    resumed.append((list(xp), float(yp), dict(params),
                                    [float(v) for v in fold_scores], float(elapsed)))
                if dropped:
                    print(f"[Bayes resume] dropped {dropped} stale failure/invalid checkpoint "
                          f"row(s); they do not count toward n_iter={total_iters}", flush=True)
            elif saved:
                print(f"[Bayes resume] ignoring checkpoint {ckpt}: search-space keys differ", flush=True)
        if resumed:
            opt_kwargs.setdefault("n_initial_points", 0)  # resumed points are the initial design
        opt = Optimizer(dimensions, **opt_kwargs)

        cache: Dict[str, Tuple[List[float], float, List[float], List[bool]]] = {}
        all_params: List[Dict[str, Any]] = []
        all_fold_scores: List[List[float]] = []
        all_times: List[float] = []
        all_fold_times: List[List[float]] = []
        all_fold_budget_stopped: List[List[bool]] = []
        all_candidate_details: List[List[Dict[str, Any]]] = []
        x_obs: List[List[Any]] = []
        y_obs: List[float] = []
        seen_sigs: set = set()
        score_by_sig: Dict[str, float] = {}
        for xp, yp, params, fold_scores, elapsed in resumed:
            opt.tell(xp, yp)
            x_obs.append(xp); y_obs.append(yp); all_params.append(params)
            all_fold_scores.append(fold_scores); all_times.append(elapsed)
            # Checkpoint rows predate per-fold timing: unknown, not zero.
            all_fold_times.append([float("nan")] * len(fold_scores))
            all_fold_budget_stopped.append([False] * len(fold_scores))
            all_candidate_details.append([_model_timing_details(None) for _ in fold_scores])
            sig = _canonical_candidate_key(params, base_params=base_params)
            seen_sigs.add(sig)
            score_by_sig[sig] = float(np.mean(fold_scores))
            if float(np.mean(fold_scores)) > err_sc:  # never cache failures
                cache[sig] = (fold_scores, elapsed,
                              [float("nan")] * len(fold_scores),
                              [False] * len(fold_scores),
                              [_model_timing_details(None) for _ in fold_scores])
        done = len(x_obs)
        if done and self.verbose and int(self.verbose) > 0:
            print(f"[Bayes resume] {done} candidates restored from {ckpt}", flush=True)

        # Preflight: name invalid categories before spending any GPU time.
        initial_point = self._default_starting_point(keys, dimensions, base_params, self.x0)
        problems = _bayes_space_preflight(keys, dimensions, initial_point, base_params)
        self.space_preflight_problems_ = problems
        if problems:
            print(f"[Bayes preflight] {len(problems)} categor(ies) invalid against the "
                  f"reference point; proposals using them will be rejected and resampled "
                  f"without spending the n_iter={total_iters} budget:", flush=True)
            for problem in problems:
                print(f"[Bayes preflight]   {problem}", flush=True)

        # Point 6: use both GPUs for folds when CV has multiple splits; with
        # one split, evaluate two Bayesian candidates at once instead.
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_workers, parallel_folds, parallel_candidates = _gpu_parallel_plan(
            self.n_jobs, gpu_count, len(cv_splits))
        devices = tuple(f"cuda:{i}" for i in range(gpu_workers)) if gpu_count else ()
        # Threads are notebook-safe. The parent alone owns skopt ask/tell,
        # preserving candidate order and avoiding concurrent optimizer access.
        best_so_far = max((-v for v in y_obs), default=-float("inf"))
        rejected = invalid_rejected = duplicate_rejected = 0
        max_rejections = max(200, 50 * total_iters)
        initial_pending = done == 0
        try:
            while done < total_iters:
                batch_n = 1 if done == 0 or not parallel_candidates else min(gpu_workers, total_iters - done)
                # Collect a batch of distinct, valid proposals. Invalid or
                # canonical-duplicate proposals are told to the optimizer
                # (penalty, or the known score for an already-evaluated
                # duplicate) so ask() moves on, but they are NOT counted
                # toward n_iter, NOT recorded in cv_results_/checkpoint, and
                # never served from cache: every counted candidate is a real
                # distinct evaluation.
                points: List[List[Any]] = []
                decoded_batch: List[Dict[str, Any]] = []
                sigs: List[str] = []
                while len(points) < batch_n:
                    if initial_pending:
                        asked = [initial_point]
                        initial_pending = False
                    else:
                        need = batch_n - len(points)
                        asked = opt.ask(n_points=need) if need > 1 else [opt.ask()]
                    for xp in asked:
                        if len(points) >= batch_n:
                            break
                        decoded = _decode_skopt_params(dict(zip(keys, xp)))
                        err = candidate_error(decoded, base_params=base_params)
                        sig = _canonical_candidate_key(decoded, base_params=base_params)
                        if err is not None or sig in seen_sigs or sig in sigs:
                            if err is not None and self.error_score == "raise":
                                raise InvalidParams(err)
                            rejected += 1
                            if err is not None:
                                invalid_rejected += 1
                                reason = f"invalid proposal: {err}"
                                tell_y = -err_sc
                            else:
                                duplicate_rejected += 1
                                reason = "canonical duplicate of an evaluated/held candidate"
                                tell_y = -score_by_sig.get(sig, err_sc)
                            print(f"[Bayes rejected {rejected}] {reason}; resampling, "
                                  f"not counted toward n_iter={total_iters}", flush=True)
                            opt.tell(xp, tell_y)
                            if rejected > max_rejections:
                                raise RuntimeError(
                                    f"Bayes search rejected {rejected} proposals "
                                    f"({invalid_rejected} invalid, {duplicate_rejected} duplicate) "
                                    f"with only {done}/{total_iters} evaluated; fix the search "
                                    f"space (see [Bayes preflight] above). Last rejection: {reason}")
                            continue
                        points.append(list(xp))
                        decoded_batch.append(decoded)
                        sigs.append(sig)
                if parallel_candidates and len(points) > 1:
                    from concurrent.futures import ThreadPoolExecutor
                    tasks = [
                        (
                            self.estimator, decoded_batch[i], devices[i % gpu_workers],
                            X, y, groups, cv, self.scoring, err_sc, cv_splits,
                        )
                        for i in range(len(points))
                    ]
                    with ThreadPoolExecutor(max_workers=gpu_workers) as _ex:
                        results = list(_ex.map(_evaluate_bayes_candidate_thread, tasks))
                else:
                    results = [
                        _evaluate_candidate_cv(
                            self.estimator, decoded, X, y, groups, cv,
                            self.scoring, error_score=err_sc,
                            fold_splits=cv_splits,
                            fold_devices=devices if parallel_folds else None)
                        for decoded in decoded_batch
                    ]
                for xp, decoded, sig, result in zip(points, decoded_batch, sigs, results):
                    fold_scores, elapsed, fold_times, fold_budget_stopped, fold_details = result
                    mean_sc = float(np.mean(fold_scores))
                    if mean_sc <= err_sc:
                        print(f"[Bayes failure] candidate {done + 1}/{total_iters} scored "
                              f"{mean_sc:.4f} (error_score); reason printed above, "
                              f"result not cached", flush=True)
                    best_so_far = max(best_so_far, mean_sc)
                    opt.tell(xp, -mean_sc)
                    seen_sigs.add(sig)
                    score_by_sig[sig] = mean_sc
                    if mean_sc > err_sc:  # never cache failures
                        cache[sig] = result
                    x_obs.append([_encode_skopt_item(v) if not isinstance(v, (int, float, str, bool, type(None))) else v for v in xp])
                    y_obs.append(-mean_sc)
                    all_params.append(decoded)
                    all_fold_scores.append(fold_scores)
                    all_times.append(elapsed)
                    all_fold_times.append(fold_times)
                    all_fold_budget_stopped.append(fold_budget_stopped)
                    all_candidate_details.append(fold_details)
                    done += 1
                    _save_bayes_search_checkpoint(
                        ckpt, keys, x_obs, y_obs, all_params, all_fold_scores,
                        all_times, total_iters, int(self.random_state or 42),
                    )
                    if self.verbose and int(self.verbose) > 0:
                        print(f"[Bayes {done}/{total_iters}] cv_score={mean_sc:.4f} | "
                              f"best={best_so_far:.4f} ({elapsed:.1f}s)", flush=True)
        finally:
            self.rejected_proposal_count_ = rejected
            self.invalid_proposal_count_ = invalid_rejected
            self.duplicate_proposal_count_ = duplicate_rejected
        self.x_obs_, self.y_obs_ = x_obs, y_obs
        return _finalize_search_results(
            self, all_params, all_fold_scores, all_times, X, y,
            all_fold_times=all_fold_times,
            all_fold_budget_stopped=all_fold_budget_stopped,
            all_candidate_details=all_candidate_details,
        )

HierarchicalBayesSearchCV = MultiBranchSearchCV


# -- Data loading & validation protocol helpers ------------------------------

# ``find_data_root`` is imported directly from ``base_utils`` (no duplication).

def sample_balanced_split(
    df: pd.DataFrame,
    target_col: str = "bfrb",
    fraction: float = 1.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample a sequence-balanced subset of ``df`` preserving class distribution (delegates to ``search_drivers``)."""
    return sample_balanced_subset(df, target_col=target_col, fraction=fraction, random_state=random_state, seq_col=SEQ_COL)


def validation_protocols(space: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Optional[str]]]:
    """Expand ``VALIDATION_PARAM_SPACE`` into protocol dictionaries."""
    if not space:
        return [{"validation_mode": "sequence", "group_column": None}]
    modes = space.get("validation_mode", ["sequence"])
    if isinstance(modes, str):
        modes = [modes]
    protocols: List[Dict[str, Optional[str]]] = []
    for mode in modes:
        key = str(mode).strip().lower()
        if key == "sequence":
            protocols.append({"validation_mode": "sequence", "group_column": None})
        elif key == "subject":
            protocols.append({"validation_mode": "subject", "group_column": "subject"})
        else:
            raise ValueError(f"Unsupported validation_mode {mode!r}; choose 'sequence' or 'subject'")
    return protocols


def split_validation_protocol(
    df: pd.DataFrame,
    protocol: Mapping[str, Optional[str]],
    *,
    train_size: float = 0.8,
    n_splits: int = 3,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, Any]:
    """Split ``df`` into ``(X_train, X_test, groups, cv_object)`` according to ``protocol``."""
    mode = protocol.get("validation_mode", "sequence")
    if mode not in {"sequence", "subject"}:
        raise ValueError(f"Unsupported validation_mode {mode!r}")
    if mode == "subject" and "subject" not in df.columns:
        raise ValueError("subject validation_mode requires a 'subject' column in the dataframe")

    group_col = "subject" if mode == "subject" else SEQ_COL
    test_size = max(0.05, min(0.95, 1.0 - float(train_size)))

    seq_df = df.groupby(SEQ_COL, sort=False).first().reset_index()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=int(random_state))
    tr_idx, te_idx = next(splitter.split(seq_df, groups=seq_df[group_col]))

    # If the dataset has both target and non-target domains, ensure both appear in train and test when possible
    if "is_target" in seq_df.columns and seq_df["is_target"].nunique() >= 2:
        for seed_offset in range(1, 20):
            if (seq_df.loc[seq_df.index[tr_idx], "is_target"].nunique() >= 2
                    and seq_df.loc[seq_df.index[te_idx], "is_target"].nunique() >= 2):
                break
            alt = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=int(random_state) + seed_offset)
            tr_idx, te_idx = next(alt.split(seq_df, groups=seq_df[group_col]))

    train_seqs = set(seq_df.loc[seq_df.index[tr_idx], SEQ_COL].astype(str))
    test_seqs = set(seq_df.loc[seq_df.index[te_idx], SEQ_COL].astype(str))

    X_train = df[df[SEQ_COL].astype(str).isin(train_seqs)].copy()
    X_test = df[df[SEQ_COL].astype(str).isin(test_seqs)].copy()
    groups = X_train[group_col]

    if int(n_splits) <= 1:
        cv_object: Any = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=int(random_state))
    else:
        n_unique_groups = X_train[group_col].nunique()
        eff_splits = max(2, min(int(n_splits), int(n_unique_groups)))
        cv_object = GroupKFold(n_splits=eff_splits)

    return X_train, X_test, groups, cv_object


def build_quick_results_df(search_or_results: Any) -> pd.DataFrame:
    """Convert ``search.cv_results_`` (or a search object) into a sorted summary DataFrame."""
    return build_quick_results_df_shared(search_or_results)


def run_validation_searches(
    search: Any,
    experiment_df: pd.DataFrame,
    *,
    target_col: str = "bfrb",
    validation_space: Optional[Mapping[str, Any]] = None,
    validation_param_space: Optional[Mapping[str, Any]] = None,
    sensor_columns: Optional[Sequence[str]] = None,
    train_size: float = 0.8,
    n_splits: int = 3,
    random_state: int = 42,
    results_dir: Any = "results",
    experiment_name: str = "multibranch",
    search_mode: str = "bayes",
    timestamp: Optional[str] = None,
    quick_save: bool = True,
    save_ensemble_bundle: bool = True,  # save best candidate weights+config+manifest by default
    save_oof: Any = False,
    bundle_dir: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run search, evaluate holdout, and persist only candidate results and best-candidate weights.

    Saved: experiments CSV (all candidate results), summary JSON, and bundle
    weights.pt + config.json + manifest.json. No data or submission files.
    OOF/holdout probabilities only when save_oof is explicitly enabled.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
    eff_vspace = validation_param_space if validation_param_space is not None else validation_space
    protocols = validation_protocols(eff_vspace)

    label_cols = [c for c in (SEQ_COL, "subject", "is_target", "gesture", "bfrb", "gesture_action", "gesture_position", "orientation")
                  if c in experiment_df.columns]
    if target_col not in label_cols and target_col in experiment_df.columns:
        label_cols.append(target_col)

    runs: List[Dict[str, Any]] = []
    protocol_results: List[Dict[str, Any]] = []
    all_experiment_rows: List[pd.DataFrame] = []
    last_run: Dict[str, Any] = {}

    for protocol in protocols:
        v_mode = protocol["validation_mode"]
        g_col = protocol["group_column"]
        X_train, X_test, groups, cv_object = split_validation_protocol(
            experiment_df, protocol,
            train_size=train_size, n_splits=n_splits, random_state=random_state,
        )
        if target_col == "bfrb":
            for partition_name, partition in (("train", X_train), ("holdout", X_test)):
                if "bfrb" not in partition or partition["bfrb"].nunique() != 9:
                    raise ValueError(
                        f"{partition_name} split must contain all nine bfrb classes; "
                        f"found {partition.get('bfrb', pd.Series(dtype=object)).nunique()}."
                    )
                if not partition["bfrb"].eq("non_bfrb").any():
                    raise ValueError(f"{partition_name} split contains no non-target sequences.")
        n_tr_seq = X_train[SEQ_COL].nunique()
        n_te_seq = X_test[SEQ_COL].nunique()
        print(
            f"\nValidation protocol: mode={v_mode} | group_column={g_col} | "
            f"Train: {n_tr_seq} seqs ({len(X_train)} rows) | Test: {n_te_seq} seqs ({len(X_test)} rows)",
            flush=True,
        )
        y_train = X_train[label_cols].copy()
        y_test = X_test[label_cols].copy()

        run_search = clone(search)
        if hasattr(run_search, "cv"):
            run_search.cv = cv_object
        est = run_search.estimator
        if hasattr(est, "named_steps") and "estimator" in est.named_steps:
            est.set_params(estimator__validation_group_column=g_col, estimator__primary_target=target_col)
        elif hasattr(est, "validation_group_column"):
            est.set_params(validation_group_column=g_col, primary_target=target_col)

        run_search.fit(X_train, y_train, groups=groups)
        best_model = getattr(run_search, "best_estimator_", None)
        best_score = getattr(run_search, "best_score_", np.nan)
        if not np.isfinite(best_score) and getattr(run_search, "best_index_", None) is not None:
            mean_scores = getattr(run_search, "cv_results_", {}).get("mean_test_score")
            if mean_scores is not None:
                best_score = float(mean_scores[int(run_search.best_index_)])
        best_score = float(best_score)
        best_params = dict(getattr(run_search, "best_params_", {}))

        best_est = (
            best_model.named_steps["estimator"]
            if best_model is not None and hasattr(best_model, "named_steps")
            else best_model
        )
        best_fit_ok = best_model is not None and not getattr(best_est, "fit_failed_", False)
        succeeded = best_fit_ok and np.isfinite(best_score) and best_score > -1.0

        eval_res: Dict[str, Any] = {}
        cv_metric_rows: List[Dict[str, float]] = []
        ho_proba: Optional[np.ndarray] = None
        ho_seq_ids: Optional[pd.Index] = None
        ho_y_true: Optional[pd.Series] = None
        saved_bundle_path: Optional[str] = None

        if succeeded and len(X_test):
            y_pred = best_model.predict(X_test)
            eval_res = evaluate_holdout(
                y_test, y_pred, target_col=target_col, verbose=True,
            )
            if save_ensemble_bundle and save_oof and hasattr(best_model, "predict_proba"):  # proba files only on explicit opt-in
                ho_seq_ids = pd.Index(X_test[SEQ_COL].astype(str).unique(), name=SEQ_COL)
                ho_proba = best_model.predict_proba(X_test)
                ho_y_meta = y_test.drop_duplicates(SEQ_COL).set_index(y_test.drop_duplicates(SEQ_COL)[SEQ_COL].astype(str))[target_col]
                ho_y_true = ho_y_meta.reindex(ho_seq_ids)

        # Search CV records the competition score for every candidate. Refit
        # the selected candidate on each fold once to report its component
        # metrics on the complete target + non-target validation fold.
        if succeeded and best_model is not None:
            for fold_i, (tr_i, va_i) in enumerate(cv_object.split(X_train, y_train, groups=groups)):
                fold_model = clone(best_model)
                X_fold_train = X_train.iloc[tr_i]
                y_fold_train = y_train.iloc[tr_i]
                X_fold_valid = X_train.iloc[va_i]
                y_fold_valid = y_train.iloc[va_i]
                if target_col == "bfrb":
                    if y_fold_train["bfrb"].nunique() != 9 or y_fold_valid["bfrb"].nunique() != 9:
                        raise ValueError("Each bfrb CV fold must contain all nine classes.")
                    if not y_fold_train["bfrb"].eq("non_bfrb").any() or not y_fold_valid["bfrb"].eq("non_bfrb").any():
                        raise ValueError("Each bfrb CV fold must include non-target sequences.")
                fold_model.fit(X_fold_train, y_fold_train)
                fold_predictions = fold_model.predict(X_fold_valid)
                fold_metrics = evaluate_holdout(
                    y_fold_valid, fold_predictions, target_col=target_col, verbose=False,
                )
                cv_metric_rows.append({
                    "binary_f1": float(fold_metrics.get("binary_f1", np.nan)),
                    "gesture_f1": float(fold_metrics.get("gesture_f1", np.nan)),
                    "overall_macro_f1": float(fold_metrics.get("overall_macro_f1", fold_metrics.get("macro_f1", np.nan))),
                    "competition_score": float(fold_metrics.get("competition_score", np.nan)),
                })

        if succeeded and save_ensemble_bundle and hasattr(best_est, "save_bundle"):
            b_target = (
                Path(bundle_dir)
                if bundle_dir is not None else
                out_dir / f"{experiment_name}_{ts}_{v_mode}_bundle"
            )
            oof_proba: Optional[np.ndarray] = None
            oof_seq_ids: Optional[pd.Index] = None
            oof_y_true: Optional[pd.Series] = None
            if isinstance(best_est, MultiBranchTSAIClassifier):
                want_oof = bool(save_oof) if isinstance(save_oof, bool) else (int(n_splits) >= 2)
                if want_oof:
                    seq_all = pd.Index(X_train[SEQ_COL].astype(str).unique(), name=SEQ_COL)
                    tr_y_meta = y_train.drop_duplicates(SEQ_COL).set_index(
                        y_train.drop_duplicates(SEQ_COL)[SEQ_COL].astype(str)
                    )[target_col].reindex(seq_all)
                    oof_mat = np.zeros((len(seq_all), len(best_est.classes_)), dtype=np.float32)
                    filled = np.zeros(len(seq_all), dtype=bool)
                    seq_s = X_train[SEQ_COL].astype(str)
                    splits = list(cv_object.split(X_train, y_train, groups=groups))
                    if len(splits) >= 2:
                        for tr_i, va_i in splits:
                            X_tr_f, X_va_f = X_train.loc[X_train.index[tr_i]], X_train.loc[X_train.index[va_i]]
                            y_tr_f = y_train.loc[y_train.index[tr_i]]
                            f_est = clone(best_est)
                            f_est.fit(X_tr_f, y_tr_f)
                            if not getattr(f_est, "fit_failed_", False):
                                va_ids = pd.Index(X_va_f[SEQ_COL].astype(str).unique())
                                aligned = MultiBranchEnsemble._align_proba(
                                    f_est.predict_proba(X_va_f), f_est.classes_, best_est.classes_,
                                )
                                pos_map = {s: idx_s for idx_s, s in enumerate(seq_all)}
                                for r_i, s_id in enumerate(va_ids):
                                    if s_id in pos_map:
                                        oof_mat[pos_map[s_id]] = aligned[r_i]
                                        filled[pos_map[s_id]] = True
                        if not filled.all():
                            rem_seqs = set(seq_all[~filled])
                            X_rem = X_train.loc[seq_s.isin(rem_seqs)]
                            if len(X_rem):
                                rem_ids = pd.Index(X_rem[SEQ_COL].astype(str).unique())
                                rem_p = best_model.predict_proba(X_rem)
                                pos_map = {s: idx_s for idx_s, s in enumerate(seq_all)}
                                for r_i, s_id in enumerate(rem_ids):
                                    if s_id in pos_map:
                                        oof_mat[pos_map[s_id]] = rem_p[r_i]
                        oof_proba, oof_seq_ids, oof_y_true = oof_mat, seq_all, tr_y_meta
                elif save_oof == "auto" and len(getattr(best_est, "validation_sequence_ids_", [])):
                    val_ids = pd.Index(best_est.validation_sequence_ids_.astype(str))
                    X_iv = X_train.loc[X_train[SEQ_COL].astype(str).isin(set(val_ids))]
                    if len(X_iv):
                        oof_seq_ids = pd.Index(X_iv[SEQ_COL].astype(str).unique(), name=SEQ_COL)
                        oof_proba = best_model.predict_proba(X_iv)
                        tr_y_meta = y_train.drop_duplicates(SEQ_COL).set_index(
                            y_train.drop_duplicates(SEQ_COL)[SEQ_COL].astype(str)
                        )[target_col]
                        oof_y_true = tr_y_meta.reindex(oof_seq_ids)

            saved_path = best_est.save_bundle(
                b_target,
                oof_proba=oof_proba,
                oof_sequence_ids=oof_seq_ids,
                oof_y=oof_y_true,
                holdout_proba=ho_proba,
                holdout_sequence_ids=ho_seq_ids,
                holdout_y=ho_y_true,
                cv_score=best_score,
                holdout_score=eval_res.get("competition_score"),
            )
            saved_bundle_path = str(saved_path)

        cv_df = pd.DataFrame(run_search.cv_results_)
        cv_metrics = pd.DataFrame(cv_metric_rows)
        cv_df["validation_mode"] = v_mode
        cv_df["search_mode"] = search_mode
        cv_df["best_cv_score"] = best_score
        cv_df["holdout_competition_score"] = eval_res.get("competition_score", np.nan)
        all_experiment_rows.append(cv_df)

        summary_row = {
            "validation_mode": v_mode,
            "group_column": g_col,
            "search_mode": search_mode,
            "best_cv_score": best_score,
            "cv_competition_score": (float(cv_metrics["competition_score"].mean()) if len(cv_metrics) else best_score),
            "cv_binary_f1": (float(cv_metrics["binary_f1"].mean()) if len(cv_metrics) else np.nan),
            "cv_gesture_f1": (float(cv_metrics["gesture_f1"].mean()) if len(cv_metrics) else np.nan),
            "cv_overall_macro_f1": (float(cv_metrics["overall_macro_f1"].mean()) if len(cv_metrics) else np.nan),
            "holdout_score": eval_res.get("competition_score", np.nan),
            "holdout_competition_score": eval_res.get("competition_score", np.nan),
            "holdout_binary_f1": eval_res.get("binary_f1", np.nan),
            "holdout_gesture_f1": eval_res.get("gesture_f1", np.nan),
            "holdout_macro_f1": eval_res.get("macro_f1", np.nan),
            "cv_fold_metrics": cv_metric_rows,
        }
        protocol_results.append(summary_row)
        run_entry = {
            "validation_mode": v_mode,
            "protocol": protocol,
            "search": run_search,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "groups": groups,
            "cv_object": cv_object,
            "best_score": best_score,
            "best_params": best_params,
            "eval_results": eval_res,
            "holdout_results": eval_res,
            "cv_metrics": cv_metric_rows,
            "experiment_succeeded": succeeded,
            "bundle_dir": saved_bundle_path,
        }
        runs.append(run_entry)
        last_run = dict(run_entry)

    experiments_df = pd.concat(all_experiment_rows, ignore_index=True) if all_experiment_rows else pd.DataFrame()
    exp_path = out_dir / f"{experiment_name}_{ts}_experiments.csv"
    sum_path = out_dir / f"{experiment_name}_{ts}_summary.json"
    experiments_df.to_csv(exp_path, index=False)
    sum_path.write_text(
        json.dumps({
            "experiment_name": experiment_name,
            "target_col": target_col,
            "search_mode": search_mode,
            "timestamp": ts,
            "protocol_results": protocol_results,
        }, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "last_run": last_run,
        "runs": runs,
        "protocol_results": protocol_results,
        "results_dir": out_dir,
        "experiments_df": experiments_df,
        "experiments_path": str(exp_path),
        "summary_path": str(sum_path),
        "bundle_dir": last_run.get("bundle_dir"),
    }


# -- Trained-Model Sequence-Aligned Permutation Importance -------------------

def _sequence_layout(sequence_ids: np.ndarray, mask: np.ndarray):
    """Group window indices by sequence and stratify by (window_count, mask_signature)."""
    seq_str = np.asarray(sequence_ids, dtype=str)
    unique_seqs: List[str] = []
    rows_by_seq: List[np.ndarray] = []
    strata: Dict[Tuple[int, bytes], List[int]] = {}

    seen: Dict[str, List[int]] = {}
    for idx, s in enumerate(seq_str):
        if s not in seen:
            unique_seqs.append(s)
            seen[s] = []
        seen[s].append(idx)

    for s_idx, s in enumerate(unique_seqs):
        r = np.asarray(seen[s], dtype=int)
        rows_by_seq.append(r)
        key = (len(r), np.asarray(mask[r], dtype=bool).tobytes())
        strata.setdefault(key, []).append(s_idx)

    return unique_seqs, rows_by_seq, strata


def _donor_rows(
    rows_by_seq: List[np.ndarray],
    strata: Mapping[Tuple[int, bytes], List[int]],
    rng: np.random.Generator,
    n_total: int,
) -> Tuple[np.ndarray, int]:
    """Permute sequences within matching window-layout strata while preserving window order."""
    donor = np.arange(n_total, dtype=int)
    moved_sequences = 0
    for seq_indices in strata.values():
        if len(seq_indices) <= 1:
            continue
        k = len(seq_indices)
        shift = int(rng.integers(1, k))
        order = list(rng.permutation(k))
        # Derangement: ensure no sequence maps to itself when k >= 2
        if any(order[i] == i for i in range(k)):
            order = [(i + shift) % k for i in range(k)]
        for dst_pos, src_pos in enumerate(order):
            dst_rows = rows_by_seq[seq_indices[dst_pos]]
            src_rows = rows_by_seq[seq_indices[src_pos]]
            donor[dst_rows] = src_rows
            if dst_pos != src_pos:
                moved_sequences += 1
    return donor, moved_sequences


def save_permutation_importance(
    importance_df: pd.DataFrame,
    output_dir: Any,
    prefix: str = "permutation_importance",
) -> Dict[str, str]:
    """Save permutation importance table (.csv), metadata (.json), and bar plot (.png)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{prefix}.csv"
    json_path = out / f"{prefix}.json"
    png_path = out / f"{prefix}.png"

    importance_df.to_csv(csv_path, index=False)
    payload = {
        "metadata": {
            "scope": importance_df.attrs.get("scope", "saved internal validation sequences"),
            "baseline_macro_f1": float(importance_df.attrs.get("baseline_macro_f1", 0.0)),
            "baseline_competition_score": float(importance_df.attrs.get("baseline_competition_score", 0.0)),
            "permutable_fraction": float(importance_df.attrs.get("permutable_fraction", 0.0)),
            "repeats": int(importance_df.attrs.get("repeats", 1)),
        },
        "importance": importance_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * len(importance_df))))
        ordered = importance_df.sort_values("importance_mean", ascending=True)
        labels = [f"{r['kind']}: {r['name']}" for _, r in ordered.iterrows()]
        ax.barh(labels, ordered["importance_mean"], xerr=ordered["importance_std"], color="#2b6cb0", alpha=0.85)
        ax.axvline(0.0, color="#4a5568", linestyle="--", linewidth=1)
        ax.set_xlabel("Drop in Macro F1 (higher = more important)")
        ax.set_title("Validation Permutation Importance (v3 Multimodal Stack)")
        fig.tight_layout()
        fig.savefig(png_path, dpi=140)
        plt.close(fig)
    except Exception:
        # Write a minimal valid 1x1 PNG header if matplotlib is unavailable in a headless test env
        png_path.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
        )

    paths = {"csv": str(csv_path), "json": str(json_path), "png": str(png_path), "plot": str(png_path)}
    importance_df.attrs["paths"] = paths
    return paths


def compute_permutation_importance(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.DataFrame,
    *,
    repeats: int = 5,
    random_state: int = 42,
    include_descriptor_individual: bool = True,
    require_internal_validation: bool = True,
    output_dir: Optional[Any] = None,
    prefix: str = "permutation_importance",
) -> pd.DataFrame:
    """Compute sequence-aligned permutation importance on the internal validation partition.

    Extracts chunks once, verifies partition hygiene (rejects training or holdout sequences
    when ``require_internal_validation=True``), permutes modality groups and individual
    signal-descriptor/static features across sequences with matching window layouts, and always restores
    chunk arrays in a ``finally`` block.
    """
    if not isinstance(repeats, (int, np.integer)) or int(repeats) < 1:
        raise ValueError("repeats must be a positive integer")

    est = estimator.named_steps["estimator"] if hasattr(estimator, "named_steps") and "estimator" in estimator.named_steps else estimator
    extractor = getattr(est, "extractor_", None) or getattr(est, "extractor", None)
    seq_col = getattr(extractor, "sequence_col", SEQ_COL)
    target_col = getattr(est, "primary_target", "bfrb")

    seq_ids_in_x = pd.Index(X[seq_col].astype(str).unique())
    if require_internal_validation:
        val_ids = pd.Index(getattr(est, "validation_sequence_ids_", [])).astype(str)
        train_ids = pd.Index(getattr(est, "train_sequence_ids_", [])).astype(str)
        if not len(val_ids) or not set(seq_ids_in_x).issubset(set(val_ids)):
            raise ValueError("Provided X contains sequences outside that partition (validation_sequence_ids_)")
        if set(seq_ids_in_x) & set(train_ids):
            raise ValueError("Provided X contains training sequences; importance must use internal validation only")

    # Validate sequence labels
    if seq_col not in y.columns or target_col not in y.columns:
        raise ValueError(f"y must contain {seq_col!r} and {target_col!r}")
    y_grouped = y.groupby(y[seq_col].astype(str), sort=False)[target_col].nunique()
    if (y_grouped > 1).any():
        raise ValueError(f"Target {target_col!r} must be constant within each sequence")
    label_map = y.groupby(y[seq_col].astype(str), sort=False)[target_col].first()
    if not set(seq_ids_in_x).issubset(set(label_map.index)):
        raise ValueError("Missing labels for one or more sequences in X")
    y_true = label_map.reindex(seq_ids_in_x).astype(str)

    chunks = extractor.transform_chunks(X)
    c_seq_ids = np.asarray(chunks["sequence_ids"], dtype=str)
    primary_mask = chunks["masks"]["imu"] if "masks" in chunks and "imu" in chunks["masks"] else chunks["mask"]
    unique_seqs, rows_by_seq, strata = _sequence_layout(c_seq_ids, primary_mask)
    permutable_seqs = sum(len(v) for v in strata.values() if len(v) > 1)
    permutable_fraction = permutable_seqs / max(1, len(unique_seqs))

    def score_current_chunks() -> Tuple[float, float]:
        if hasattr(est, "predict_window_proba"):
            win_proba = est.predict_window_proba(chunks)
            _, seq_proba = est.aggregate_window_proba(win_proba, c_seq_ids, seq_order=seq_ids_in_x)
            classes = np.asarray(est.le_.classes_)
        else:
            branches = est._branches_from_chunks(chunks)
            inputs = est._model_inputs(branches, chunks["mask"])
            win_proba = est.model_.predict(inputs, verbose=0)
            classes = np.asarray(est.le_.classes_)
            seq_proba = np.vstack([
                win_proba[c_seq_ids == s].mean(axis=0) for s in seq_ids_in_x
            ])
        preds = pd.Series(classes[seq_proba.argmax(axis=1)], index=seq_ids_in_x)
        macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
        comp = float(competition_score(y_true, preds)["competition_score"]) if target_col == "bfrb" else macro
        return macro, comp

    baseline_macro, baseline_comp = score_current_chunks()

    # Build permutation specs
    specs: List[Tuple[str, str, Any]] = []
    if "branches" in chunks:
        # v3 MultiModalSequenceExtractor chunk structure
        ch_names = chunks["channel_names"]
        st_names = list(chunks["static_names"])
        imu_names = ch_names.get("imu", [])
        acc_ch = [i for i, n in enumerate(imu_names) if n.startswith(("acc_", "lin_", "jerk_"))]
        rot_ch = [i for i, n in enumerate(imu_names) if n.startswith(("rot_", "rot6d_", "ang_", "angular_", "euler_"))]
        oss_prefixes = ("tsfel__", "tsfresh__", "catch22__", "tsflex__", "seglearn__", "sktime__")
        domain_prefixes = ("orientation__", "vib__", "tof_spatial__", "tof_temp__", "thm_dyn__", "xmodal__", "evcomp__", "mscale__", "seq__")
        descriptor_name_set = set(chunks.get("descriptor_feature_names", []))
        imu_st = [
            i for i, n in enumerate(st_names)
            if (n in descriptor_name_set or any(tok in n for tok in ("acc_mag", "lin_mag", "ang_speed", "dyn_", "walch_", "baevsky_", "acf_", "psd_", "qual_", "orientation__", "vib__", "evcomp__", "mscale__")))
        ]
        thm_st = [i for i, n in enumerate(st_names) if "thm" in n]
        tof_st = [i for i, n in enumerate(st_names) if "tof" in n]
        gen_st = [i for i, n in enumerate(st_names) if n.startswith(oss_prefixes)]
        dom_st = [i for i, n in enumerate(st_names) if n.startswith(domain_prefixes)]
        descriptor_st = [i for i, n in enumerate(st_names) if n in descriptor_name_set]

        specs.append(("group", "motion_coherent", {"branches": {"imu": list(range(len(imu_names)))}, "static": imu_st}))
        if acc_ch:
            specs.append(("group", "imu_acceleration", {"branches": {"imu": acc_ch}, "static": []}))
        if rot_ch:
            specs.append(("group", "imu_rotation", {"branches": {"imu": rot_ch}, "static": []}))
        if "thm" in chunks["branches"]:
            specs.append(("group", "thm", {"branches": {"thm": list(range(chunks["branches"]["thm"].shape[2]))}, "static": thm_st}))
        if "tof" in chunks["branches"]:
            specs.append(("group", "tof", {"branches": {"tof": list(range(chunks["branches"]["tof"].shape[2]))}, "static": tof_st}))
        if gen_st:
            specs.append(("group", "static_open_source", {"branches": {}, "static": gen_st}))
        if dom_st:
            specs.append(("group", "domain_families", {"branches": {}, "static": dom_st}))
        if descriptor_st:
            specs.append(("group", "signal_descriptors_all", {"branches": {}, "static": descriptor_st}))

        if include_descriptor_individual:
            for feat_name in chunks.get("descriptor_feature_names", []):
                if feat_name.endswith("_supported"):
                    continue
                cols = [st_names.index(feat_name)] if feat_name in st_names else []
                sup_name = f"{feat_name}_supported"
                if sup_name in st_names:
                    cols.append(st_names.index(sup_name))
                if cols:
                    specs.append(("signal_descriptor", feat_name, {"branches": {}, "static": cols}))
    else:
        # Legacy fixture compatibility
        f_names = list(chunks.get("feature_names", []))
        descriptor_names = list(chunks.get("descriptor_feature_names", []))
        acc_idx = [i for i, n in enumerate(f_names) if not n.startswith("tof")]
        tof_idx = [i for i, n in enumerate(f_names) if n.startswith("tof")]
        specs.append(("group", "motion_coherent", {"X": acc_idx, "signal_descriptors": list(range(len(descriptor_names)))}))
        specs.append(("group", "tof", {"X": tof_idx, "signal_descriptors": []}))
        if include_descriptor_individual:
            for j, name in enumerate(descriptor_names):
                specs.append(("signal_descriptor", name, {"X": [], "signal_descriptors": [j]}))

    # Snapshot originals so they are always restored
    if "branches" in chunks:
        orig_branches = {k: v.copy() for k, v in chunks["branches"].items()}
        orig_static = chunks["static"].copy()
    else:
        orig_X = chunks["X"].copy()
        orig_descriptors = chunks["descriptor_features"].copy() if "descriptor_features" in chunks else chunks["noop_features"].copy()

    records: List[Dict[str, Any]] = []
    try:
        for kind, name, target_spec in specs:
            rng = np.random.default_rng(int(random_state))
            drops: List[float] = []
            perm_scores: List[float] = []
            for _ in range(int(repeats)):
                donor, _ = _donor_rows(rows_by_seq, strata, rng, len(c_seq_ids))
                if "branches" in chunks:
                    for b_name, ch_idx in target_spec["branches"].items():
                        chunks["branches"][b_name][:, :, ch_idx] = orig_branches[b_name][donor][:, :, ch_idx]
                    if target_spec["static"]:
                        s_idx = target_spec["static"]
                        chunks["static"][:, s_idx] = orig_static[donor][:, s_idx]
                else:
                    if target_spec["X"]:
                        x_idx = target_spec["X"]
                        chunks["X"][:, :, x_idx] = orig_X[donor][:, :, x_idx]
                    if target_spec["signal_descriptors"]:
                        n_idx = target_spec["signal_descriptors"]
                        target_arr = chunks["descriptor_features"] if "descriptor_features" in chunks else chunks["noop_features"]
                        target_arr[:, n_idx] = orig_descriptors[donor][:, n_idx]

                perm_macro, _ = score_current_chunks()
                perm_scores.append(perm_macro)
                drops.append(baseline_macro - perm_macro)

                # Restore after each repeat
                if "branches" in chunks:
                    for b_name in target_spec["branches"]:
                        chunks["branches"][b_name][:] = orig_branches[b_name]
                    if target_spec["static"]:
                        chunks["static"][:] = orig_static
                else:
                    chunks["X"][:] = orig_X
                    target_arr = chunks["descriptor_features"] if "descriptor_features" in chunks else chunks["noop_features"]
                    target_arr[:] = orig_descriptors

            records.append({
                "kind": kind,
                "name": name,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
                "permuted_macro_f1_mean": float(np.mean(perm_scores)),
                "baseline_macro_f1": float(baseline_macro),
                "n_sequences": int(len(unique_seqs)),
                "n_permutable_sequences": int(permutable_seqs),
            })
    finally:
        if "branches" in chunks:
            for b_name, arr in orig_branches.items():
                chunks["branches"][b_name][:] = arr
            chunks["static"][:] = orig_static
        else:
            chunks["X"][:] = orig_X
            chunks["noop_features"][:] = orig_noop

    result = pd.DataFrame(records).sort_values("importance_mean", ascending=False, kind="stable").reset_index(drop=True)
    result.attrs["baseline_macro_f1"] = float(baseline_macro)
    result.attrs["baseline_competition_score"] = float(baseline_comp)
    result.attrs["permutable_fraction"] = float(permutable_fraction)
    result.attrs["repeats"] = int(repeats)
    result.attrs["scope"] = "saved internal validation sequences"

    if output_dir is not None:
        save_permutation_importance(result, output_dir, prefix=prefix)
    return result


# -- Synthetic dataset builder for fast unit & integration testing -----------

def make_synthetic_cmi_df(
    n_subjects: int = 6,
    sequences_per_subject: int = 4,
    n_timesteps: int = 60,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a realistic synthetic CMI multimodal dataset with IMU, Thermopile, and 5x8x8 ToF."""
    rng = np.random.default_rng(int(random_state))
    gestures = [
        ("Forehead - pull hairline", 1, "Forehead", "pull hairline"),
        ("Cheek - pinch skin", 1, "Cheek", "pinch skin"),
        ("Drink from bottle/cup", 0, "other", "other"),
        ("Wave hello", 0, "other", "other"),
    ]
    frames: List[pd.DataFrame] = []
    for subj_i in range(int(n_subjects)):
        subj = f"SUBJ_{subj_i:03d}"
        for seq_j in range(int(sequences_per_subject)):
            g_name, is_target, g_pos, g_act = gestures[seq_j % len(gestures)]
            bfrb = g_name if is_target == 1 else "non_bfrb"
            seq_id = f"{subj}_SEQ_{seq_j:02d}"
            t = np.arange(int(n_timesteps), dtype=float) / 100.0
            freq = 2.0 + 0.8 * (seq_j % len(gestures))
            amp = 1.5 if is_target == 1 else 0.5
            phase = rng.uniform(0, 2 * np.pi)

            acc_x = amp * np.sin(2 * np.pi * freq * t + phase) + rng.normal(0, 0.05, len(t))
            acc_y = amp * np.cos(2 * np.pi * freq * t + phase) + rng.normal(0, 0.05, len(t))
            acc_z = GRAVITY + 0.3 * amp * np.sin(4 * np.pi * freq * t) + rng.normal(0, 0.05, len(t))

            angle = 0.25 * amp * np.sin(2 * np.pi * freq * t)
            rot_w = np.cos(angle / 2.0)
            axis_v = np.sin(angle / 2.0) / np.sqrt(3.0)

            data: Dict[str, Any] = {
                SEQ_COL: seq_id,
                "subject": subj,
                COUNTER_COL: np.arange(int(n_timesteps), dtype=int),
                "is_target": int(is_target),
                "gesture": g_name,
                "bfrb": bfrb,
                "gesture_position": g_pos,
                "gesture_action": g_act,
                "orientation": "Seated Straight",
                "acc_x": acc_x,
                "acc_y": acc_y,
                "acc_z": acc_z,
                "rot_w": rot_w,
                "rot_x": axis_v,
                "rot_y": axis_v,
                "rot_z": axis_v,
            }
            # Thermopile and ToF are held across 5 rows (20 Hz on a 100 Hz row clock)
            t_hold = np.floor(np.arange(int(n_timesteps)) / 5.0) * (5.0 / 100.0)
            for s in range(1, 6):
                data[f"thm_{s}"] = 31.0 + 0.8 * is_target + 0.1 * s + 0.2 * np.sin(2 * np.pi * freq * t_hold)
            for s in range(1, 6):
                base_dist = 120.0 if is_target == 1 else 260.0
                for p in range(64):
                    col_vals = base_dist + s * 4.0 + (p % 8) * 1.5 + 10.0 * np.cos(2 * np.pi * freq * t_hold)
                    if p == 63:
                        col_vals = np.where(np.arange(int(n_timesteps)) % 15 == 0, -1.0, col_vals)
                    data[f"tof_{s}_v{p}"] = col_vals
            frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 10. Tabular Multimodal Wrapper (shares MultiModalSequenceExtractor with GBDTs/RF)
# ---------------------------------------------------------------------------

class DeepLGBMClassifier(BaseEstimator, ClassifierMixin):
    """Two-stage cascaded Deep LightGBM (Stage-1 deep trees -> OOF/proba + features -> Stage-2 deep trees)."""

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        num_leaves: int = 127,
        max_depth: int = -1,
        min_child_samples: int = 10,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _make_lgbm(self, n_est: int, seed_offset: int = 0):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=max(10, int(n_est)),
            learning_rate=float(self.learning_rate),
            num_leaves=max(7, int(self.num_leaves)),
            max_depth=int(self.max_depth),
            min_child_samples=max(1, int(self.min_child_samples)),
            subsample=float(self.subsample),
            colsample_bytree=float(self.colsample_bytree),
            reg_alpha=float(self.reg_alpha),
            reg_lambda=float(self.reg_lambda),
            n_jobs=int(self.n_jobs),
            random_state=int(self.random_state or 42) + seed_offset,
            verbosity=-1,
        )

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_est1 = max(50, int(self.n_estimators) // 2)
        n_est2 = max(50, int(self.n_estimators) - n_est1)
        self.stage1_ = self._make_lgbm(n_est1, seed_offset=0)
        self.stage1_.fit(X_arr, y_arr)
        p1 = self.stage1_.predict_proba(X_arr)
        X_aug = np.hstack([X_arr, p1.astype(np.float32)])
        self.stage2_ = self._make_lgbm(n_est2, seed_offset=101)
        self.stage2_.fit(X_aug, y_arr)
        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        p1 = self.stage1_.predict_proba(X_arr)
        X_aug = np.hstack([X_arr, p1.astype(np.float32)])
        return self.stage2_.predict_proba(X_aug)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class TabularMultiModalClassifier(BaseSequenceClassifier):
    """Sequence-level tabular classifier sharing ``MultiModalSequenceExtractor`` with ``multibranch.ipynb``.

    Aggregates per-window branch tensors (mean, std, min, max, last) + static features into
    a single feature row per sequence, then fits any sklearn/LightGBM/XGBoost/CatBoost/DeepLGBM
    estimator with optional wall-clock ``max_candidate_seconds`` timeout enforcement.
    """

    def __init__(
        self,
        extractor: Optional[MultiModalSequenceExtractor] = None,
        augmentor: Optional[TSAugmentor] = None,
        estimator: Optional[Any] = None,
        primary_target: str = "bfrb",
        max_candidate_seconds: Optional[float] = 300.0,
        max_extraction_seconds: Optional[float] = None,
        invalid_candidate_policy: str = "penalize",
        invalid_candidate_score: float = -1.0,
        random_state: int = 42,
    ):
        self.extractor = extractor
        self.augmentor = augmentor
        self.estimator = estimator
        self.primary_target = primary_target
        self.max_candidate_seconds = max_candidate_seconds
        self.max_extraction_seconds = max_extraction_seconds
        self.invalid_candidate_policy = invalid_candidate_policy
        self.invalid_candidate_score = invalid_candidate_score
        self.random_state = random_state

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = super().get_params(deep=deep)
        if deep:
            if self.extractor is None:
                ext = MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
                params.update({f"extractor__{k}": v for k, v in ext.get_params(deep=True).items()})
            if self.augmentor is None:
                aug = TSAugmentor()
                params.update({f"augmentor__{k}": v for k, v in aug.get_params(deep=True).items()})
        return params

    def set_params(self, **params):
        params = dict(params)
        if any(k.startswith("extractor__") for k in params) and params.get("extractor", self.extractor) is None:
            params["extractor"] = MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
        if any(k.startswith("augmentor__") for k in params) and params.get("augmentor", self.augmentor) is None:
            params["augmentor"] = TSAugmentor()
        for key, val in list(params.items()):
            if isinstance(val, str) and (val.startswith("[") or val.startswith("{") or val.startswith("(")):
                params[key] = _structured(val)
        return super().set_params(**params)

    @staticmethod
    def _chunks_to_sequence_matrix(chunks: Mapping[str, Any], seq_order: Sequence[str]) -> np.ndarray:
        """Collapse per-window branch tensors and static features into (n_sequences, n_features)."""
        seq_ids = pd.Series(chunks["sequence_ids"].astype(str))
        groups = seq_ids.groupby(seq_ids, sort=False).indices
        branch_names = sorted(chunks["branches"].keys())
        win_feats: List[np.ndarray] = []
        for b_name in branch_names:
            arr = chunks["branches"][b_name]  # (W, T, C)
            if arr.shape[2] == 0:
                continue
            win_feats.extend([
                arr.mean(axis=1),
                arr.std(axis=1),
                arr.min(axis=1),
                arr.max(axis=1),
                arr[:, -1, :],
            ])
        if chunks["static"].shape[1] > 0:
            win_feats.append(chunks["static"])
        if not win_feats:
            return np.zeros((len(seq_order), 1), dtype=np.float32)
        W_mat = np.nan_to_num(np.hstack(win_feats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        n_feat = W_mat.shape[1]
        out = np.zeros((len(seq_order), n_feat * 2), dtype=np.float32)
        order_index = {str(sid): i for i, sid in enumerate(seq_order)}
        row_index = np.asarray([order_index.get(str(sid), -1) for sid in seq_ids], dtype=np.int32)
        valid = row_index >= 0
        counts = np.bincount(row_index[valid], minlength=len(seq_order)).astype(np.float32)
        sums = np.zeros((len(seq_order), n_feat), dtype=np.float64)
        sums_sq = np.zeros((len(seq_order), n_feat), dtype=np.float64)
        np.add.at(sums, row_index[valid], W_mat[valid].astype(np.float64))
        np.add.at(sums_sq, row_index[valid], np.square(W_mat[valid], dtype=np.float64))
        nonzero = counts > 0
        means = np.zeros_like(sums); means[nonzero] = sums[nonzero] / counts[nonzero, None]
        variance = np.zeros_like(sums)
        variance[nonzero] = np.maximum(sums_sq[nonzero] / counts[nonzero, None] - np.square(means[nonzero]), 0.0)
        out[:, :n_feat] = means.astype(np.float32)
        out[:, n_feat:] = np.sqrt(variance).astype(np.float32)
        out[counts <= 1, n_feat:] = 0.0
        return out

    def fit(self, X: pd.DataFrame, y: Any):
        self.fit_failed_ = False
        self.fit_error_ = None
        self.timed_out_ = False
        self.extraction_timed_out_ = False
        self.extraction_cap_seconds_ = self.max_extraction_seconds
        self.training_cap_seconds_ = self.max_candidate_seconds
        self.cache_stats_delta_ = {}
        cache_before = speed_cache_stats_snapshot()
        self.extraction_seconds_ = 0.0
        budget = float(self.max_candidate_seconds) if self.max_candidate_seconds is not None else None
        self.training_budget_seconds_ = budget
        self.training_budget_elapsed_seconds_ = 0.0
        try:
            ext = clone(self.extractor) if self.extractor is not None else MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions())
            if ext.signal_descriptors is None:
                ext.signal_descriptors = SignalDescriptorOptions()
            ext.validate()
            self.extractor_ = ext
            seq_col = ext.sequence_col
            seq_order = pd.Index(X[seq_col].astype(str).unique(), name=seq_col)
            helper = MultiBranchTSAIClassifier(extractor=ext, primary_target=self.primary_target)
            labels, _ = helper._extract_sequence_labels(X, y)
            labels = labels.reindex(seq_order)
            self.le_ = LabelEncoder().fit(labels.to_numpy())
            self.classes_ = self.le_.classes_
            if len(self.classes_) < 2:
                raise InvalidParams("Need >= 2 classes")

            extraction_started_at = time.monotonic()
            with extraction_deadline_context(self.max_extraction_seconds):
                raw = ext.raw_chunks(X)
                feat = ext.featurize(raw)
                ext.fit_scalers(feat)
                scaled = ext.scale(feat)
                X_tab = self._chunks_to_sequence_matrix(scaled, seq_order)
                self.extraction_seconds_ = float(time.monotonic() - extraction_started_at)
                check_extraction_deadline("tabular extraction complete")
            y_enc = self.le_.transform(labels.to_numpy())

            budget_started_at = time.monotonic()
            est = clone(self.estimator)
            if budget is not None:
                from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutTimeout
                with ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(est.fit, X_tab, y_enc)
                    try:
                        fut.result(timeout=budget)
                    except _FutTimeout as exc:
                        self.timed_out_ = True
                        raise TimeoutError(
                            f"Estimator fit exceeded training budget "
                            f"max_candidate_seconds={budget:.1f}s "
                            f"(t_extract={self.extraction_seconds_:.1f}s excluded)"
                        ) from exc
            else:
                est.fit(X_tab, y_enc)
            self.training_budget_elapsed_seconds_ = float(
                time.monotonic() - budget_started_at)
            self.estimator_ = est
            self.cache_stats_delta_ = speed_cache_stats_delta(cache_before, speed_cache_stats_snapshot())
            self.fit_seconds_ = float(self.training_budget_elapsed_seconds_)
            self.total_seconds_ = float(self.extraction_seconds_ + self.fit_seconds_)
            return self
        except Exception as exc:
            self.cache_stats_delta_ = speed_cache_stats_delta(cache_before, speed_cache_stats_snapshot())
            if isinstance(exc, ExtractionTimeoutError):
                self.extraction_timed_out_ = True
                self.extraction_seconds_ = float(exc.elapsed_seconds)
                self.extraction_cap_seconds_ = float(exc.cap_seconds)
            self.fit_seconds_ = float(getattr(self, "training_budget_elapsed_seconds_", 0.0))
            self.total_seconds_ = float(getattr(self, "extraction_seconds_", 0.0) + self.fit_seconds_)
            self.fit_failed_ = True
            self.fit_error_ = f"{type(exc).__name__}: {exc}"
            if self.invalid_candidate_policy == "raise":
                raise
            self.fit_error_ = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Tabular candidate skipped: {self.fit_error_}", RuntimeWarning)
            return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if getattr(self, "fit_failed_", False) or not hasattr(self, "estimator_"):
            raise RuntimeError(f"Model not fitted: {getattr(self, 'fit_error_', 'unfitted')}")
        seq_col = self.extractor_.sequence_col
        seq_order = pd.Index(X[seq_col].astype(str).unique(), name=seq_col)
        chunks = self.extractor_.transform_chunks(X)
        X_tab = self._chunks_to_sequence_matrix(chunks, seq_order)
        return np.asarray(self.estimator_.predict_proba(X_tab), dtype=np.float32)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        seq_col = self.extractor_.sequence_col
        seq_order = pd.Index(X[seq_col].astype(str).unique(), name=seq_col)
        proba = self.predict_proba(X)
        labels = self.le_.inverse_transform(proba.argmax(axis=1))
        return pd.Series(labels, index=seq_order, name=self.primary_target)

    def score(self, X: pd.DataFrame, y: Any, sample_weight=None) -> float:
        if getattr(self, "fit_failed_", False):
            return float(self.invalid_candidate_score)
        try:
            preds = self.predict(X)
            helper = MultiBranchTSAIClassifier(extractor=self.extractor_, primary_target=self.primary_target)
            labels, _ = helper._extract_sequence_labels(X, y)
            labels = labels.reindex(preds.index)
            if self.primary_target == "bfrb":
                return float(competition_score(labels, preds)["competition_score"])
            return float(f1_score(labels, preds, average="macro", zero_division=0))
        except Exception as exc:
            if self.invalid_candidate_policy == "raise":
                raise
            warnings.warn(f"Tabular scoring failed: {exc}", RuntimeWarning)
            return float(self.invalid_candidate_score)
