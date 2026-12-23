# CMI Bayes speed changes, 23 Dec 2026

Keith authorised points 1,2,3,5,6,9,10,16,22 only. No Kaggle run pushed/started.
Running v3 untouched. Batch 64, epochs 100, n_iter 37, dense 128-512,
branch 200-800, expanded knobs, 1200s cap, early stopping / regularisation /
augmentation / architecture caps unchanged.

Applied as a three-way patch (Kaggle v3 snapshot -> speed version) onto this
repo's older `src/utils.py`, preserving repo code. Newer Kaggle-only changes
from the snapshot (composite target, mixup, phase head, EMA) were not imported;
the repository's existing behavior for these remained intact while the speed
changes were integrated.
Integrated into the existing `notebooks/multibranch.ipynb` (1200-second
candidate cap; grid/Bayes/evolutionary search use `n_jobs = -1` to use every
available GPU).
Smoke test:
`tests/test_cmi_bayes_speed_smoke.py`.

## Per point

1. **Partial-epoch timeout scoring** (`MultiBranchTSAIClassifier._fit_impl`,
   `_evaluate_candidate_cv`): budget check no longer raises. Extraction
   overrunning still trains >=1 epoch. End-of-epoch estimate (last epoch
   seconds x1.1 safety) stops before an epoch that would overrun 1200s.
   The current epoch finishes; training stops before starting the next epoch.
   Best weights are copied/restored only when `restore_best_weights=True`;
   otherwise the last completed epoch is scored. Sets `timed_out_` without
   failing the candidate. Timeout in CV scoring maps to penalised valid 0.0,
   never -1.
2. **FP16 AMP** (`_autocast`, `_grad_scaler` helpers; training loop):
   autocast forward, logits `.float()` so focal/CE loss is FP32 outside
   autocast, `scaler.scale(loss).backward()`, `unscale_` before grad clip,
   `scaler.step/update`. CPU/no-CUDA: nullcontext +
   disabled scaler (smoke-tested).
3. **Feature cache** (`MultiModalSequenceExtractor.raw_chunks/featurize`
   wrappers, module-level `_SPEED_CACHE`, `CACHE_VERSION=speed-v1-2026-12-23`):
   extractors are cloned per candidate so cache is module-level, thread-locked.
   Raw key = frame fingerprint (columns/shape/hash_pandas_object) + semantic
   extractor config excluding static/descriptor-only settings. Featurize key =
   chunk content hash (branches/masks/present/sequence_ids) + all extractor
   settings + expected static column set (top-k state). Caches pre-normalisation
   features (scale() still per candidate). Deep-copied in/out, mutation-safe.
   Stats in `SPEED_CACHE_STATS`.
5. **No per-batch sync** (`_stage_chunks`, `_slice_batch`, training loop):
   train/val chunks converted to tensors once, GPU-resident (pinned-CPU
   fallback on OOM), labels staged too. Batches index tensors; sensor-drop
   done with tensor ops. Loss/correct are FP32/long GPU accumulators,
   `.item()` once per epoch. `zero_grad(set_to_none=True)` retained.
6. **GPU-pinned parallel search** (`MultiBranchSearchCV`,
   `MultiBranchGASearchCV`): with multiple CV splits, evaluate one candidate
   and queue its folds across all available GPUs; with a single split, evaluate
   multiple candidates concurrently, one per GPU. Evolutionary candidates are
   evaluated concurrently within each population; cache hits are reused before
   dispatch. Threads pin each fold or candidate via `estimator__device` and
   thread-local `set_device`. Bayes retains parent-only skopt ask/tell and
   ordered results; grid results remain in parameter-grid order. Sequential
   when only one GPU worker is requested or available. Bayes' initial
   candidate remains unpaired, though its folds can still use multiple GPUs.
   The evolutionary notebook space mirrors Bayesian values using `ECat` and
   `EFloat`; all three modes receive the same `max_candidate_seconds` and
   `restore_best_weights=False` search settings.
9. **cudnn.benchmark=True** at import, in fit, and in parallel threads.
   Note: epoch 1 pays kernel autotune sweep per new shape.
10. **Validation** (`_evaluate_chunks`): `inference_mode`, eval batch
    max(256, 4x64)=256, AMP forward, FP32 loss, GPU accumulators.
    OOM fallback 256->128->64 with empty_cache between retries.
16. **Checkpoint/resume** (`HierarchicalBayesSearchCV` new params
    `checkpoint_path`, `resume_from_checkpoint`; helpers
    `_write/_read_bayes_checkpoint`): atomic tmp+replace JSON after every
    candidate to `/kaggle/working/bayes_checkpoint.json` by default on Kaggle
    (or `CMI_BAYES_CHECKPOINT` env / explicit path). Payload: keys, x_obs,
    y_obs, params, fold_scores, times, n_iter, best_score, random_state,
    cache_version. Resume: tells x_obs/y_obs, `n_initial_points=0`, continues
    to n_iter. Resume is opt-in (`resume_from_checkpoint=True`) so a fresh
    run never silently inherits a stale checkpoint.
22. **Timing split**: `extraction_seconds_` (raw+featurize+val transform),
    per-epoch `history_['extract_seconds'|'train_seconds'|'val_seconds']`,
    verbose epoch line shows t_extract/t_train/t_val. perf_counter with
    cuda synchronize only at train/val boundaries.

## Validation (local CPU smoke, torch 2.16.0+cpu, sklearn 1.5.2, skopt 0.10.2)

`smoke_test.py`, synthetic CMI df (1440x341), tiny Conv1d:
- AMP guard CPU: autocast no-op, scaler disabled. PASS
- Cache: raw miss->hit, feat miss->hit across fresh extractors, identical
  static matrix, mutating returned static does not poison cache. PASS
- Tiny fit 3 epochs, timing history populated. PASS
- Timeout budget 0.001s, epochs=100: stopped after epoch 1, timed_out=True,
  fit_failed=False, score 0.0 valid. PASS
- Bayes n_iter=3 checkpoint written (3 x_obs, cache_version recorded);
  resume to n_iter=5 ran only 2 more, 5 x_obs. PASS
- Real skopt ask(n_points=2)/tell pair after initial tell. PASS
- `py_compile` all src files; notebook JSON valid, 37 cells, changed cells
  [0,5]; repacked Cell 0 zip utils.py byte-identical to src/utils.py. PASS

Not validated locally (no GPU here): AMP speed/numerics on T4, dual-GPU
thread throughput, GPU-resident staging memory, Muon+GradScaler interaction.
First Kaggle run should be watched on candidate 1-3 for NaN/OOM.

## Risks / DeepSeek-sensitive choices

- Threads share global RNG/module state; per-fold/candidate seeds are set
  inside fit, but concurrent fits can interleave torch/numpy RNG draws.
  Scores may differ slightly from sequential even for identical params.
- Two candidates share CPU for extraction; cache helps after first build per
  config, but first pair may contend.
- GPU-resident staging doubles chunk memory (numpy + tensors). OOM fallback
  is per-tensor pinned CPU; a mid-staging OOM could leave mixed residency,
  handled by non_blocking transfer in _slice_batch.
- Best-state CPU cloning happens only when `restore_best_weights=True`.
- Cache key hashing chunk bytes each featurize call costs some CPU;
  still far cheaper than tsfresh/tsfel recompute. Cache grows unbounded
  across 37 candidates: watch Kaggle RAM, many distinct extractor configs
  each retain raw+feat copies.
- Checkpoint x_obs JSON-encodes non-scalar categories; resume verified in
  smoke with scalar space only. Tuple-categorical resume should be checked
  on first real resume.
- predict_window_proba (candidate scoring/TTA) deliberately untouched:
  still FP32, batch 64, no_grad. Scoring cost unchanged.

## Git branch/path finding

Local Data-Projects clone `~/workspace/novartis-runs-2026-12-20/repo` is on
`Novartis/develop` (only branch present locally/remotely in that clone),
tree has Novartis/ plus other project folders, no CMI/multibranch folder.
CMI notebook does not obviously belong on Novartis/develop. Nothing
committed/pushed; parent/Keith to decide branch and path (suggestion:
new branch e.g. `cmi/multibranch-speed` with `cmi-multibranch/` containing
notebook + src/ + CHANGES.md). Note that clone also has pre-existing
modified Novartis notebooks in its working tree, untouched by this work.

Repo adaptation notes: added `max_candidate_seconds=None` param to
`MultiBranchTSAIClassifier` (absent in this repo, present in Kaggle snapshot)
and fixed checkpoint JSON serialisation of numpy scalars (np.int64 was
stringified by `default=str`, breaking resume tell()).
