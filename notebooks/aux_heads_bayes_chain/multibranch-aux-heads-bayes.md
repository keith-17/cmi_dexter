# Multi-Branch Modular Stack (`tsai` + `tsaug` + `tsfel`/`tsfresh`/`pycatch22`/`tsflex`/`seglearn`/`sktime` + `signal_descriptors`)

This notebook drives the CMI BFRB detection pipeline with genuine open-source time-series libraries and pluggable domain feature families:
- **Data Augmentation (`augmentation.TsaugAdapter` -> `tsaug`)**: Time-warping, cropping, multiplicative drift, jitter, relative noise, time-shifting, temporal masking, channel drop, modality dropout (`thm`/`tof`), and optional per-modality augmentation with quaternion unit-norm protection.
- **Open-Source Static Backends (`FEATURE_REGISTRY`)**: Real `tsfel` (including `fractal` domain), `tsfresh`, `pycatch22`, `tsflex` (including MIT `sleep_analysis` multi-scale actigraphy features), `seglearn`, and `sktime`, all rate-adapted to IMU (`100 Hz`) and Thermopile/ToF (`20 Hz`).
- **Modular Signal Descriptors (`signal_descriptors`)**: Dynamic kinematics (`dyn_local_baseline_amplitude`, `dyn_quiescent_jerk_floor`, `dyn_acc_gyro_envelope_corr`, `dyn_posture_covariance_trace`, `dyn_vector_delta_cv`), Walch DoG variability, Baevsky stress index, parabolic-sublag ACF periodicity, Hann PSD, signal quality, and branch drift with canonical mathematical naming.
- **Pluggable Domain Feature Families (`features.*`)**: Handedness canonicalization, zero-phase filtering, orientation/posture (`rot6d`, geodesic distance, gravity tilt), multiaxial vibration + Welch PSD, 5x8x8 ToF spatial blobs/gradients/blocks, ToF approach/recession kinematics, thermal flux & spatial gradients, mixed-rate cross-modal lagged correlations & coherence, peak/burst/DWT/complexity, multi-scale windows, and sequence-level aggregation.
- **Competition Scorer**: Exact `(binary_f1 + gesture_f1) / 2` metric evaluated on holdout.
- **Separate Search Spaces**: Edit `GRID_PARAM_SPACE`, `BAYESIAN_PARAM_SPACE`, or `EVOLUTIONARY_PARAM_SPACE` in their own dedicated cells under `# Params` with zero `.update()` calls.
- **Pretraining & Masked-Signal SSL (`pretraining_ssl_utils`)**: Optional PyTorch supervised gesture pretraining, masked-signal SSL reconstruction, and head warmup (all set to `0` by default).
- **Optional Ensemble Bundles**: Only candidate results (CSV/JSON) and best-candidate weights/config/manifest are saved; no data or submission files.


import os as _os
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_thread_variable, "1")
import os
import json
import sys
import warnings
import subprocess as _subprocess
import sys as _sys
_subprocess.check_call([_sys.executable, '-m', 'pip', 'install', '-q', 'pycatch22'])
import importlib
from pathlib import Path
from datetime import datetime
from IPython.display import Image, display

import numpy as np
import pandas as pd
import torch
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

warnings.filterwarnings('ignore')

# Local path routing
current_dir = os.getcwd()
workspace_root = current_dir
if os.path.basename(current_dir) == 'notebooks':
    workspace_root = os.path.dirname(current_dir)

src_path = os.path.join(workspace_root, 'src')
sys.path.insert(0, workspace_root)
sys.path.insert(0, src_path)

# Robust Kaggle path routing (handles nested folders and symlinks from zip uploads)
if os.path.exists('/kaggle/input'):
    for root, dirs, files in os.walk('/kaggle/input', followlinks=True):
        if 'utils.py' in files or 'base_utils.py' in files or 'pretraining_ssl_utils.py' in files:
            if root not in sys.path:
                sys.path.insert(0, root)

sys.path.insert(0, src_path)

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

try:
    import skopt
    from skopt.space import Categorical, Integer, Real
    SKOPT_AVAILABLE = True
except ImportError:
    Categorical = Integer = Real = None
    SKOPT_AVAILABLE = False

import base_utils
import pretraining_ssl_utils
import utils
importlib.reload(utils)
from utils import (
    MultiModalSequenceExtractor,
    SignalDescriptorOptions,
    TSAugmentor,
    MultiBranchTSAIClassifier,
    ECat,
    EInt,
    EFloat,
    GASearchCV,
    HierarchicalGASearchCV,
    MultiBranchSearchCV,
    build_quick_results_df,
    evaluate_holdout,
    prepare_bayesian_space,
    prepare_evolutionary_space,
    compute_permutation_importance,
    candidate_score,
    deduplicate_param_grid,
    run_validation_searches,
    find_data_root,
    library_status,
    make_synthetic_cmi_df,
)

print('Imports loaded successfully')
print('Library availability:', library_status())
print('CUDA available:', torch.cuda.is_available(), '| Device count:', torch.cuda.device_count())
warnings.filterwarnings('always', message='Candidate skipped', category=RuntimeWarning)

from parameter_report_utils import write_parameter_report
from fold_time_utils import collect_candidate_time_series, plot_candidate_time_distributions, plot_fold_time_distribution
from search_analysis_utils import collect_search_candidate_records, plot_search_population_analysis, summarize_search_population




# Setup

experiment_name = 'multibranch_bfrb'

# Supported targets: 'bfrb', 'gesture_action', 'orientation', 'gesture', 'gesture_position'
TARGET_COL = 'bfrb'

# Use sample.csv for a quick smoke test; set False for full train.csv
use_sample_data = False
sample_file = 'sample.csv'

search_mode = 'bayes'  # Choose 'bayes', 'evo', or 'grid'
random_state = 42
n_splits = 1           # Keith 2 Jan 2027: quick base single fold, 10-iteration Bayes, auxiliary heads on

train_size = 0.8
n_iter = 10  # Keith 2 Jan 2027: 10 iterations Bayes with auxiliary heads
max_candidate_seconds = 900  # 15-minute fold fit cap; extraction capped in space at 900s, min 20 epochs
evolution_max_candidate_seconds = 400  # fit cap, minimum 10 epochs below
evolution_min_epochs = 10
evolution_max_extraction_seconds = 150
verbose = 3  # ONE knob, passed straight through: 0 = silent; >0 = candidate scores + per-epoch lines (sklearn grid/best-params needs 3 to show scores)
error_score = -1.0     # finite penalty; valid F1 scores are >= 0
n_jobs = -1  # Use every available GPU for grid, Bayes, and evolutionary search
refit = True           # refit best CV candidate: required for best-weights bundle + holdout (False gave bundle None)

# Evolutionary controls: initial population plus configured generations
population_size = 10
generations = 7  # gen 0 + 7 = 8 generations total, 80 candidates
tournament_size = 2
elitism = True  # best 1 copied unchanged
crossover_probability = 0.7
mutation_probability = 0.02
elite_reevaluation_folds = 3  # top elites re-scored on 3 folds after 1-fold search
elite_reevaluation_count = 3

# Evolution run settings (29 Dec): 1 fold per candidate during search (cheap fitness,
# candidates parallel across GPUs), 5-minute cap, 50 epochs, patience 1, cosine LR
# scheduler with learning rate as a gene; top elites re-evaluated on 3 folds.
# Bayes keeps n_splits=2 above; flipping search_mode to 'evo' applies these.
if search_mode == 'evo':
    n_splits = 1
    evolution_max_candidate_seconds = 400  # fit cap; min_epochs=10 overrides it until epoch 10
    evolution_min_epochs = 10
    evolution_max_extraction_seconds = 150  # 2.5 minutes extraction

INVALID_CANDIDATE_POLICY = 'penalize'  # 'raise' for debugging

orientation_filter_list = []
gesture_position_filter_list = []
gesture_filter_list = []
target_only_bool = False

# Run trained-model permutation importance after the search (slow; set False to skip)
run_permutation_importance = False
save_ensemble_bundle = True   # Save best candidate weights + config + manifest (candidate results CSV/JSON always saved)
save_oof = False              # Opt in to saving OOF probabilities in the ensemble bundle

search_mode = str(search_mode).strip().lower()
if search_mode not in ('evo', 'bayes', 'grid'):
    raise ValueError("search_mode must be 'evo', 'bayes', or 'grid'")

results_dir = Path(workspace_root) / f'results_{experiment_name}_{TARGET_COL}_{search_mode}'
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

if n_splits <= 1:
    cv_object = GroupShuffleSplit(
        n_splits=1,
        test_size=(1.0 - train_size),
        random_state=random_state,
    )
else:
    cv_object = GroupKFold(n_splits=n_splits)

VALIDATION_PARAM_SPACE = {
    'validation_mode': ['sequence'],
    'group_column': ['subject'],
}




# Prep

# Load and prepare training data without retaining a second sensor frame.
data_root = find_data_root()
sample_path = data_root / sample_file
if not sample_path.exists():
    local_sample = Path(workspace_root) / 'data' / sample_file
    if local_sample.exists():
        sample_path = local_sample

if use_sample_data and sample_path.exists():
    data_path = sample_path
elif (data_root / 'train.csv').exists():
    data_path = data_root / 'train.csv'
elif sample_path.exists() and not Path('/kaggle/input').is_dir():
    data_path = sample_path
else:
    data_path = data_root / 'train.csv'

if data_path.exists():
    sensor_columns = [
        column for column in pd.read_csv(data_path, nrows=0).columns
        if column.startswith(('acc_', 'rot_', 'tof_', 'thm_'))
    ]
    try:
        train_df = pd.read_csv(data_path, dtype={column: np.float32 for column in sensor_columns}, engine='pyarrow')
        print('train.csv loaded with pyarrow engine')
    except Exception as _pyarrow_error:
        print('pyarrow csv load unavailable, falling back:', _pyarrow_error)
        train_df = pd.read_csv(data_path, dtype={column: np.float32 for column in sensor_columns})
    print(f'Using {data_path}: {train_df["sequence_id"].nunique()} sequences')
elif Path('/kaggle/input').is_dir():
    raise FileNotFoundError(
        f'Could not find train.csv (checked {data_root}). '
        'Ensure the cmi-detect-behavior-with-sensor-data competition dataset is attached to the Kaggle notebook.'
    )
else:
    train_df = make_synthetic_cmi_df(n_subjects=8, sequences_per_subject=4, n_timesteps=80, random_state=random_state)
    sensor_columns = [c for c in train_df.columns if c.startswith(('acc_', 'rot_', 'tof_', 'thm_'))]
    print(f'Using synthetic CMI dataset fallback: {train_df["sequence_id"].nunique()} sequences')

train_df['gesture'] = train_df['gesture'].fillna('non_bfrb').astype(str)
train_df['orientation'] = train_df.get('orientation', pd.Series('Seated Straight', index=train_df.index)).fillna('Unknown').astype(str)
if 'sequence_type' in train_df.columns:
    train_df['is_target'] = train_df['sequence_type'].eq('Target').astype(np.uint8)
else:
    train_df['is_target'] = train_df.get('is_target', pd.Series(1, index=train_df.index)).astype(np.uint8)
train_df['bfrb'] = train_df['gesture'].where(train_df['is_target'].eq(1), 'non_bfrb')

gesture_parts = {gesture: gesture.split(' - ') for gesture in train_df['gesture'].unique()}
train_df['gesture_position'] = train_df['gesture'].map({gesture: parts[0] for gesture, parts in gesture_parts.items()})
train_df['gesture_action'] = train_df['gesture'].map({gesture: parts[-1] for gesture, parts in gesture_parts.items()})

if TARGET_COL not in {'bfrb', 'gesture_action', 'orientation', 'gesture', 'gesture_position'}:
    raise ValueError('Unsupported TARGET_COL.')

keep_rows = pd.Series(True, index=train_df.index)
if orientation_filter_list:
    keep_rows &= train_df['orientation'].isin(orientation_filter_list)
if gesture_position_filter_list:
    keep_rows &= train_df['gesture_position'].isin(gesture_position_filter_list)
if gesture_filter_list:
    keep_rows &= train_df['gesture'].isin(gesture_filter_list)
if target_only_bool:
    keep_rows &= train_df['is_target'].eq(1)
if not keep_rows.all():
    train_df = train_df.loc[keep_rows].copy()
del keep_rows, gesture_parts

quaternion_cols = ['rot_w', 'rot_x', 'rot_y', 'rot_z']
quaternions = train_df[quaternion_cols].to_numpy(dtype=np.float64)
valid_quaternion = np.isfinite(quaternions).all(axis=1) & (np.linalg.norm(quaternions, axis=1) > 0)
orientation_available = pd.Series(valid_quaternion, index=train_df.index).groupby(train_df['sequence_id']).any()
excluded_orientation_ids = orientation_available.index[~orientation_available].tolist()
if excluded_orientation_ids:
    print(f'Excluding {len(excluded_orientation_ids)} sequences with no valid orientation before splitting.')
    train_df = train_df[~train_df['sequence_id'].isin(excluded_orientation_ids)].copy()

del quaternions, valid_quaternion, orientation_available

train_df[TARGET_COL] = train_df[TARGET_COL].fillna('non_bfrb').astype(str)
if TARGET_COL == 'bfrb':
    assert train_df['is_target'].eq(0).any(), 'Training data must include non-target sequences.'
    assert train_df[TARGET_COL].nunique() == 9, f'Expected 9 bfrb classes, found {train_df[TARGET_COL].nunique()}.'
print(f'Target: {TARGET_COL}; sequences after filters: {train_df["sequence_id"].nunique()}')




# Keep complete sequences available; each selected validation protocol splits them
# before extraction and scaling. Sequence splitting remains the default.
experiment_df = train_df
del train_df
print('Available sequences:', experiment_df['sequence_id'].nunique())




extractor = MultiModalSequenceExtractor(
    signal_descriptors=SignalDescriptorOptions(),
    imu_native_sampling_rate=100.0,
    rot_native_sampling_rate=100.0,
    thm_native_sampling_rate=20.0,
    tof_native_sampling_rate=20.0,
)

clf = MultiBranchTSAIClassifier(
    extractor=extractor,
    augmentor=TSAugmentor(prob=0.0, per_aug_prob=0.0, random_state=random_state),
    primary_target=TARGET_COL,
    arch='Conv1d',
    dropout=0.0,
    branch_dropout=0.0,
    conv_dropout=0.0,
    static_dropout=0.0,
    fusion_dropout=0.0,
    weight_decay=0.0,
    label_smoothing=0.0,
    max_candidate_seconds=max_candidate_seconds,
    invalid_candidate_policy=INVALID_CANDIDATE_POLICY,
    candidate_failure_log=str(results_dir / f'{timestamp}_candidate_failures.jsonl'),
    verbose=verbose,
    random_state=random_state,
)
pipeline = Pipeline([('estimator', clf)])




# Params

Search spaces are organised into three separate, self-contained cells (`GRID_PARAM_SPACE`, `BAYESIAN_PARAM_SPACE`, and `EVOLUTIONARY_PARAM_SPACE`) with zero `.update()` calls:

1. **Clean Starting Combination for Bayesian Search**: Iteration 0 deterministically starts with augmentations switched off (`prob=0.0`, `per_aug_prob=0.0`), minimal regularization (`weight_decay=0.0`, `label_smoothing=0.0`), and all dropouts set to `0.0` (`dropout=0.0`, `branch_dropout=0.0`, `conv_dropout=0.0`, `static_dropout=0.0`, `fusion_dropout=0.0`).
2. **Feature Extractions (3 Options Each)**: Every feature-extraction mode (`acc_modes`, `rotation_modes`, `thm_modes`, `tof_modes`, `static_backend`, `static_channels`, `tsfel_domains`, and `noop__motion_stats`, `noop__periodicity`, `noop__spectral_stats`, `noop__power_branches`, `noop__signal`, `noop__quality`) exposes 3 options.
3. **One Simplest Architecture + Small Size Range**: Fixes `estimator__arch` to `'Conv1d'` and explores a compact range of sizes (`branch_filters`: `[64, 96, 128]`, `branch_depth`: `[2, 3]`, `branch_units`: `[64, 96, 128]`, `fusion_units`: `[64, 96, 128]`, `dense_units`: `[64, 96, 128]`).
4. **Minimal Regularization Exploration (2 Options)**: Dropouts explore `[0.0, 0.1]`, weight decay explores `[0.0, 1e-5]`, and label smoothing explores `[0.0, 0.05]`.


## Grid

GRID_PARAM_SPACE = {
    # Auxiliary heads + spectrogram branch (Keith 2 Jan 2027: exposed in every search space)
    'estimator__use_spectrogram_branch': [True, False],
    'estimator__spectrogram_n_fft': [64],
    'estimator__spectrogram_hop_length': [16],
    'estimator__spectrogram_filters': [32],
    'estimator__spectrogram_depth': [2],
    'estimator__spectrogram_kernel_size': [3],
    'estimator__spectrogram_dropout': [0.1],
    'estimator__spectrogram_channels': [6],
    'estimator__spectrogram_log_scale': [True],
    'estimator__use_auxiliary_heads': [True],
    'estimator__use_gesture_auxiliary_head': [True],
    'estimator__use_orientation_auxiliary_head': [True],
    'estimator__use_phase_auxiliary_head': [True],
    'estimator__gesture_auxiliary_loss_weight': [0.2],
    'estimator__orientation_auxiliary_loss_weight': [0.2],
    'estimator__phase_auxiliary_loss_weight': [0.2],
    # ----------------------------------------------------------
    # AUGMENTOR (single-candidate: matches 84.12% run, no augmentation)
    # ----------------------------------------------------------
    'estimator__augmentor__prob': [0.0],
    'estimator__augmentor__per_aug_prob': [0.0],
    'estimator__augmentor__augmentations': [None],
    'estimator__augmentor__n_copies': [1],
    'estimator__augmentor__jitter_sigma': [0.0],
    'estimator__augmentor__noise_std': [0.0],
    'estimator__augmentor__scaling_sigma': [0.0],
    'estimator__augmentor__warp_sigma': [0.0],
    'estimator__augmentor__warp_num_knots': [2],
    'estimator__augmentor__time_warp_max_speed_ratio': [1.0],
    'estimator__augmentor__time_warp_n_speed_change': [3],
    'estimator__augmentor__time_shift_frac': [0.0],
    'estimator__augmentor__crop_frac_range': [(1.0, 1.0)],
    'estimator__augmentor__temporal_num_masks': [0],
    'estimator__augmentor__temporal_mask_frac': [0.0],
    'estimator__augmentor__temporal_mask_fill': ['ffill'],
    'estimator__augmentor__channel_drop_prob': [0.0],
    'estimator__augmentor__sensor_drop_prob': [0.0],
    'estimator__augmentor__sensor_drop_joint_prob': [0.0],
    'estimator__augmentor__per_modality_augmentation': [False],
    'estimator__augmentor__random_state': [42],

    # ----------------------------------------------------------
    # EXTRACTOR CORE & MODALITY CONTROL (84.12% run)
    # ----------------------------------------------------------
    'estimator__extractor__sequence_col': ['sequence_id'],
    'estimator__extractor__counter_col': ['sequence_counter'],
    'estimator__extractor__row_sampling_rate': [100.0],
    'estimator__extractor__align_mode': ['time'],
    'estimator__extractor__resample_method': ['poly'],
    'estimator__extractor__imu_native_sampling_rate': [100.0],
    'estimator__extractor__rot_native_sampling_rate': [100.0],
    'estimator__extractor__thm_native_sampling_rate': [20.0],
    'estimator__extractor__tof_native_sampling_rate': [20.0],
    'estimator__extractor__imu_target_sampling_rate': [None],
    'estimator__extractor__rot_target_sampling_rate': [None],
    'estimator__extractor__thm_target_sampling_rate': [None],
    'estimator__extractor__tof_target_sampling_rate': [None],
    'estimator__extractor__window_seconds': [2.5],
    'estimator__extractor__stride_ratio': [0.75],
    'estimator__extractor__final_window_mode': ['overlap'],
    'estimator__extractor__max_windows_per_sequence': [200],
    'estimator__extractor__window_cap_policy': ['uniform'],
    'estimator__extractor__modalities': ['all'],
    'estimator__extractor__canonicalize_handedness': [False],
    'estimator__extractor__handedness_col': ['handedness'],
    'estimator__extractor__imu_feature_preset': [None],
    'estimator__extractor__linear_acc_frame': ['body'],
    'estimator__extractor__lag_diff_scales': [None],
    'estimator__extractor__filter_mode': ['none'],
    'estimator__extractor__tof_spike_threshold': [None],
    'estimator__extractor__tof_invalid_sentinels': [(-1.0,)],
    'estimator__extractor__baseline_mode': ['none'],
    'estimator__extractor__min_observed_fraction': [0.0],
    'estimator__extractor__scale_observed_only': [False],
    'estimator__extractor__descriptor_naming': ['canonical'],
    'estimator__extractor__window_seconds_list': [None],
    'estimator__extractor__sequence_aggregation_features': [False],
    # None disables skew-based problematic sequence filtering.
    'estimator__extractor__ideal_skew_threshold': [None],
    'estimator__extractor__problematic_features_threshold': [6],

    # ----------------------------------------------------------
    # EXTRACTOR MODES (84.12% run)
    # ----------------------------------------------------------
    'estimator__extractor__acc_modes': ['raw'],
    'estimator__extractor__use_acc_magnitude': [True],
    'estimator__extractor__use_linear_acc_magnitude': [True],
    'estimator__extractor__linear_acc_mode': ['baseline'],
    'estimator__extractor__highpass_hz': [0.3],
    'estimator__extractor__use_highpass_fallback': [True],
    'estimator__extractor__rotation_modes': ['quaternion|euler|angular_velocity'],
    'estimator__extractor__fix_quaternion_sign': [True],
    'estimator__extractor__thm_modes': ['centered_diff'],
    'estimator__extractor__tof_modes': ['pooled_stats|sensor_stats'],
    'estimator__extractor__tof_fill_mode': ['far_500'],

    # ----------------------------------------------------------
    # PLUGGABLE DOMAIN FEATURE FAMILIES (FEATURE_REGISTRY)
    # ----------------------------------------------------------
    'estimator__extractor__orientation_features': [False],
    'estimator__extractor__vibration_features': [False],
    'estimator__extractor__tof_spatial_features': [False],
    'estimator__extractor__tof_temporal_features': [False],
    'estimator__extractor__thermal_features': [False],
    'estimator__extractor__cross_modal_features': [False],
    'estimator__extractor__events_complexity_features': [False],
    'estimator__extractor__extra_feature_families': [None],

    # ----------------------------------------------------------
    # OPEN-SOURCE STATIC BACKENDS
    # ----------------------------------------------------------
    'estimator__extractor__static_backend': ['none'],
    'estimator__extractor__static_channels': ['acc_mag|ang_speed'],
    'estimator__extractor__tsfel_domains': ['statistical'],
    'estimator__extractor__tsfel_features': [None],
    'estimator__extractor__tsfresh_profile': ['minimal'],
    'estimator__extractor__tsfresh_fft_bands': [((0.5, 1.5), (1.5, 4.0), (4.0, 8.0), (8.0, 12.0))],
    'estimator__extractor__static_clip': [10.0],

    # ----------------------------------------------------------
    # SIGNAL DESCRIPTORS (84.12% run)
    # ----------------------------------------------------------
    'estimator__extractor__signal_descriptors__motion_stats': ['acc_ac_rms|axis_rms|jerk_rms|rotation_mean|rotation_rms'],
    'estimator__extractor__signal_descriptors__periodicity': ['acf_harmonic_checked'],
    'estimator__extractor__signal_descriptors__spectral_stats': ['all'],
    'estimator__extractor__signal_descriptors__quality': ['features'],
    'estimator__extractor__signal_descriptors__signal': ['linear'],
    'estimator__extractor__signal_descriptors__band': [(0.5, 15.0)],
    'estimator__extractor__signal_descriptors__bands': [((0.5, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 15.0))],
    'estimator__extractor__signal_descriptors__min_cycles': [2.0],
    'estimator__extractor__signal_descriptors__min_samples': [16],
    'estimator__extractor__signal_descriptors__max_gap_samples': [2],
    'estimator__extractor__signal_descriptors__acf_harmonic_tolerance': [0.15],
    'estimator__extractor__signal_descriptors__spectral_neighbourhood_hz': [0.75],
    'estimator__extractor__signal_descriptors__detrend': ['linear'],
    'estimator__extractor__signal_descriptors__cadence_band': [(1.2, 3.5)],
    'estimator__extractor__signal_descriptors__min_cadence_strength': [0.2],
    'estimator__extractor__signal_descriptors__power_branches': ['imu'],
    'estimator__extractor__signal_descriptors__nyquist_policy': ['clip'],

    # ----------------------------------------------------------
    # MODEL ARCHITECTURE (84.12% run: BiGRU + Attention)
    # ----------------------------------------------------------
    'estimator__arch': ['Conv1d', 'coord_temp_cnn_mhsa']  # Keith 2 Jan: Conv1d base + best-performing coord architecture only,
    'estimator__imu_arch': [None],
    'estimator__thm_arch': [None],
    'estimator__tof_arch': [None],
    'estimator__branch_filters': [128],
    'estimator__branch_depth': [3],
    'estimator__branch_kernel_size': [7],
    'estimator__branch_units': [225],
    'estimator__inception_bottleneck': [True],
    'estimator__inception_residual': [True],
    'estimator__conv_coord': [False],
    'estimator__branch_sa': [False],
    'estimator__branch_se': [None],
    'estimator__fcn_separable': [False],
    'estimator__fcn_residual': [True],
    'estimator__xcm_window_perc': [1.0],

    # ----------------------------------------------------------
    # ATTENTION & TOF
    # ----------------------------------------------------------
    'estimator__attention_heads': [4],
    'estimator__pooling_mode': ['attention'],
    'estimator__attention_units': [64],
    'estimator__tof_spatial_mode': ['auto'],
    'estimator__tof_spatial_filters': [8],
    'estimator__tof_spatial_kernel': [3],

    # ----------------------------------------------------------
    # TRANSFORMER / RNN SPECIFICS
    # ----------------------------------------------------------
    'estimator__tst_d_ff_mult': [2.0],
    'estimator__tst_attn_dropout': [0.0],
    'estimator__tst_res_attention': [True],
    'estimator__tst_pre_norm': [False],
    'estimator__tst_pe': ['zeros'],
    'estimator__rnn_bidirectional': [True],

    # ----------------------------------------------------------
    # FUSION & DENSE LAYERS (84.12% run)
    # ----------------------------------------------------------
    'estimator__static_units': [100],
    'estimator__static_top_k': [None],
    'estimator__static_layers': [1],
    'estimator__fusion_type': ['attention'],
    'estimator__fusion_units': [128],
    'estimator__dense_units': [128],
    'estimator__dense_layers': [1],

    # ----------------------------------------------------------
    # REGULARIZATION (84.12% run)
    # ----------------------------------------------------------
    'estimator__activation': ['relu'],
    'estimator__use_batchnorm': [True],
    'estimator__dropout': [0.0],
    'estimator__branch_dropout': [0.0],
    'estimator__conv_dropout': [0.1],
    'estimator__static_dropout': [0.5],
    'estimator__fusion_dropout': [0.0],
    'estimator__weight_decay': [0.0],
    'estimator__label_smoothing': [0.0],

    # ----------------------------------------------------------
    # OPTIMIZER & SCHEDULER (Cosine LR, 200 epochs)
    # ----------------------------------------------------------
    'estimator__primary_target': [TARGET_COL],
    'estimator__max_candidate_seconds': [max_candidate_seconds],
    'estimator__max_extraction_seconds': [None],
    'estimator__optimizer_name': ['adamw'],
    'estimator__learning_rate': [1e-4],
    'estimator__momentum': [0.9],
    'estimator__gradient_clip_norm': [None],
    'estimator__loss_name': ['focal'],
    'estimator__focal_gamma': [2.0],
    'estimator__class_weight_mode': ['balanced'],
    'estimator__use_lr_scheduler': [True],
    'estimator__lr_scheduler_type': ['cosine'],
    'estimator__lr_factor': [0.5],
    'estimator__lr_patience': [50],
    'estimator__min_lr': [1e-07],
    'estimator__cosine_t_max': [200],

    # ----------------------------------------------------------
    # TRAINING ENV & EVALUATION (200 epochs, no early stopping)
    # ----------------------------------------------------------
    'estimator__warmup_epochs': [0],
    'estimator__epochs': [200],
    'estimator__min_epochs': [0],
    'estimator__batch_size': [128],
    'estimator__validation_split': [0.15],
    'estimator__validation_group_column': [None],
    'estimator__early_stopping_patience': [0],
    'estimator__restore_best_weights': [False],
    'estimator__sequence_aggregation': ['mean_proba'],

    # ----------------------------------------------------------
    # PRETRAINING & MASKED-SIGNAL SSL (all disabled = 0 by default)
    # ----------------------------------------------------------
    'estimator__pretraining_mode': ['none'],
    'estimator__pretraining_source': ['all'],
    'estimator__pretraining_label_column': ['gesture'],
    'estimator__pretraining_epochs': [0],
    'estimator__pretraining_learning_rate': [0.0],
    'estimator__pretraining_batch_size': [0],
    'estimator__pretraining_validation_split': [0.0],
    'estimator__pretraining_early_stopping_patience': [0],
    'estimator__finetuning_head_epochs': [0],
    'estimator__finetuning_head_learning_rate': [0.0],
    'estimator__finetuning_learning_rate': [0.0],
    'estimator__ssl_mask_ratio': [0.0],
    'estimator__ssl_span_length': [0],
    'estimator__ssl_decoder_units': [0],
    'estimator__ssl_decoder_dropout': [0.0],
    'estimator__ssl_loss_name': ['mse'],
    'estimator__ssl_resample_mask_each_epoch': [False],
    'estimator__ssl_mask_modalities_together': [False],
    'estimator__invalid_candidate_policy': [INVALID_CANDIDATE_POLICY],
    'estimator__invalid_candidate_score': [error_score],
    'estimator__device': [None],
    'estimator__verbose': [verbose],
    'estimator__random_state': [random_state],
}




## Bayesian

# BAYESIAN pruned around candidate29 (31 Dec): Conv1d, depth2, batch32, static_layers2,
# branch_filters 180-600, branch_units 220-600, fusion 40-80, dense 35-200,
# static_units 45-80, LR 1e-05 to 1.7e-04 log, fold fit cap 900s (15 min), extraction cap 900s, min_epochs 20.
# All other extractor/augmentation/regularisation params fixed at candidate29 values.
BAYESIAN_PARAM_SPACE = {
    'estimator__use_spectrogram_branch': Categorical([True, False]),
    'estimator__spectrogram_n_fft': Categorical([32, 64, 128]),
    'estimator__spectrogram_hop_length': Categorical([8, 16, 32]),
    'estimator__spectrogram_filters': Integer(16, 128),
    'estimator__spectrogram_depth': Integer(1, 3),
    'estimator__spectrogram_kernel_size': Categorical([3, 5]),
    'estimator__spectrogram_dropout': Real(0.0, 0.4),
    'estimator__spectrogram_channels': Categorical([3, 6]),
    'estimator__spectrogram_log_scale': Categorical([True]),
    'estimator__use_auxiliary_heads': Categorical([True]),
    'estimator__use_gesture_auxiliary_head': Categorical([True]),
    'estimator__use_orientation_auxiliary_head': Categorical([True]),
    'estimator__use_phase_auxiliary_head': Categorical([True]),
    'estimator__gesture_auxiliary_loss_weight': Categorical([0.2]),
    'estimator__orientation_auxiliary_loss_weight': Categorical([0.2]),
    'estimator__phase_auxiliary_loss_weight': Categorical([0.2]),
    'estimator__device': Categorical([None]),
    'estimator__activation': Categorical(['gelu']),
    'estimator__arch': Categorical(['Conv1d', 'coord_temp_cnn_mhsa']),  # Keith 2 Jan: Conv1d base + best-performing coord architecture only
    'estimator__attention_heads': Categorical([2]),
    'estimator__attention_units': Categorical([46]),
    'estimator__augmentor__augmentations': Categorical(['jitter|scaling|time_shift|crop|temporal_mask']),
    'estimator__augmentor__channel_drop_prob': Categorical([0.0]),
    'estimator__augmentor__crop_frac_range': Categorical([(1.0, 1.0)]),
    'estimator__augmentor__jitter_sigma': Categorical([0.05]),
    'estimator__augmentor__mixup_alpha': Categorical([0.1]),
    'estimator__augmentor__mixup_mode': Categorical(['standard']),
    'estimator__augmentor__modality_dropout_p': Categorical([0.0]),
    'estimator__augmentor__n_copies': Categorical([1]),
    'estimator__augmentor__noise_std': Categorical([0.03]),
    'estimator__augmentor__per_aug_prob': Categorical([0.25]),
    'estimator__augmentor__per_modality_augmentation': Categorical([True]),
    'estimator__augmentor__prob': Categorical([1.0]),
    'estimator__augmentor__quat_sign_flip_p': Categorical([0.25]),
    'estimator__augmentor__random_state': Categorical([42]),
    'estimator__augmentor__scaling_sigma': Categorical([0.05]),
    'estimator__augmentor__sensor_drop_joint_prob': Categorical([0.0]),
    'estimator__augmentor__sensor_drop_prob': Categorical([0.0]),
    'estimator__augmentor__temporal_mask_fill': Categorical(['ffill']),
    'estimator__augmentor__temporal_mask_frac': Categorical([0.1]),
    'estimator__augmentor__temporal_num_masks': Categorical([3]),
    'estimator__augmentor__time_shift_frac': Categorical([0.0]),
    'estimator__augmentor__time_shift_range': Categorical([(-0.1, 0.1)]),
    'estimator__augmentor__time_stretch_range': Categorical([(0.8, 1.25)]),
    'estimator__augmentor__time_warp_max_speed_ratio': Categorical([1.0]),
    'estimator__augmentor__time_warp_n_speed_change': Categorical([5]),
    'estimator__augmentor__warp_num_knots': Categorical([2]),
    'estimator__augmentor__warp_sigma': Categorical([0.2]),
    'estimator__batch_size': Categorical([32]),
    'estimator__branch_depth': Categorical([2]),
    'estimator__branch_dropout': Categorical([0.08348645995385195]),
    'estimator__branch_filters': Integer(180, 600),
    'estimator__branch_kernel_size': Categorical([7]),
    'estimator__branch_sa': Categorical([False]),
    'estimator__branch_se': Categorical([None]),
    'estimator__branch_units': Integer(220, 600),
    'estimator__class_weight_mode': Categorical(['balanced']),
    'estimator__conv_coord': Categorical([False]),
    'estimator__conv_dropout': Categorical([0.011356036566930239]),
    'estimator__cosine_t_max': Categorical([100]),
    'estimator__dense_layers': Categorical([1]),
    'estimator__dense_units': Integer(35, 200),
    'estimator__dropout': Categorical([0.40701019233301733]),
    'estimator__early_stopping_patience': Categorical([1]),
    'estimator__epochs': Categorical([50]),
    'estimator__extractor__acc_modes': Categorical(['raw|jerk']),
    'estimator__extractor__align_mode': Categorical(['time']),
    'estimator__extractor__baseline_mode': Categorical(['first_n_seconds']),
    'estimator__extractor__canonicalize_handedness': Categorical([False]),
    'estimator__extractor__counter_col': Categorical(['sequence_counter']),
    'estimator__extractor__cross_modal_features': Categorical([False]),
    'estimator__extractor__descriptor_naming': Categorical(['canonical']),
    'estimator__extractor__events_complexity_features': Categorical([False]),
    'estimator__extractor__extra_feature_families': Categorical([None]),
    'estimator__extractor__filter_mode': Categorical(['wavelet']),
    'estimator__extractor__filter_problematic_sequences': Categorical([None]),
    'estimator__extractor__final_window_mode': Categorical(['overlap']),
    'estimator__extractor__fix_quaternion_sign': Categorical([True]),
    'estimator__extractor__fix_upside_down_orientation': Categorical([True]),
    'estimator__extractor__handedness_col': Categorical(['handedness']),
    'estimator__extractor__highpass_hz': Categorical([0.3]),
    'estimator__extractor__ideal_skew_threshold': Categorical([None]),
    'estimator__extractor__imu_feature_preset': Categorical(['public_core']),
    'estimator__extractor__imu_native_sampling_rate': Categorical([100.0]),
    'estimator__extractor__imu_target_sampling_rate': Categorical([None]),
    'estimator__extractor__lag_diff_scales': Categorical([None]),
    'estimator__extractor__linear_acc_frame': Categorical(['body']),
    'estimator__extractor__linear_acc_mode': Categorical(['quaternion']),
    'estimator__extractor__max_windows_per_sequence': Categorical([200]),
    'estimator__extractor__min_observed_fraction': Categorical([0.0]),
    'estimator__extractor__modalities': Categorical(['all']),
    'estimator__extractor__orientation_features': Categorical([True]),
    'estimator__extractor__problematic_features_threshold': Categorical([6]),
    'estimator__extractor__quat_continuity_mode': Categorical(['raw']),
    'estimator__extractor__resample_method': Categorical(['poly']),
    'estimator__extractor__rot_native_sampling_rate': Categorical([100.0]),
    'estimator__extractor__rot_target_sampling_rate': Categorical([None]),
    'estimator__extractor__rotation_modes': Categorical([None]),
    'estimator__extractor__row_sampling_rate': Categorical([100.0]),
    'estimator__extractor__scale_observed_only': Categorical([False]),
    'estimator__extractor__scaling_mode': Categorical(['standard']),
    'estimator__extractor__sequence_aggregation_features': Categorical([False]),
    'estimator__extractor__sequence_col': Categorical(['sequence_id']),
    'estimator__extractor__signal_descriptors__acf_harmonic_tolerance': Categorical([0.1]),
    'estimator__extractor__signal_descriptors__band': Categorical([(2, 50)]),
    'estimator__extractor__signal_descriptors__bands': Categorical([((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50))]),
    'estimator__extractor__signal_descriptors__cadence_band': Categorical([(0.5, 12)]),
    'estimator__extractor__signal_descriptors__detrend': Categorical(['linear']),
    'estimator__extractor__signal_descriptors__max_gap_samples': Categorical([2]),
    'estimator__extractor__signal_descriptors__min_cadence_strength': Categorical([0.15]),
    'estimator__extractor__signal_descriptors__min_cycles': Categorical([2.0]),
    'estimator__extractor__signal_descriptors__min_samples': Categorical([16]),
    'estimator__extractor__signal_descriptors__motion_stats': Categorical(['kinematic_core']),
    'estimator__extractor__signal_descriptors__nyquist_policy': Categorical(['clip']),
    'estimator__extractor__signal_descriptors__periodicity': Categorical(['acf_harmonic_checked']),
    'estimator__extractor__signal_descriptors__power_branches': Categorical(['imu|thm']),
    'estimator__extractor__signal_descriptors__quality': Categorical(['features']),
    'estimator__extractor__signal_descriptors__signal': Categorical(['raw']),
    'estimator__extractor__signal_descriptors__spectral_neighbourhood_hz': Categorical([0.5]),
    'estimator__extractor__signal_descriptors__spectral_stats': Categorical(['peak_fraction|band_fractions|peakedness']),
    'estimator__extractor__static_backend': Categorical(['catch22']),
    'estimator__extractor__static_channels': Categorical(['acc_mag|ang_speed']),
    'estimator__extractor__static_clip': Categorical([None]),
    'estimator__extractor__stride_ratio': Categorical([0.75]),
    'estimator__extractor__thermal_features': Categorical([True]),
    'estimator__extractor__thm_modes': Categorical(['centered']),
    'estimator__extractor__thm_native_sampling_rate': Categorical([20.0]),
    'estimator__extractor__thm_target_sampling_rate': Categorical([None]),
    'estimator__extractor__tof_diff_mode': Categorical([True]),
    'estimator__extractor__tof_fill_mode': Categorical(['far_500']),
    'estimator__extractor__tof_invalid_sentinels': Categorical([(-1.0,)]),
    'estimator__extractor__tof_modes': Categorical(['raw|pooled_stats|sensor_stats']),
    'estimator__extractor__tof_native_sampling_rate': Categorical([20.0]),
    'estimator__extractor__tof_spatial_features': Categorical([False]),
    'estimator__extractor__tof_spike_threshold': Categorical([None]),
    'estimator__extractor__tof_target_sampling_rate': Categorical([None]),
    'estimator__extractor__tof_temporal_features': Categorical([False]),
    'estimator__extractor__tsfel_domains': Categorical([None]),
    'estimator__extractor__tsfel_features': Categorical(['kinematic']),
    'estimator__extractor__tsfresh_fft_bands': Categorical([((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 50))]),
    'estimator__extractor__tsfresh_profile': Categorical(['efficient']),
    'estimator__extractor__use_acc_magnitude': Categorical([True]),
    'estimator__extractor__use_highpass_fallback': Categorical([True]),
    'estimator__extractor__use_linear_acc_magnitude': Categorical([True]),
    'estimator__extractor__vibration_features': Categorical([False]),
    'estimator__extractor__window_cap_policy': Categorical(['uniform']),
    'estimator__extractor__window_seconds': Categorical([2.5]),
    'estimator__extractor__window_seconds_list': Categorical([None]),
    'estimator__extractor__world_frame_acc': Categorical([True]),
    'estimator__fcn_residual': Categorical([True]),
    'estimator__fcn_separable': Categorical([False]),
    'estimator__finetuning_head_epochs': Categorical([0]),
    'estimator__finetuning_head_learning_rate': Categorical([0.0]),
    'estimator__finetuning_learning_rate': Categorical([0.0]),
    'estimator__focal_gamma': Categorical([0.0]),
    'estimator__fusion_dropout': Categorical([0.08838639146961585]),
    'estimator__fusion_type': Categorical(['attention']),
    'estimator__fusion_units': Integer(40, 80),
    'estimator__gradient_clip_norm': Categorical([1.0]),
    'estimator__imu_arch': Categorical([None]),
    'estimator__inception_bottleneck': Categorical([True]),
    'estimator__inception_residual': Categorical([True]),
    'estimator__invalid_candidate_policy': Categorical(['penalize']),
    'estimator__invalid_candidate_score': Categorical([-1.0]),
    'estimator__label_smoothing': Categorical([0.0]),
    'estimator__learning_rate': Real(1e-05, 1.7e-04, prior='log-uniform'),
    'estimator__loss_name': Categorical(['focal']),
    'estimator__lr_factor': Categorical([0.5]),
    'estimator__lr_patience': Categorical([5]),
    'estimator__lr_scheduler_type': Categorical(['cosine']),
    'estimator__max_candidate_seconds': Categorical([900]),
    'estimator__max_extraction_seconds': Categorical([900]),
    'estimator__min_epochs': Categorical([20]),
    'estimator__min_lr': Categorical([1e-06]),
    'estimator__momentum': Categorical([0.9]),
    'estimator__optimizer_name': Categorical(['adamw']),
    'estimator__pooling_mode': Categorical(['attention']),
    'estimator__pretraining_batch_size': Categorical([0]),
    'estimator__pretraining_early_stopping_patience': Categorical([0]),
    'estimator__pretraining_epochs': Categorical([0]),
    'estimator__pretraining_label_column': Categorical(['gesture']),
    'estimator__pretraining_learning_rate': Categorical([0.0]),
    'estimator__pretraining_mode': Categorical(['none']),
    'estimator__pretraining_source': Categorical(['all']),
    'estimator__pretraining_validation_split': Categorical([0.0]),
    'estimator__primary_target': Categorical(['bfrb']),
    'estimator__random_state': Categorical([42]),
    'estimator__restore_best_weights': Categorical([True]),
    'estimator__rnn_bidirectional': Categorical([False]),
    'estimator__sequence_aggregation': Categorical(['mean_proba']),
    'estimator__ssl_decoder_dropout': Categorical([0.0]),
    'estimator__ssl_decoder_units': Categorical([0]),
    'estimator__ssl_loss_name': Categorical(['mse']),
    'estimator__ssl_mask_modalities_together': Categorical([False]),
    'estimator__ssl_mask_ratio': Categorical([0.0]),
    'estimator__ssl_resample_mask_each_epoch': Categorical([False]),
    'estimator__ssl_span_length': Categorical([0]),
    'estimator__static_dropout': Categorical([0.289609784470948]),
    'estimator__static_layers': Categorical([2]),
    'estimator__static_top_k': Categorical([None]),
    'estimator__static_units': Integer(45, 80),
    'estimator__target_mode': Categorical(['gesture']),
    'estimator__thm_arch': Categorical([None]),
    'estimator__tof_arch': Categorical([None]),
    'estimator__tof_spatial_filters': Categorical([301]),
    'estimator__tof_spatial_kernel': Categorical([7]),
    'estimator__tof_spatial_mode': Categorical(['rolling_stats']),
    'estimator__tst_attn_dropout': Categorical([0.0]),
    'estimator__tst_d_ff_mult': Categorical([2.0]),
    'estimator__tst_pe': Categorical(['zeros']),
    'estimator__tst_pre_norm': Categorical([False]),
    'estimator__tst_res_attention': Categorical([True]),
    'estimator__tta_mode': Categorical(['time_stretch_shift']),
    'estimator__use_batchnorm': Categorical([True]),
    'estimator__use_ema': Categorical([False]),
    'estimator__use_lr_scheduler': Categorical([True]),
    'estimator__use_phase_mask_head': Categorical([True]),
    'estimator__validation_group_column': Categorical([None]),
    'estimator__validation_split': Categorical([0.15]),
    'estimator__verbose': Categorical([3]),
    'estimator__warmup_epochs': Categorical([0]),
    'estimator__weight_decay': Categorical([0.0002038854111243327]),
    'estimator__xcm_window_perc': Categorical([1.0]),
}
BAYES_X0 = {'estimator__activation': 'gelu', 'estimator__arch': 'Conv1d', 'estimator__attention_heads': 2, 'estimator__attention_units': 46, 'estimator__augmentor__augmentations': 'jitter|scaling|time_shift|crop|temporal_mask', 'estimator__augmentor__channel_drop_prob': 0.0, 'estimator__augmentor__crop_frac_range': (1.0, 1.0), 'estimator__augmentor__jitter_sigma': 0.05, 'estimator__augmentor__mixup_alpha': 0.1, 'estimator__augmentor__mixup_mode': 'standard', 'estimator__augmentor__modality_dropout_p': 0.0, 'estimator__augmentor__n_copies': 1, 'estimator__augmentor__noise_std': 0.03, 'estimator__augmentor__per_aug_prob': 0.25, 'estimator__augmentor__per_modality_augmentation': True, 'estimator__augmentor__prob': 1.0, 'estimator__augmentor__quat_sign_flip_p': 0.25, 'estimator__augmentor__random_state': 42, 'estimator__augmentor__scaling_sigma': 0.05, 'estimator__augmentor__sensor_drop_joint_prob': 0.0, 'estimator__augmentor__sensor_drop_prob': 0.0, 'estimator__augmentor__temporal_mask_fill': 'ffill', 'estimator__augmentor__temporal_mask_frac': 0.1, 'estimator__augmentor__temporal_num_masks': 3, 'estimator__augmentor__time_shift_frac': 0.0, 'estimator__augmentor__time_shift_range': (-0.1, 0.1), 'estimator__augmentor__time_stretch_range': (0.8, 1.25), 'estimator__augmentor__time_warp_max_speed_ratio': 1.0, 'estimator__augmentor__time_warp_n_speed_change': 5, 'estimator__augmentor__warp_num_knots': 2, 'estimator__augmentor__warp_sigma': 0.2, 'estimator__batch_size': 32, 'estimator__branch_depth': 2, 'estimator__branch_dropout': 0.08348645995385195, 'estimator__branch_filters': 244, 'estimator__branch_kernel_size': 7, 'estimator__branch_sa': False, 'estimator__branch_se': None, 'estimator__branch_units': 289, 'estimator__class_weight_mode': 'balanced', 'estimator__conv_coord': False, 'estimator__conv_dropout': 0.011356036566930239, 'estimator__cosine_t_max': 100, 'estimator__dense_layers': 1, 'estimator__dense_units': 52, 'estimator__dropout': 0.40701019233301733, 'estimator__early_stopping_patience': 1, 'estimator__epochs': 50, 'estimator__extractor__acc_modes': 'raw|jerk', 'estimator__extractor__align_mode': 'time', 'estimator__extractor__baseline_mode': 'first_n_seconds', 'estimator__extractor__canonicalize_handedness': False, 'estimator__extractor__counter_col': 'sequence_counter', 'estimator__extractor__cross_modal_features': False, 'estimator__extractor__descriptor_naming': 'canonical', 'estimator__extractor__events_complexity_features': False, 'estimator__extractor__extra_feature_families': None, 'estimator__extractor__filter_mode': 'wavelet', 'estimator__extractor__filter_problematic_sequences': None, 'estimator__extractor__final_window_mode': 'overlap', 'estimator__extractor__fix_quaternion_sign': True, 'estimator__extractor__fix_upside_down_orientation': True, 'estimator__extractor__handedness_col': 'handedness', 'estimator__extractor__highpass_hz': 0.3, 'estimator__extractor__ideal_skew_threshold': None, 'estimator__extractor__imu_feature_preset': 'public_core', 'estimator__extractor__imu_native_sampling_rate': 100.0, 'estimator__extractor__imu_target_sampling_rate': None, 'estimator__extractor__lag_diff_scales': None, 'estimator__extractor__linear_acc_frame': 'body', 'estimator__extractor__linear_acc_mode': 'quaternion', 'estimator__extractor__max_windows_per_sequence': 200, 'estimator__extractor__min_observed_fraction': 0.0, 'estimator__extractor__modalities': 'all', 'estimator__extractor__orientation_features': True, 'estimator__extractor__problematic_features_threshold': 6, 'estimator__extractor__quat_continuity_mode': 'raw', 'estimator__extractor__resample_method': 'poly', 'estimator__extractor__rot_native_sampling_rate': 100.0, 'estimator__extractor__rot_target_sampling_rate': None, 'estimator__extractor__rotation_modes': None, 'estimator__extractor__row_sampling_rate': 100.0, 'estimator__extractor__scale_observed_only': False, 'estimator__extractor__scaling_mode': 'standard', 'estimator__extractor__sequence_aggregation_features': False, 'estimator__extractor__sequence_col': 'sequence_id', 'estimator__extractor__signal_descriptors__acf_harmonic_tolerance': 0.1, 'estimator__extractor__signal_descriptors__band': (2, 50), 'estimator__extractor__signal_descriptors__bands': ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50)), 'estimator__extractor__signal_descriptors__cadence_band': (0.5, 12), 'estimator__extractor__signal_descriptors__detrend': 'linear', 'estimator__extractor__signal_descriptors__max_gap_samples': 2, 'estimator__extractor__signal_descriptors__min_cadence_strength': 0.15, 'estimator__extractor__signal_descriptors__min_cycles': 2.0, 'estimator__extractor__signal_descriptors__min_samples': 16, 'estimator__extractor__signal_descriptors__motion_stats': 'kinematic_core', 'estimator__extractor__signal_descriptors__nyquist_policy': 'clip', 'estimator__extractor__signal_descriptors__periodicity': 'acf_harmonic_checked', 'estimator__extractor__signal_descriptors__power_branches': 'imu|thm', 'estimator__extractor__signal_descriptors__quality': 'features', 'estimator__extractor__signal_descriptors__signal': 'raw', 'estimator__extractor__signal_descriptors__spectral_neighbourhood_hz': 0.5, 'estimator__extractor__signal_descriptors__spectral_stats': 'peak_fraction|band_fractions|peakedness', 'estimator__extractor__static_backend': 'catch22', 'estimator__extractor__static_channels': 'acc_mag|ang_speed', 'estimator__extractor__static_clip': None, 'estimator__extractor__stride_ratio': 0.75, 'estimator__extractor__thermal_features': True, 'estimator__extractor__thm_modes': 'centered', 'estimator__extractor__thm_native_sampling_rate': 20.0, 'estimator__extractor__thm_target_sampling_rate': None, 'estimator__extractor__tof_diff_mode': True, 'estimator__extractor__tof_fill_mode': 'far_500', 'estimator__extractor__tof_invalid_sentinels': (-1.0,), 'estimator__extractor__tof_modes': 'raw|pooled_stats|sensor_stats', 'estimator__extractor__tof_native_sampling_rate': 20.0, 'estimator__extractor__tof_spatial_features': False, 'estimator__extractor__tof_spike_threshold': None, 'estimator__extractor__tof_target_sampling_rate': None, 'estimator__extractor__tof_temporal_features': False, 'estimator__extractor__tsfel_domains': None, 'estimator__extractor__tsfel_features': 'kinematic', 'estimator__extractor__tsfresh_fft_bands': ((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 50)), 'estimator__extractor__tsfresh_profile': 'efficient', 'estimator__extractor__use_acc_magnitude': True, 'estimator__extractor__use_highpass_fallback': True, 'estimator__extractor__use_linear_acc_magnitude': True, 'estimator__extractor__vibration_features': False, 'estimator__extractor__window_cap_policy': 'uniform', 'estimator__extractor__window_seconds': 2.5, 'estimator__extractor__window_seconds_list': None, 'estimator__extractor__world_frame_acc': True, 'estimator__fcn_residual': True, 'estimator__fcn_separable': False, 'estimator__finetuning_head_epochs': 0, 'estimator__finetuning_head_learning_rate': 0.0, 'estimator__finetuning_learning_rate': 0.0, 'estimator__focal_gamma': 0.0, 'estimator__fusion_dropout': 0.08838639146961585, 'estimator__fusion_type': 'attention', 'estimator__fusion_units': 61, 'estimator__gradient_clip_norm': 1.0, 'estimator__imu_arch': None, 'estimator__inception_bottleneck': True, 'estimator__inception_residual': True, 'estimator__invalid_candidate_policy': 'penalize', 'estimator__invalid_candidate_score': -1.0, 'estimator__label_smoothing': 0.0, 'estimator__learning_rate': 8.34287978452272e-05, 'estimator__loss_name': 'focal', 'estimator__lr_factor': 0.5, 'estimator__lr_patience': 5, 'estimator__lr_scheduler_type': 'cosine', 'estimator__max_candidate_seconds': 900, 'estimator__max_extraction_seconds': 900, 'estimator__min_epochs': 20, 'estimator__min_lr': 1e-06, 'estimator__momentum': 0.9, 'estimator__optimizer_name': 'adamw', 'estimator__pooling_mode': 'attention', 'estimator__pretraining_batch_size': 0, 'estimator__pretraining_early_stopping_patience': 0, 'estimator__pretraining_epochs': 0, 'estimator__pretraining_label_column': 'gesture', 'estimator__pretraining_learning_rate': 0.0, 'estimator__pretraining_mode': 'none', 'estimator__pretraining_source': 'all', 'estimator__pretraining_validation_split': 0.0, 'estimator__primary_target': 'bfrb', 'estimator__random_state': 42, 'estimator__restore_best_weights': True, 'estimator__rnn_bidirectional': False, 'estimator__sequence_aggregation': 'mean_proba', 'estimator__ssl_decoder_dropout': 0.0, 'estimator__ssl_decoder_units': 0, 'estimator__ssl_loss_name': 'mse', 'estimator__ssl_mask_modalities_together': False, 'estimator__ssl_mask_ratio': 0.0, 'estimator__ssl_resample_mask_each_epoch': False, 'estimator__ssl_span_length': 0, 'estimator__static_dropout': 0.289609784470948, 'estimator__static_layers': 2, 'estimator__static_top_k': None, 'estimator__static_units': 63, 'estimator__target_mode': 'gesture', 'estimator__thm_arch': None, 'estimator__tof_arch': None, 'estimator__tof_spatial_filters': 301, 'estimator__tof_spatial_kernel': 7, 'estimator__tof_spatial_mode': 'rolling_stats', 'estimator__tst_attn_dropout': 0.0, 'estimator__tst_d_ff_mult': 2.0, 'estimator__tst_pe': 'zeros', 'estimator__tst_pre_norm': False, 'estimator__tst_res_attention': True, 'estimator__tta_mode': 'time_stretch_shift', 'estimator__use_batchnorm': True, 'estimator__use_ema': False, 'estimator__use_lr_scheduler': True, 'estimator__use_phase_mask_head': True, 'estimator__validation_group_column': None, 'estimator__validation_split': 0.15, 'estimator__verbose': 3, 'estimator__warmup_epochs': 0, 'estimator__weight_decay': 0.0002038854111243327, 'estimator__xcm_window_perc': 1.0, 'estimator__use_spectrogram_branch': True, 'estimator__spectrogram_n_fft': 64, 'estimator__spectrogram_hop_length': 16, 'estimator__spectrogram_filters': 32, 'estimator__spectrogram_depth': 2, 'estimator__spectrogram_kernel_size': 3, 'estimator__spectrogram_dropout': 0.1, 'estimator__spectrogram_channels': 6, 'estimator__spectrogram_log_scale': True, 'estimator__use_auxiliary_heads': True, 'estimator__use_gesture_auxiliary_head': True, 'estimator__use_orientation_auxiliary_head': True, 'estimator__use_phase_auxiliary_head': True, 'estimator__gesture_auxiliary_loss_weight': 0.2, 'estimator__orientation_auxiliary_loss_weight': 0.2, 'estimator__phase_auxiliary_loss_weight': 0.2, 'estimator__device': None}




## Evolution

# EVOLUTIONARY SEARCH ONLY; copied from BAYESIAN_PARAM_SPACE (28 Dec): augmentations OPEN,
# pruned extractor/arch (29 Dec gen-0 pruning), LR 5e-6 to 2.5e-4 (gene), cosine scheduler, 50 epochs,
# early stopping patience 1. Run settings: evolution 1 fold, max 300s (5 min) training
# budget per candidate excluding extraction/featurize/scaling; Bayes 900s training budget. Controls: population 10, generations 7 (80 candidates: gen 0 + 7 x 10 = 8 generations total); pruned 30 Dec per Keith, min_epochs 10, fit cap 400s, extraction cap 150s, tournament 2,
# elitism True (best 1), crossover 0.7, mutation 0.02, elite re-evaluation 3 folds.
EVOLUTIONARY_PARAM_SPACE = {
    # Auxiliary heads + spectrogram branch (Keith 2 Jan 2027: exposed in every search space)
    'estimator__use_spectrogram_branch': ECat([True, False]),
    'estimator__spectrogram_n_fft': ECat([32, 64, 128]),
    'estimator__spectrogram_hop_length': ECat([8, 16, 32]),
    'estimator__spectrogram_filters': EInt(16, 128),
    'estimator__spectrogram_depth': EInt(1, 3),
    'estimator__spectrogram_kernel_size': ECat([3, 5]),
    'estimator__spectrogram_dropout': EFloat(0.0, 0.4),
    'estimator__spectrogram_channels': ECat([3, 6]),
    'estimator__spectrogram_log_scale': ECat([True]),
    'estimator__use_auxiliary_heads': ECat([True, False]),
    'estimator__use_gesture_auxiliary_head': ECat([True, False]),
    'estimator__use_orientation_auxiliary_head': ECat([True, False]),
    'estimator__use_phase_auxiliary_head': ECat([True, False]),
    'estimator__gesture_auxiliary_loss_weight': EFloat(0.0, 0.5),
    'estimator__orientation_auxiliary_loss_weight': EFloat(0.0, 0.5),
    'estimator__phase_auxiliary_loss_weight': EFloat(0.0, 0.5),
    # ----------------------------------------------------------
    # AUGMENTOR (opened 28 Dec: 0/off kept in every range as in-run control)
    # ----------------------------------------------------------
    'estimator__augmentor__prob': ECat([0.0, 0.5, 1.0]),
    'estimator__augmentor__per_aug_prob': ECat([0.0, 0.25, 0.5]),
    'estimator__augmentor__augmentations': ECat(['jitter|scaling|time_shift|crop|temporal_mask']),
    'estimator__augmentor__n_copies': ECat([0, 1]),  # 0 disables augmentation (enabled() requires n_copies>0)
    'estimator__augmentor__jitter_sigma': ECat([0.05]),
    'estimator__augmentor__noise_std': ECat([0.0, 0.01, 0.03, 0.05, 0.1]),
    'estimator__augmentor__scaling_sigma': ECat([0.05, 0.1]),
    'estimator__augmentor__warp_sigma': ECat([0.2]),
    'estimator__augmentor__warp_num_knots': ECat([2]),
    'estimator__augmentor__time_warp_max_speed_ratio': ECat([1.0]),
    'estimator__augmentor__time_warp_n_speed_change': ECat([5]),
    'estimator__augmentor__time_shift_frac': ECat([0.0, 0.02, 0.05, 0.1]),
    'estimator__augmentor__crop_frac_range': ECat([(1.0, 1.0), (0.85, 1.0), (0.7, 0.95)]),
    'estimator__augmentor__temporal_num_masks': ECat([0, 1, 2, 3]),
    'estimator__augmentor__temporal_mask_frac': ECat([0.1]),
    'estimator__augmentor__temporal_mask_fill': ECat(['ffill']),  # tsaug Dropout fill values (base_utils.TsaugAdapter.temporal_dropout)
    'estimator__augmentor__channel_drop_prob': ECat([0.0, 0.25, 0.5]),
    'estimator__augmentor__sensor_drop_prob': ECat([0.0]),
    'estimator__augmentor__sensor_drop_joint_prob': ECat([0.0]),
    'estimator__augmentor__per_modality_augmentation': ECat([False, True]),
    # Phase 4 augmentation knobs (opened; 0/'none' kept as control)
    'estimator__augmentor__quat_sign_flip_p': ECat([0.0, 0.25, 0.5]),
    'estimator__augmentor__modality_dropout_p': ECat([0.0]),
    'estimator__augmentor__mixup_mode': ECat(['standard']),
    'estimator__augmentor__mixup_alpha': ECat([0.1]),
    'estimator__augmentor__time_stretch_range': ECat([(0.8, 1.25)]),
    'estimator__augmentor__time_shift_range': ECat([(-0.1, 0.1)]),
    'estimator__augmentor__random_state': ECat([random_state]),

    # ----------------------------------------------------------
    # EXTRACTOR — Sampling Rates, Windowing, Modality & Phase 1 Geometry
    # ----------------------------------------------------------
    'estimator__extractor__sequence_col': ECat(['sequence_id']),
    'estimator__extractor__counter_col': ECat(['sequence_counter']),
    'estimator__extractor__row_sampling_rate': ECat([100.0]),
    'estimator__extractor__align_mode': ECat(['time']),
    'estimator__extractor__resample_method': ECat(['poly']),
    'estimator__extractor__imu_native_sampling_rate': ECat([100.0]),
    'estimator__extractor__rot_native_sampling_rate': ECat([100.0]),
    'estimator__extractor__thm_native_sampling_rate': ECat([20.0]),
    'estimator__extractor__tof_native_sampling_rate': ECat([20.0]),
    'estimator__extractor__imu_target_sampling_rate': ECat([None]),
    'estimator__extractor__rot_target_sampling_rate': ECat([None]),
    'estimator__extractor__thm_target_sampling_rate': ECat([None]),
    'estimator__extractor__tof_target_sampling_rate': ECat([None]),
    'estimator__extractor__window_seconds': ECat([2.5]),
    'estimator__extractor__stride_ratio': ECat([0.75]),
    'estimator__extractor__final_window_mode': ECat(['overlap']),
    'estimator__extractor__max_windows_per_sequence': ECat([200]),
    'estimator__extractor__window_cap_policy': ECat(['uniform']),
    'estimator__extractor__modalities': ECat(['all']),
    'estimator__extractor__canonicalize_handedness': ECat([False, True]),
    'estimator__extractor__handedness_col': ECat(['handedness']),
    'estimator__extractor__fix_upside_down_orientation': ECat([True]),
    'estimator__extractor__world_frame_acc': ECat([False, True]),
    'estimator__extractor__quat_continuity_mode': ECat(['raw']),
    'estimator__extractor__tof_diff_mode': ECat([False, True]),
    'estimator__extractor__scaling_mode': ECat(['standard']),
    'estimator__extractor__imu_feature_preset': ECat(['public_core']),
    'estimator__extractor__linear_acc_frame': ECat(['body', 'world']),
    'estimator__extractor__lag_diff_scales': ECat([None]),
    'estimator__extractor__filter_mode': ECat(['wavelet']),
    'estimator__extractor__tof_spike_threshold': ECat([None]),
    'estimator__extractor__tof_invalid_sentinels': ECat([(-1.0,)]),
    'estimator__extractor__baseline_mode': ECat(['first_n_seconds']),
    'estimator__extractor__min_observed_fraction': ECat([0.0]),
    'estimator__extractor__scale_observed_only': ECat([False, True]),
    'estimator__extractor__descriptor_naming': ECat(['canonical']),
    'estimator__extractor__window_seconds_list': ECat([None]),
    'estimator__extractor__sequence_aggregation_features': ECat([False, True]),
    # None disables skew-based problematic sequence filtering.
    'estimator__extractor__ideal_skew_threshold': ECat([None]),
    'estimator__extractor__problematic_features_threshold': ECat([6]),

    # ----------------------------------------------------------
    # EXTRACTOR — Feature Extractions (expanded + None options)
    # ----------------------------------------------------------
    'estimator__extractor__acc_modes': ECat(['raw|linear', 'raw|jerk']),
    'estimator__extractor__use_acc_magnitude': ECat([True]),
    'estimator__extractor__use_linear_acc_magnitude': ECat([True]),
    'estimator__extractor__linear_acc_mode': ECat(['highpass', 'quaternion']),
    'estimator__extractor__highpass_hz': ECat([0.3]),
    'estimator__extractor__use_highpass_fallback': ECat([True]),
    'estimator__extractor__rotation_modes': ECat([None, 'quaternion|angular_velocity']),
    'estimator__extractor__fix_quaternion_sign': ECat([True]),
    'estimator__extractor__thm_modes': ECat(['centered']),
    'estimator__extractor__tof_modes': ECat(['raw|pooled_stats|sensor_stats']),
    'estimator__extractor__tof_fill_mode': ECat(['far_500']),
    'estimator__extractor__static_backend': ECat(['catch22']),
    'estimator__extractor__static_channels': ECat(['acc_mag|ang_speed', 'acc_mag|lin_mag|ang_speed', 'acc_mag|lin_mag|ang_speed|thm_mean|tof_mean']),
    'estimator__extractor__tsfel_domains': ECat([None]),
    'estimator__extractor__tsfel_features': ECat(['fractal_complexity', 'kinematic']),
    'estimator__extractor__tsfresh_profile': ECat(['efficient']),
    'estimator__extractor__tsfresh_fft_bands': ECat([
        ((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 50)),
    ]),
    'estimator__extractor__static_clip': ECat([None]),

    # ----------------------------------------------------------
    # EXTRACTOR — Pluggable Domain Feature Families (Honeycomb)
    # ----------------------------------------------------------
    'estimator__extractor__orientation_features': ECat([True]),
    'estimator__extractor__vibration_features': ECat([False]),
    'estimator__extractor__tof_spatial_features': ECat([False]),
    'estimator__extractor__tof_temporal_features': ECat([False]),
    'estimator__extractor__thermal_features': ECat([True]),
    'estimator__extractor__cross_modal_features': ECat([False]),
    'estimator__extractor__events_complexity_features': ECat([False]),
    'estimator__extractor__extra_feature_families': ECat([None]),

    # ----------------------------------------------------------
    # EXTRACTOR — Modular Signal Descriptors (with None options)
    # ----------------------------------------------------------
    'estimator__extractor__signal_descriptors__motion_stats': ECat(['kinematic_core']),
    'estimator__extractor__signal_descriptors__periodicity': ECat(['acf_harmonic_checked', 'acf_cadence']),
    'estimator__extractor__signal_descriptors__spectral_stats': ECat([None, 'peak_fraction|entropy', 'peak_fraction|band_fractions|peakedness']),
    'estimator__extractor__signal_descriptors__quality': ECat(['features']),
    'estimator__extractor__signal_descriptors__signal': ECat(['raw']),
    'estimator__extractor__signal_descriptors__band': ECat([(2, 50)]),
    'estimator__extractor__signal_descriptors__bands': ECat([
        ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50)),
    ]),
    'estimator__extractor__signal_descriptors__min_cycles': ECat([2.0]),
    'estimator__extractor__signal_descriptors__min_samples': ECat([16]),
    'estimator__extractor__signal_descriptors__max_gap_samples': ECat([2]),
    'estimator__extractor__signal_descriptors__acf_harmonic_tolerance': ECat([0.1]),
    'estimator__extractor__signal_descriptors__spectral_neighbourhood_hz': ECat([0.5]),
    'estimator__extractor__signal_descriptors__detrend': ECat(['linear']),
    'estimator__extractor__signal_descriptors__cadence_band': ECat([(0.5, 12), (1.2, 20)]),
    'estimator__extractor__signal_descriptors__min_cadence_strength': ECat([0.15]),
    'estimator__extractor__signal_descriptors__power_branches': ECat(['imu|thm']),
    'estimator__extractor__signal_descriptors__nyquist_policy': ECat(['clip']),

    # ----------------------------------------------------------
    # MODEL — Phase 3 Backbones, ToF Encoders & Fusion
    # ----------------------------------------------------------
    'estimator__arch': ECat(['Conv1d', 'coord_temp_cnn_mhsa'])  # Keith 2 Jan: Conv1d base + best-performing coord architecture only,
    'estimator__imu_arch': ECat([None]),
    'estimator__thm_arch': ECat([None]),
    'estimator__tof_arch': ECat([None]),
    'estimator__branch_filters': EInt(50, 250),
    'estimator__branch_depth': EInt(2, 3),
    'estimator__branch_kernel_size': ECat([7]),
    'estimator__branch_units': EInt(50, 600),
    'estimator__attention_heads': EInt(1, 4),
    'estimator__pooling_mode': ECat(['attention']),
    'estimator__attention_units': EInt(16, 256),
    'estimator__tof_spatial_mode': ECat(['rolling_stats']),
    'estimator__tof_spatial_filters': EInt(50, 500),
    'estimator__tof_spatial_kernel': ECat([7]),
    'estimator__inception_bottleneck': ECat([True]),
    'estimator__inception_residual': ECat([True]),
    'estimator__conv_coord': ECat([False]),
    'estimator__branch_sa': ECat([False]),
    'estimator__branch_se': ECat([None]),
    'estimator__fcn_separable': ECat([False]),
    'estimator__fcn_residual': ECat([True]),
    'estimator__xcm_window_perc': ECat([1.0]),
    'estimator__tst_d_ff_mult': ECat([2.0]),
    'estimator__tst_attn_dropout': ECat([0.0]),
    'estimator__tst_res_attention': ECat([True]),
    'estimator__tst_pre_norm': ECat([False]),
    'estimator__tst_pe': ECat(['zeros']),
    'estimator__rnn_bidirectional': ECat([False, True]),
    'estimator__static_units': EInt(16, 80),
    'estimator__static_top_k': ECat([None]),
    'estimator__static_layers': EInt(1, 2),
    'estimator__fusion_type': ECat(['attention']), # 'gated', 'cross_attention'
    'estimator__fusion_units': EInt(50, 200),
    'estimator__dense_units': EInt(10, 450),
    'estimator__dense_layers': EInt(1, 2),
    'estimator__activation': ECat(['gelu']),
    'estimator__use_batchnorm': ECat([True]),

    # ----------------------------------------------------------
    # MODEL — Regularization & Dropouts (evolution: all dropout caps 0.5; weight decay log-uniform 1e-6-0.1)
    # ----------------------------------------------------------
    'estimator__dropout': EFloat(0.0, 0.5),
    'estimator__branch_dropout': EFloat(0.0, 0.5),
    'estimator__conv_dropout': EFloat(0.0, 0.5),
    'estimator__static_dropout': EFloat(0.0, 0.5),
    'estimator__fusion_dropout': EFloat(0.0, 0.5),
    'estimator__weight_decay': EFloat(1e-6, 0.1, prior='log-uniform'),
    'estimator__label_smoothing': ECat([0.0]),

    # ----------------------------------------------------------
    # MODEL — Phase 4 Targets, Optimizer, Loss, EMA, TTA & Budget
    # ----------------------------------------------------------
    'estimator__primary_target': ECat([TARGET_COL]),
    'estimator__target_mode': ECat(['gesture']),
    'estimator__use_phase_mask_head': ECat([False, True]),
    'estimator__optimizer_name': ECat(['adamw']), # 'muon_aux_adam'
    'estimator__use_ema': ECat([False, True]),
    'estimator__tta_mode': ECat(['none', 'time_stretch_shift']),
    'estimator__max_candidate_seconds': ECat([evolution_max_candidate_seconds]),
    'estimator__max_extraction_seconds': ECat([evolution_max_extraction_seconds]),
    'estimator__learning_rate': EFloat(5e-6, 2.5e-4, prior='log-uniform'),
    'estimator__momentum': ECat([0.9]),
    'estimator__gradient_clip_norm': ECat([1.0]),
    'estimator__loss_name': ECat(['focal']),
    'estimator__focal_gamma': ECat([0.0]),
    'estimator__class_weight_mode': ECat(['balanced']),
    'estimator__use_lr_scheduler': ECat([True]),
    'estimator__lr_scheduler_type': ECat(['cosine']),
    'estimator__lr_factor': ECat([0.5]),
    'estimator__lr_patience': ECat([5]),
    'estimator__min_lr': ECat([1e-6]),
    'estimator__cosine_t_max': ECat([100]),
    'estimator__warmup_epochs': ECat([0]),
    'estimator__epochs': ECat([50]),
    'estimator__min_epochs': ECat([evolution_min_epochs]),  # at least 10 epochs before budget/early stop
    'estimator__batch_size': ECat([16, 32, 64]),
    'estimator__validation_split': ECat([0.15]),
    'estimator__validation_group_column': ECat([None]),
    'estimator__early_stopping_patience': ECat([1]),  # patience 1 for evolution (29 Dec): early stopping enabled, max 50 epochs, cosine LR
    'estimator__restore_best_weights': ECat([True]),  # paired with early stopping
    'estimator__sequence_aggregation': ECat(['mean_proba']),

    # ----------------------------------------------------------
    # PRETRAINING & MASKED-SIGNAL SSL (all disabled = 0)
    # ----------------------------------------------------------
    'estimator__pretraining_mode': ECat(['none']),
    'estimator__pretraining_source': ECat(['all']),
    'estimator__pretraining_label_column': ECat(['gesture']),
    'estimator__pretraining_epochs': ECat([0]),
    'estimator__pretraining_learning_rate': ECat([0.0]),
    'estimator__pretraining_batch_size': ECat([0]),
    'estimator__pretraining_validation_split': ECat([0.0]),
    'estimator__pretraining_early_stopping_patience': ECat([0]),
    'estimator__finetuning_head_epochs': ECat([0]),
    'estimator__finetuning_head_learning_rate': ECat([0.0]),
    'estimator__finetuning_learning_rate': ECat([0.0]),
    'estimator__ssl_mask_ratio': ECat([0.0]),
    'estimator__ssl_span_length': ECat([0]),
    'estimator__ssl_decoder_units': ECat([0]),
    'estimator__ssl_decoder_dropout': ECat([0.0]),
    'estimator__ssl_loss_name': ECat(['mse']),
    'estimator__ssl_resample_mask_each_epoch': ECat([False]),
    'estimator__ssl_mask_modalities_together': ECat([False]),
    'estimator__invalid_candidate_policy': ECat([INVALID_CANDIDATE_POLICY]),
    'estimator__invalid_candidate_score': ECat([error_score]),
    'estimator__device': ECat([None]),
    'estimator__verbose': ECat([verbose]),
    'estimator__random_state': ECat([random_state]),
}
EVOLUTIONARY_PARAM_SPACE = prepare_bayesian_space(EVOLUTIONARY_PARAM_SPACE)


if search_mode == 'bayes':
    param_space = BAYESIAN_PARAM_SPACE
elif search_mode == 'evo':
    param_space = EVOLUTIONARY_PARAM_SPACE
else:
    param_space = GRID_PARAM_SPACE

print(f"Selected search_mode='{search_mode}' with {len(param_space)} parameter entries.")

evolution_seed_candidates = []
for seed_root, seed_dirs, seed_files in os.walk('/kaggle/input'):
    if 'evolution_seed_candidates.json' in seed_files:
        with open(os.path.join(seed_root, 'evolution_seed_candidates.json')) as seed_file:
            evolution_seed_candidates = json.load(seed_file)
        break
print(f"Evolution seed candidates loaded: {len(evolution_seed_candidates)}")


# Train

if search_mode == 'bayes':
    if not SKOPT_AVAILABLE:
        raise ImportError('scikit-optimize is required for Bayesian search')
    search = MultiBranchSearchCV(
        estimator=pipeline,
        search_spaces=param_space,
        n_iter=n_iter,
        scoring=candidate_score,
        cv=cv_object,
        refit=refit,
        random_state=random_state,
        verbose=verbose,
        error_score=error_score,
        n_jobs=n_jobs,
        search_mode='bayes',
        x0=BAYES_X0,
    )
elif search_mode == 'evo':
    search = HierarchicalGASearchCV(
        estimator=pipeline,
        param_grid=param_space,
        scoring=candidate_score,
        cv=cv_object,
        refit=refit,
        population_size=population_size,
        generations=generations,
        tournament_size=tournament_size,
        elitism=elitism,
        crossover_probability=crossover_probability,
        mutation_probability=mutation_probability,
        random_state=random_state,
        verbose=verbose,
        error_score=error_score,
        n_jobs=n_jobs,
        initial_population=evolution_seed_candidates,
        elite_reevaluation_folds=elite_reevaluation_folds,
        elite_reevaluation_count=elite_reevaluation_count,
        candidate_time_plot_dir=".",
    )
else:
    deduped_grid = deduplicate_param_grid(param_space, base_params=pipeline.get_params(deep=True))
    search = MultiBranchSearchCV(
        estimator=pipeline,
        search_spaces=deduped_grid,
        scoring=candidate_score,
        cv=cv_object,
        refit=refit,
        verbose=verbose,
        error_score=error_score,
        n_jobs=n_jobs,
        search_mode='grid',
    )

validation_runs = run_validation_searches(
    search=search,
    experiment_df=experiment_df,
    target_col=TARGET_COL,
    validation_param_space=VALIDATION_PARAM_SPACE,
    sensor_columns=sensor_columns,
    train_size=train_size,
    n_splits=n_splits,
    random_state=random_state,
    results_dir=results_dir,
    experiment_name=experiment_name,
    search_mode=search_mode,
    timestamp=timestamp,
    save_ensemble_bundle=save_ensemble_bundle,
    save_oof=save_oof,
)

last_run = validation_runs['last_run']
protocol_results = validation_runs['protocol_results']
experiment_succeeded = bool(last_run.get('experiment_succeeded', False))
if experiment_succeeded:
    search = last_run['search']
    X_train = last_run['X_train']
    y_train = last_run['y_train']
    X_test = last_run['X_test']
    y_test = last_run['y_test']
    eval_results = last_run['holdout_results']




# Analysis

if experiment_succeeded:
    best_model = search.best_estimator_
    best_estimator = best_model.named_steps['estimator']
    history = best_estimator.get_history_dict()

    loss = history.get('loss', [])
    val_loss = history.get('val_loss', [])
    acc = history.get('accuracy', history.get('predictions_accuracy', []))
    val_acc = history.get('val_accuracy', history.get('val_predictions_accuracy', []))

    has_val = len(val_loss) > 0 and len(val_acc) > 0
    epochs_ran = range(1, len(loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(epochs_ran, loss, label='train loss', linewidth=2)
    if has_val:
        ax.plot(epochs_ran, val_loss, label='val loss', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training vs Validation Loss')
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs_ran, acc, label='train acc', linewidth=2)
    if has_val:
        ax.plot(epochs_ran, val_acc, label='val acc', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Training vs Validation Accuracy')
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()

    print(f'Epochs run: {len(loss)}')
    if has_val:
        best_epoch = int(np.argmin(val_loss)) + 1
        print(f'Best val_loss epoch: {best_epoch}  (val_loss={min(val_loss):.4f})')




# Each protocol's holdout was evaluated once after its own search/refit.
if experiment_succeeded:
    print('Last validation protocol:', last_run['validation_mode'])
    print('Holdout competition score:', eval_results['competition_score'])
pd.DataFrame(protocol_results)




print('Experiments CSV:', validation_runs['experiments_path'])
print('Summary JSON:', validation_runs['summary_path'])
print('Ensemble bundle dir:', validation_runs.get('bundle_dir'))




# Trained-model permutation importance

The score is the decrease in sequence macro-F1 after exchanging whole recording inputs between compatible internal-validation sequences. Motion inputs and their derived representations move together in the coherent motion group; each signal descriptor feature is additionally permuted in its own column. Donors share the same chunk count and padding layout.


# Never substitute X_test/y_test here: final holdout is not an importance dataset.
DESCRIPTOR_IMPORTANCE_REPEATS = 3
descriptor_importance = None
if experiment_succeeded and not run_permutation_importance:
    print('Permutation importance skipped (run_permutation_importance = False).')
if experiment_succeeded and run_permutation_importance:
    best_model = search.best_estimator_
    fitted_estimator = best_model.named_steps['estimator']
    internal_ids = pd.Index(getattr(fitted_estimator, 'validation_sequence_ids_', []))
    sequence_col = getattr(fitted_estimator.extractor_, 'sequence_col', 'sequence_id')
    if internal_ids.empty:
        print('Permutation importance skipped: fitted model has no internal validation partition.')
    else:
        raw_internal = X_train.loc[X_train[sequence_col].isin(internal_ids)]
        X_internal = fitted_estimator.extractor_.select_finetuning_sequences(raw_internal, y_train)
        y_internal = y_train.loc[X_internal.index]
        descriptor_importance = compute_permutation_importance(
            best_model, X_internal, y_internal,
            repeats=DESCRIPTOR_IMPORTANCE_REPEATS, random_state=random_state,
            include_descriptor_individual=True, require_internal_validation=True,
            output_dir=results_dir / timestamp,
            prefix=f'{experiment_name}_internal_permutation',
        )
        print('Importance scope:', descriptor_importance.attrs['scope'])
        print('Internal baseline macro-F1:', descriptor_importance.attrs['baseline_macro_f1'])
        print('Permutable sequence fraction:', descriptor_importance.attrs['permutable_fraction'])
        display(descriptor_importance[['kind', 'name', 'importance_mean', 'importance_std',
                                       'n_sequences', 'n_permutable_sequences']])
        display(Image(filename=descriptor_importance.attrs['paths']['plot']))
        print('Importance files:', descriptor_importance.attrs['paths'])




# Parameter report

Bad candidates are CV below 0.71, good candidates are CV 0.71 or above, censored candidates (-1, extraction cap) are separate. Saved as PDF and markdown in the kernel output.


# Post-training parameter report for Bayes and evolution: bad below 0.71,
# good 0.71 or above, censored (-1) separate. Saves PDF + markdown in the
# kernel output (/kaggle/working on Kaggle).
parameter_checkpoint_candidates = [
    Path('/kaggle/working/evolution_checkpoint.json'),
    Path('/kaggle/working/bayes_checkpoint.json'),
    Path('evolution_checkpoint.json'),
    Path('bayes_checkpoint.json'),
]
parameter_checkpoint_path = next(
    (path for path in parameter_checkpoint_candidates if path.exists()), None)
parameter_report_output_dir = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
if parameter_checkpoint_path is None:
    print('Parameter report skipped: no evolution/bayes checkpoint found')
    parameter_report_paths = None
else:
    parameter_report_paths = write_parameter_report(
        checkpoint_path=parameter_checkpoint_path,
        output_dir=parameter_report_output_dir,
        search_mode=search_mode,
        elite_params=getattr(search, 'best_params_', None),
    )
    print('Saved parameter report:', parameter_report_paths)
parameter_report_paths




# Fold runtime distribution

Colourful speed zones with the actual fold count in each zone. Yellow circles finished normally; red diamonds were stopped by the per-fold time budget. No fitted normal curve: the budget truncates the right-hand tail, so textbook normal bands would misstate the folds.

# Per-fold runtimes recorded during the search (seconds -> minutes).
# Folds restored from an old checkpoint have NaN times and are ignored.
fold_times_seconds = [
    fold_time
    for candidate_fold_times in search.cv_results_.get('fold_times', [])
    for fold_time in candidate_fold_times
]
fold_budget_stopped_flags = [
    bool(stopped)
    for candidate_flags in search.cv_results_.get('fold_budget_stopped', [])
    for stopped in candidate_flags
]
recorded_fold_times_minutes = [
    fold_time / 60.0
    for fold_time in fold_times_seconds
    if fold_time == fold_time
]
recorded_budget_stopped = [
    stopped
    for fold_time, stopped in zip(fold_times_seconds, fold_budget_stopped_flags)
    if fold_time == fold_time
]
if recorded_fold_times_minutes:
    fold_time_plot_path = plot_fold_time_distribution(
        fold_times_minutes=recorded_fold_times_minutes,
        budget_stopped=recorded_budget_stopped,
        budget_minutes=max_candidate_seconds / 60.0,
        output_path=Path('fold_time_distribution.png'),
    )
    stopped_fold_count = sum(recorded_budget_stopped)
    print(
        f'Fold times: {len(recorded_fold_times_minutes)} recorded, '
        f'{len(recorded_fold_times_minutes) - stopped_fold_count} finished normally, '
        f'{stopped_fold_count} stopped by the {max_candidate_seconds / 60.0:g}-minute budget.'
    )
    print('Saved:', fold_time_plot_path)
    display(Image(filename=str(fold_time_plot_path)))
else:
    fold_time_plot_path = None
    print('Fold runtime distribution skipped: no per-fold times recorded.')
fold_time_plot_path
candidate_time_series = collect_candidate_time_series(search.cv_results_)
if candidate_time_series["extraction_seconds"] and candidate_time_series["fit_seconds"]:
    candidate_time_plot_paths = plot_candidate_time_distributions(candidate_time_series["extraction_seconds"], candidate_time_series["fit_seconds"], candidate_time_series["total_seconds"], candidate_time_series["extraction_stopped"], candidate_time_series["fit_stopped"], ".")
    print("Saved candidate time distributions:", candidate_time_plot_paths)
    for candidate_time_plot_path in candidate_time_plot_paths.values():
        display(Image(filename=str(candidate_time_plot_path)))




# Search population analysis

Evolution: candidate scores by generation, best and mean, failed candidates, elite re-evaluation and holdout, architecture mean. Bayes: candidate scores by iteration, running best and mean, failed candidates, top candidates and holdout, architecture mean. Cached duplicates are marked and do not double-count in architecture means.

# Post-training population analysis for evolution and Bayes.
population_records = collect_search_candidate_records(search.cv_results_, search_mode, error_score=error_score)
population_summary = summarize_search_population(population_records, search_mode)
population_plot_name = 'evolution_population_analysis.png' if search_mode == 'evo' else 'bayes_population_analysis.png'
population_plot_path = plot_search_population_analysis(
    population_records,
    search_mode=search_mode,
    elite_results=getattr(search, 'elite_reevaluation_results_', None),
    holdout_score=eval_results.get('competition_score') if experiment_succeeded else None,
    output_path=Path(population_plot_name),
)
print('Population summary:', population_summary)
print('Failed candidates:', [record for record in population_records if record['failed']])
print('Saved:', population_plot_path)
display(Image(filename=str(population_plot_path)))
population_plot_path


