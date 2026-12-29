import sys, json, tempfile, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, torch
import utils
from utils import (MultiModalSequenceExtractor, SignalDescriptorOptions, TSAugmentor,
                   MultiBranchTSAIClassifier, HierarchicalBayesSearchCV, candidate_score)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from skopt.space import Categorical, Integer
from unittest.mock import patch


_LOAD_STATE_DICT_CALLS = []
_ORIGINAL_LOAD_STATE_DICT = torch.nn.Module.load_state_dict


def _track_load_state_dict(module, *args, **kwargs):
    _LOAD_STATE_DICT_CALLS.append(module)
    return _ORIGINAL_LOAD_STATE_DICT(module, *args, **kwargs)

print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
assert utils._amp_enabled('cpu') is False
with utils._autocast('cpu'):
    x = torch.randn(4, 4); assert (x @ x).shape == (4, 4)
scaler = utils._grad_scaler('cpu'); assert scaler.is_enabled() is False
print('AMP guard CPU ok')

df = utils.make_synthetic_cmi_df(n_subjects=6, sequences_per_subject=4, n_timesteps=60)
print('synthetic', df.shape)
y = df[['sequence_id', 'subject', 'bfrb', 'gesture']].copy() if 'gesture' in df else df[['sequence_id','subject','bfrb']].copy()

def make_clf(**kw):
    ext = MultiModalSequenceExtractor(signal_descriptors=SignalDescriptorOptions(),
        imu_native_sampling_rate=100.0, rot_native_sampling_rate=100.0,
        thm_native_sampling_rate=20.0, tof_native_sampling_rate=20.0,
        static_backend=None, window_seconds=0.5)
    base = dict(extractor=ext, augmentor=TSAugmentor(prob=0.0, random_state=42),
        arch='Conv1d', branch_units=32, dense_units=32, branch_filters=16, branch_depth=2,
        epochs=3, batch_size=64, dropout=0.0, branch_dropout=0.0, conv_dropout=0.0,
        static_dropout=0.0, fusion_dropout=0.0, weight_decay=0.0, label_smoothing=0.0,
        early_stopping_patience=0, restore_best_weights=False, verbose=1, random_state=42)
    base.update(kw)
    return MultiBranchTSAIClassifier(**base)

# cache hit/miss
ext1 = make_clf().extractor; ext2 = make_clf().extractor
c1 = ext1.raw_chunks(df); f1 = ext1.featurize(c1)
stats1 = dict(utils.SPEED_CACHE_STATS)
c2 = ext2.raw_chunks(df); f2 = ext2.featurize(c2)
print('cache stats', stats1, '->', utils.SPEED_CACHE_STATS)
assert utils.SPEED_CACHE_STATS['branch_imu_hit'] >= 1 and utils.SPEED_CACHE_STATS['descriptor_imu_hit'] >= 1
assert np.allclose(f1['static'], f2['static'])
# mutation does not poison cache
f2['static'][:] = 999
f3 = make_clf().extractor.featurize(make_clf().extractor.raw_chunks(df))
assert not np.allclose(f3['static'], 999)
print('cache hit/miss + mutation isolation ok')

# normal tiny fit + timing history
clf = make_clf(); clf.fit(df, y)
print('fit ok epochs', clf.epochs_run_, 'timed_out', clf.timed_out_,
      'extract_s', round(clf.extraction_seconds_, 2),
      'train_s', [round(v,2) for v in clf.history_['train_seconds']],
      'val_s', [round(v,2) for v in clf.history_['val_seconds']])
assert clf.epochs_run_ == 3 and not clf.fit_failed_

# timeout: tiny budget -> >=1 epoch, timed_out, model usable, score valid not -1
clf2 = make_clf(epochs=100, max_candidate_seconds=0.001)
_LOAD_STATE_DICT_CALLS.clear()
with patch.object(torch.nn.Module, 'load_state_dict', new=_track_load_state_dict):
    clf2.fit(df, y)
print('timeout fit epochs', clf2.epochs_run_, 'timed_out', clf2.timed_out_, 'failed', clf2.fit_failed_)
assert clf2.timed_out_ and clf2.epochs_run_ >= 1 and not clf2.fit_failed_
assert clf2.model_ not in _LOAD_STATE_DICT_CALLS
sc = clf2.score(df, y); print('timeout score', sc); assert sc >= 0

clf3 = make_clf(epochs=100, max_candidate_seconds=0.001, restore_best_weights=True)
_LOAD_STATE_DICT_CALLS.clear()
with patch.object(torch.nn.Module, 'load_state_dict', new=_track_load_state_dict):
    clf3.fit(df, y)
assert clf3.timed_out_ and clf3.model_ in _LOAD_STATE_DICT_CALLS

# Bayes checkpoint + resume (CPU sequential ask/tell path)
with tempfile.TemporaryDirectory() as td:
    ckpt = os.path.join(td, 'bayes_checkpoint.json')
    space = {'estimator__dense_units': Integer(16, 64),
             'estimator__branch_units': Integer(16, 64),
             'estimator__learning_rate': Categorical([1e-3, 2e-3])}
    cv = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    groups = df.groupby('sequence_id')['subject'].first()
    # groups arg is per-row in their usage; pass subject column aligned to df
    search = HierarchicalBayesSearchCV(
        estimator=Pipeline([('estimator', make_clf(epochs=2))]), search_spaces=space,
        n_iter=3, scoring=candidate_score, cv=cv, refit=False, verbose=1,
        error_score=-1.0, n_jobs=1, checkpoint_path=ckpt)
    search.fit(df, y, groups=df['subject'])
    saved = json.load(open(ckpt))
    print('checkpoint keys', sorted(saved), 'x_obs', len(saved['x_obs']), 'best', saved['best_score'])
    assert len(saved['x_obs']) == 3 and saved['cache_version'] == utils.CACHE_VERSION
    # resume: n_iter=5 should only run 2 more
    search2 = HierarchicalBayesSearchCV(
        estimator=Pipeline([('estimator', make_clf(epochs=2))]), search_spaces=space,
        n_iter=5, scoring=candidate_score, cv=cv, refit=False, verbose=1,
        error_score=-1.0, n_jobs=1, checkpoint_path=ckpt, resume_from_checkpoint=True)
    search2.fit(df, y, groups=df['subject'])
    saved2 = json.load(open(ckpt))
    print('resumed x_obs', len(saved2['x_obs']))
    assert len(saved2['x_obs']) == 5

# ask(n_points=2) logic sanity with real skopt
from skopt import Optimizer
from skopt.space import Real
opt = Optimizer([Integer(16, 64), Real(1e-4, 2e-3)], random_state=42, n_initial_points=0)
opt.tell([32, 1e-3], -0.5)  # resumed/initial point told first, as in fit()
pts = opt.ask(n_points=2); assert len(pts) == 2
for pt, val in zip(pts, [0.5, 0.4]): opt.tell(pt, -val)
print('ask(n_points=2)/tell pair ok', pts)
print('ALL SMOKE TESTS PASSED')
