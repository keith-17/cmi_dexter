"""Runtime optimisation helpers: opt-in, default behaviour unchanged."""
import numpy as np
import torch
from torch import nn

from src import utils


def test_extraction_fingerprint_ignores_architecture_and_optimizer_genes():
    base = {
        "estimator__extractor__window_seconds": 2.0,
        "estimator__extractor__tof_modes": ("raw",),
        "estimator__arch": "Conv1d",
        "estimator__learning_rate": 1e-3,
        "estimator__branch_filters": 64,
    }
    changed_model = dict(base, estimator__arch="modernbert_seq",
                         estimator__learning_rate=1e-4,
                         estimator__branch_filters=600)
    changed_extractor = dict(base, estimator__extractor__window_seconds=3.0)
    assert utils.extraction_cache_fingerprint(base) == utils.extraction_cache_fingerprint(changed_model)
    assert utils.extraction_cache_fingerprint(base) != utils.extraction_cache_fingerprint(changed_extractor)


def test_staged_fold_plan_and_promotion_with_exploration():
    plan = utils.staged_fold_plan(n_candidates=20, n_folds=3, screen_folds=1,
                                  promote_fraction=0.25)
    assert plan["full_fits"] == 60
    assert plan["staged_fits"] == 20 + 5 * 3
    assert plan["fits_saved"] == 25
    scores = [0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4]
    promoted = utils.promoted_candidate_indices(
        scores, promote_fraction=0.25, exploration_fraction=0.125,
        rng=np.random.default_rng(0))
    assert 1 in promoted and 2 in promoted
    assert len(promoted) == 3  # top 2 plus one exploration pick
    assert promoted == sorted(promoted)


def test_surrogate_selection_keeps_exploration_and_discards_poor():
    history = [{"estimator__branch_filters": value, "estimator__arch": "Conv1d"}
               for value in range(20, 420, 20)]
    history_scores = [value / 1000.0 for value in range(20, 420, 20)]
    children = [{"estimator__branch_filters": value, "estimator__arch": "Conv1d"}
                for value in (20, 40, 380, 400, 200, 220)]
    selected = utils.select_surrogate_offspring(
        children, history, history_scores, keep_count=3,
        exploration_fraction=1 / 3, rng=np.random.default_rng(1))
    assert len(selected) == 3
    filters = [child["estimator__branch_filters"] for child in selected]
    assert 400 in filters or 380 in filters


def test_search_space_pruning_narrows_numeric_and_categorical():
    space = utils.prepare_evolutionary_space({
        "estimator__branch_filters": utils.EInt(10, 1000),
        "estimator__learning_rate": utils.EFloat(1e-5, 1e-2, distribution="log-uniform"),
        "estimator__arch": utils.ECat(["Conv1d", "modernbert_seq", "coord_temp_cnn_mhsa"]),
    })
    history = [
        {"estimator__branch_filters": 500, "estimator__learning_rate": 1e-4,
         "estimator__arch": "coord_temp_cnn_mhsa"},
        {"estimator__branch_filters": 600, "estimator__learning_rate": 2e-4,
         "estimator__arch": "coord_temp_cnn_mhsa"},
        {"estimator__branch_filters": 20, "estimator__learning_rate": 1e-2,
         "estimator__arch": "Conv1d"},
        {"estimator__branch_filters": 30, "estimator__learning_rate": 5e-3,
         "estimator__arch": "modernbert_seq"},
    ]
    pruned = utils.prune_search_space(space, history, [0.9, 0.85, 0.1, 0.2],
                                      keep_fraction=0.5)
    assert pruned["estimator__branch_filters"].lower >= 500
    assert pruned["estimator__arch"].choices == ["coord_temp_cnn_mhsa"]
    assert pruned["estimator__learning_rate"].upper < 1e-2


def test_compile_and_fused_optimizer_helpers_are_opt_in():
    model = nn.Linear(4, 2)
    same_model, seconds, error = utils.maybe_compile_model(
        model, enabled=False, mode="reduce-overhead", device="cpu")
    assert same_model is model and seconds == 0.0 and error is None
    optimizer = utils.build_adam_optimizer(
        model.parameters(), optimizer_name="adamw", learning_rate=1e-3,
        weight_decay=0.0, device="cpu", use_fused=True)
    assert isinstance(optimizer, torch.optim.AdamW)


def test_hopeless_and_adaptive_patience_helpers():
    assert utils.should_abort_hopeless_fold(
        epoch=3, min_epochs=3, val_loss=5.0, first_val_loss=1.0,
        loss_factor=2.0, absolute_threshold=None)
    assert not utils.should_abort_hopeless_fold(
        epoch=2, min_epochs=3, val_loss=5.0, first_val_loss=1.0,
        loss_factor=2.0, absolute_threshold=None)
    assert utils.adaptive_patience(base_patience=10, epoch=1, total_epochs=50,
                                   enabled=False) == 10
    assert utils.adaptive_patience(base_patience=10, epoch=40, total_epochs=50,
                                   enabled=True) == 5


def test_checkpoint_payload_includes_cache_and_rng_fingerprints(tmp_path):
    path = tmp_path / "evolution_checkpoint.json"
    rng = np.random.default_rng(42)
    utils._save_evolution_checkpoint(
        str(path), [0], [1], [{"estimator__arch": "Conv1d"}], [[0.5]],
        [1.0], [[1.0]], 42, rng_state=rng.bit_generator.state)
    payload = utils._read_bayes_checkpoint(str(path))
    assert payload["cache_fingerprint"]
    assert payload["cache_version"] == utils.CACHE_VERSION
    assert payload["rng_state"]["bit_generator"] == "PCG64"


def test_next_run_architectures_are_supported():
    for architecture in ("coord_temp_cnn_mhsa", "modernbert_seq", "Conv1d",
                         "bigru_attention", "se_resnet_bigru", "transformer_gru"):
        assert architecture in utils.TSAI_ARCHS
    assert hasattr(utils, "_BiGRUAttentionBackbone")


def test_new_classifier_and_ga_params_default_off():
    classifier = utils.MultiBranchTSAIClassifier()
    assert classifier.use_torch_compile is False
    assert classifier.use_fused_optimizer is False
    assert classifier.hopeless_abort_enabled is False
    search = utils.MultiBranchGASearchCV(estimator=classifier)
    assert search.multi_fidelity_enabled is False
    assert search.surrogate_enabled is False
    assert search.search_space_pruning_enabled is False


def test_ga_multi_fidelity_surrogate_pruning_and_resume_smoke(tmp_path):
    import pandas as pd
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.model_selection import GroupKFold

    class TinyClassifier(ClassifierMixin, BaseEstimator):
        def __init__(self, arch="Conv1d", quality=0, epochs=10,
                     max_candidate_seconds=600):
            self.arch = arch
            self.quality = quality
            self.epochs = epochs
            self.max_candidate_seconds = max_candidate_seconds

        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    def score(model, X, y):
        return float(model.quality)

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"value": rng.normal(size=90)})
    target = pd.Series(rng.integers(0, 2, size=90))
    groups = pd.Series(np.repeat(np.arange(18), 5))
    checkpoint = tmp_path / "evolution_checkpoint.json"
    search = utils.MultiBranchGASearchCV(
        estimator=TinyClassifier(),
        param_grid={"quality": utils.ECat([0, 1, 2, 3, 4, 5]),
                    "arch": utils.ECat(["Conv1d", "bigru_attention",
                                        "se_resnet_bigru", "transformer_gru",
                                        "coord_temp_cnn_mhsa", "modernbert_seq"])},
        cv=GroupKFold(n_splits=3), scoring=score, population_size=6,
        generations=3, tournament_size=2, mutation_probability=0.2,
        refit=False, verbose=0, n_jobs=1, checkpoint_path=str(checkpoint),
        multi_fidelity_enabled=True, multi_fidelity_screen_folds=1,
        multi_fidelity_promote_fraction=0.5,
        multi_fidelity_exploration_fraction=0.0,
        multi_fidelity_full_from_generation=2,
        elite_reevaluation_folds=3, elite_reevaluation_count=3,
        surrogate_enabled=True, surrogate_start_generation=1,
        search_space_pruning_enabled=True,
        search_space_pruning_start_generation=2)
    search.fit(frame, target, groups=groups)
    fidelities = [row["fidelity"] for row in search.cv_results_["candidate_metadata"]]
    generations = [row["generation"] for row in search.cv_results_["candidate_metadata"]]
    assert "screen_only" in fidelities and "full" in fidelities
    assert all(fidelity == "screen_only" for fidelity, generation in zip(fidelities, generations)
               if generation < 2)
    assert all(fidelity == "full" for fidelity, generation in zip(fidelities, generations)
               if generation >= 2)
    assert len(search.elite_reevaluation_results_) == 3
    payload = utils._read_bayes_checkpoint(str(checkpoint))
    assert payload["rng_state"] and payload["cache_fingerprint"]
    resumed = utils.MultiBranchGASearchCV(
        estimator=TinyClassifier(),
        param_grid={"quality": utils.ECat([0, 1, 2, 3, 4, 5]),
                    "arch": utils.ECat(["Conv1d"])},
        cv=GroupKFold(n_splits=3), scoring=score, population_size=2,
        generations=0, refit=False, verbose=0, n_jobs=1,
        checkpoint_path=str(checkpoint), resume_from_checkpoint=True)
    resumed.fit(frame, target, groups=groups)
    assert resumed.resumed_candidate_count_ > 0


def test_nsga2_ranks_score_time_variance():
    ranks = utils.nsga2_ranks(
        scores=[0.8, 0.7, 0.6],
        times=[100.0, 50.0, 200.0],
        variances=[0.01, 0.02, 0.03],
    )
    assert ranks[0] == 0 and ranks[1] == 0 and ranks[2] > 0
