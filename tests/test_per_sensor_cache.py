"""Per-sensor extraction cache and evolution pruning (29 Dec 2026).

Run with a torch stub on PYTHONPATH where torch is unavailable; these
tests never train a model.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from src import utils
from src.utils import MultiModalSequenceExtractor, SignalDescriptorOptions


def make_extractor(**overrides):
    params = {
        "signal_descriptors": SignalDescriptorOptions(
            motion_stats="basic", power_branches="thm|tof"),
        "static_backend": None,
        "window_seconds": 0.5,
        "orientation_features": True,
        "thermal_features": True,
    }
    params.update(overrides)
    return MultiModalSequenceExtractor(**params)


def make_frame():
    return utils.make_synthetic_cmi_df(
        n_subjects=2, sequences_per_subject=2, n_timesteps=60)


def stats_delta(before, after):
    return {key: after.get(key, 0) - before.get(key, 0)
            for key in set(before) | set(after)}


def test_same_config_hits_every_branch_and_static_family():
    utils._clear_speed_cache()
    frame = make_frame()
    first = make_extractor()
    first_chunks = first.featurize(first.raw_chunks(frame))
    before = dict(utils.SPEED_CACHE_STATS)
    second = make_extractor()
    second_chunks = second.featurize(second.raw_chunks(frame))
    delta = stats_delta(before, dict(utils.SPEED_CACHE_STATS))
    for branch in ("imu", "thm", "tof"):
        assert delta[f"branch_{branch}_hit"] == 1
        assert delta[f"branch_{branch}_miss"] == 0
        assert second_chunks["branches"][branch] is first_chunks["branches"][branch]
        assert not second_chunks["branches"][branch].flags.writeable
    assert delta["descriptor_imu_hit"] == 1
    assert delta["descriptor_thm_hit"] == 1
    assert delta["descriptor_tof_hit"] == 1
    assert delta["family_orientation_posture_hit"] == 1
    assert delta["family_thermal_dynamics_hit"] == 1
    np.testing.assert_allclose(first_chunks["static"], second_chunks["static"])
    utils._clear_speed_cache()


def test_tof_only_change_reuses_imu_and_thermal():
    utils._clear_speed_cache()
    frame = make_frame()
    base = make_extractor(tof_modes="sensor_stats")
    base_chunks = base.featurize(base.raw_chunks(frame))
    before = dict(utils.SPEED_CACHE_STATS)
    changed = make_extractor(tof_modes="pooled_stats|sensor_stats")
    changed_chunks = changed.featurize(changed.raw_chunks(frame))
    delta = stats_delta(before, dict(utils.SPEED_CACHE_STATS))
    assert delta["branch_imu_hit"] == 1 and delta["branch_imu_miss"] == 0
    assert delta["branch_thm_hit"] == 1 and delta["branch_thm_miss"] == 0
    assert delta["branch_tof_hit"] == 0 and delta["branch_tof_miss"] == 1
    assert delta["descriptor_imu_hit"] == 1
    assert delta["descriptor_thm_hit"] == 1
    assert delta["descriptor_tof_miss"] == 1
    assert delta["family_orientation_posture_hit"] == 1
    assert delta["family_thermal_dynamics_hit"] == 1
    np.testing.assert_array_equal(
        base_chunks["branches"]["imu"], changed_chunks["branches"]["imu"])
    np.testing.assert_array_equal(
        base_chunks["branches"]["thm"], changed_chunks["branches"]["thm"])
    assert changed_chunks["branches"]["tof"].shape[2] > base_chunks["branches"]["tof"].shape[2]
    utils._clear_speed_cache()


def test_cached_branch_mutation_cannot_poison_cache():
    utils._clear_speed_cache()
    frame = make_frame()
    extractor = make_extractor()
    chunks = extractor.raw_chunks(frame)
    original = float(chunks["branches"]["imu"][0, 0, 0])
    with pytest.raises(ValueError):
        chunks["branches"]["imu"][0, 0, 0] = 999.0
    again = make_extractor().raw_chunks(frame)
    assert float(again["branches"]["imu"][0, 0, 0]) == original
    utils._clear_speed_cache()


def test_featurize_uses_branch_identity_without_chunk_fingerprint(monkeypatch):
    utils._clear_speed_cache()
    frame = make_frame()
    extractor = make_extractor()
    raw = extractor.raw_chunks(frame)
    monkeypatch.setattr(
        utils, "_chunks_fingerprint",
        lambda chunks: (_ for _ in ()).throw(AssertionError("hashed chunks")))
    featured = extractor.featurize(raw)
    assert featured["static"].shape[0] == len(raw["sequence_ids"])
    utils._clear_speed_cache()


def test_cache_byte_budget_evicts_lru(monkeypatch):
    utils._clear_speed_cache()
    monkeypatch.setattr(utils, "SPEED_CACHE_MAX_ENTRIES", 100)
    monkeypatch.setattr(utils, "SPEED_CACHE_MAX_BYTES", 4096)
    for index in range(6):
        utils._cache_put(
            f"bytes-{index}",
            {"branches": {"imu": np.full((16, 16), float(index), dtype=np.float32)}})
    assert utils._speed_cache_bytes() <= 4096
    assert utils._cache_get("bytes-0", "raw") is None
    assert utils._cache_get("bytes-5", "raw") is not None
    utils._clear_speed_cache()
    assert utils._speed_cache_bytes() == 0


def test_scaler_stats_cached_by_branch_identity():
    utils._clear_speed_cache()
    frame = make_frame()
    extractor = make_extractor()
    featured = extractor.featurize(extractor.raw_chunks(frame))
    extractor.fit_scalers(featured)
    before = dict(utils.SPEED_CACHE_STATS)
    second = make_extractor()
    second_featured = second.featurize(second.raw_chunks(frame))
    second.fit_scalers(second_featured)
    delta = stats_delta(before, dict(utils.SPEED_CACHE_STATS))
    assert delta["scaler_imu_hit"] == 1
    assert delta["scaler_thm_hit"] == 1
    assert delta["scaler_tof_hit"] == 1
    assert delta["scaler_static_hit"] == 1
    np.testing.assert_allclose(
        extractor.scalers_["imu"][0], second.scalers_["imu"][0])
    utils._clear_speed_cache()


def test_augmentation_drops_branch_cache_identity():
    utils._clear_speed_cache()
    frame = make_frame()
    raw = make_extractor().raw_chunks(frame)
    augmentor = utils.TSAugmentor(prob=1.0, augmentations="jitter", n_copies=1)
    augmented = augmentor.augment_chunks(raw, np.random.default_rng(42))
    assert "_branch_keys" not in augmented
    utils._clear_speed_cache()


def test_evolution_space_pruning_lines():
    notebook_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks" / "evolution_chain" / "multibranch-evolution.ipynb")
    notebook = json.loads(notebook_path.read_text())
    evolution_cells = [
        "".join(cell.get("source", [])) for cell in notebook["cells"]
        if "EVOLUTIONARY_PARAM_SPACE = {" in "".join(cell.get("source", []))]
    assert len(evolution_cells) == 1
    space = evolution_cells[0]
    expected_lines = [
        "'estimator__arch': ECat(['Conv1d', 'se_resnet_bigru', 'modernbert_seq'])",
        "'estimator__extractor__acc_modes': ECat(['raw|jerk', 'raw|linear'])",
        "'estimator__extractor__filter_mode': ECat(['wavelet'])",
        "'estimator__extractor__rotation_modes': ECat([None, 'quaternion', 'euler|angular_velocity', 'quaternion|angular_velocity', 'quaternion|euler|angular_velocity'])",
        "'estimator__extractor__scaling_mode': ECat(['standard'])",
        "'estimator__extractor__thermal_features': ECat([True])",
        "'estimator__extractor__orientation_features': ECat([True])",
        "'estimator__extractor__cross_modal_features': ECat([False])",
        "'estimator__extractor__events_complexity_features': ECat([False])",
        "'estimator__extractor__tof_spatial_features': ECat([False])",
        "'estimator__extractor__tof_temporal_features': ECat([False])",
        "'estimator__extractor__tsfel_domains': ECat([None])",
        "'estimator__dropout': EFloat(0.0, 0.5)",
        "'estimator__branch_dropout': EFloat(0.0, 0.5)",
        "'estimator__conv_dropout': EFloat(0.0, 0.5)",
        "'estimator__static_dropout': EFloat(0.0, 0.5)",
        "'estimator__fusion_dropout': EFloat(0.0, 0.5)",
        "'estimator__learning_rate': EFloat(5e-6, 2.5e-4, prior='log-uniform')",
        "'estimator__augmentor__modality_dropout_p': ECat([0.0, 0.25])",
        "'estimator__augmentor__scaling_sigma': ECat([0.0, 0.05, 0.1])",
    ]
    for line in expected_lines:
        assert line in space, line
    assert "time_warp|time_shift|crop|temporal_mask|channel_drop" not in space
    assert "'jitter|noise|scaling|magnitude_warp'" in space


def test_training_budget_starts_after_extraction_before_augmentation():
    source = (Path(__file__).resolve().parents[1] / "src" / "utils.py").read_text()
    fit_source = source[source.index("    def _fit_impl(self, X: pd.DataFrame, y: Any):"):]
    fit_source = fit_source[:fit_source.index("    def _stage_chunks")]
    extraction_done = fit_source.index("self.extraction_seconds_ = time.monotonic() - extraction_started_at")
    budget_start = fit_source.index("budget_started_at = time.monotonic()")
    augmentation = fit_source.index("if self.augmentor_.enabled():")
    validation_extraction = fit_source.index("val_chunks = self.extractor_.transform_chunks(X_val)")
    assert validation_extraction < extraction_done < budget_start < augmentation
    assert "_check_budget" not in fit_source
    assert "time.monotonic() - budget_started_at" in fit_source
    assert "t_budget=" in fit_source
    assert "self.training_budget_elapsed_seconds_" in fit_source


def test_tabular_extraction_outside_candidate_budget(monkeypatch):
    import time
    from sklearn.dummy import DummyClassifier

    frame = make_frame()
    labels = frame[["sequence_id", "subject", "bfrb", "gesture"]].copy()
    original_raw_chunks = MultiModalSequenceExtractor.raw_chunks

    def slow_raw_chunks(extractor, values):
        time.sleep(0.05)
        return original_raw_chunks(extractor, values)

    monkeypatch.setattr(MultiModalSequenceExtractor, "raw_chunks", slow_raw_chunks)
    classifier = utils.TabularMultiModalClassifier(
        extractor=make_extractor(),
        estimator=DummyClassifier(strategy="prior"),
        max_candidate_seconds=0.01,
    )
    classifier.fit(frame, labels)
    assert not classifier.fit_failed_
    assert classifier.extraction_seconds_ > 0.01
    assert classifier.training_budget_seconds_ == 0.01
    assert classifier.training_budget_elapsed_seconds_ < classifier.extraction_seconds_
    assert not classifier.timed_out_
    utils._clear_speed_cache()
