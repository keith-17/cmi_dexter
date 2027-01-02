"""Tests for src/novelty_evolution_utils.py (novelty-blended evolution)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from novelty_evolution_utils import (  # noqa: E402
    NoveltyEvolutionConfig,
    adapt_mutation_rate,
    assign_islands,
    blend_weights,
    candidate_id,
    child_metadata,
    elite_indices,
    inherit_mutation_rate,
    migration_plan,
    mutate_params,
    novelty_scores,
    rank_percentiles,
    repair_params,
    same_species_pool,
    selection_scores,
    species_key,
    tournament_winner,
    uniform_crossover,
)

CONFIG = NoveltyEvolutionConfig()


class FakeCategorical:
    def __init__(self, choices):
        self.choices = list(choices)


class FakeFloat:
    def __init__(self, lower, upper, distribution="uniform"):
        self.lower = float(lower)
        self.upper = float(upper)
        self.distribution = distribution


class FakeInt:
    def __init__(self, lower, upper):
        self.lower = int(lower)
        self.upper = int(upper)
        self.distribution = "uniform"


def make_params(arch="conv1d", backend="tsfel", aux=False, spectrogram=False,
                branch_units=128, batch_size=64, learning_rate=1e-3):
    return {
        "estimator__arch": arch,
        "estimator__extractor__static_backend": backend,
        "estimator__use_auxiliary_heads": aux,
        "estimator__use_spectrogram_branch": spectrogram,
        "estimator__branch_units": branch_units,
        "estimator__fusion_units": 128,
        "estimator__batch_size": batch_size,
        "estimator__learning_rate": learning_rate,
    }


def test_blend_weights_switch_at_generation_five():
    assert blend_weights(0, CONFIG) == (0.8, 0.2)
    assert blend_weights(4, CONFIG) == (0.8, 0.2)
    assert blend_weights(5, CONFIG) == (0.9, 0.1)
    assert blend_weights(9, CONFIG) == (0.9, 0.1)


def test_rank_percentiles_zero_is_best_with_average_ties():
    percentiles = rank_percentiles([0.7, 0.9, 0.9, 0.5], maximise=True)
    assert percentiles[3] == pytest.approx(1.0)
    assert percentiles[1] == pytest.approx(percentiles[2])
    assert percentiles[1] == pytest.approx(0.5 / 3.0)


def test_novelty_rewards_rare_descriptor_and_penalises_duplicates():
    crowd = [make_params() for _ in range(20)]
    rare = make_params(arch="modernbert_seq", backend="catch22", aux=True,
                       spectrogram=True, branch_units=900)
    population = crowd + [rare]
    novelty = novelty_scores(population, archive=[], config=CONFIG)
    assert novelty[-1] > novelty[0]
    assert novelty[0] == pytest.approx(0.0)


def test_novelty_uses_archive_and_deduplicates_it():
    population = [make_params(), make_params(arch="bigru_attention")]
    archive = [make_params() for _ in range(30)]
    novelty = novelty_scores(population, archive=archive, config=CONFIG)
    # The archived architecture is crowded even though the population is small.
    assert novelty[1] > novelty[0]


def test_selection_blend_and_sharing_penalty():
    population = [make_params() for _ in range(8)] + [
        make_params(arch="modernbert_seq", backend="catch22")
    ]
    fitness = [0.79] * 9
    novelty = [0.0] * 8 + [2.0]
    scores = selection_scores(
        population, fitness, novelty, [0] * 9, parent_generation=0, config=CONFIG
    )
    assert scores.sharing_penalty[0] == pytest.approx(0.05 * 3.0)
    assert scores.sharing_penalty[-1] == pytest.approx(0.0)
    assert scores.ranked_indices[0] == 8


def test_nsga_rank_is_secondary_key():
    population = [make_params(arch="a"), make_params(arch="b")]
    scores = selection_scores(
        population, [0.8, 0.8], [1.0, 1.0], [1, 0],
        parent_generation=0, config=CONFIG,
    )
    assert scores.ranked_indices[0] == 1


def test_tournament_winner_respects_pool_and_blend():
    population = [make_params(arch=str(index)) for index in range(10)]
    fitness = [0.5 + 0.01 * index for index in range(10)]
    scores = selection_scores(
        population, fitness, [0.0] * 10, [0] * 10,
        parent_generation=0, config=CONFIG,
    )
    rng = np.random.default_rng(0)
    winner = tournament_winner([9], scores, fitness, [0] * 10, rng, CONFIG)
    assert winner == 9


def test_islands_species_pools_elites_and_migration():
    population = [
        make_params(arch=arch, backend=backend)
        for arch in ("conv1d", "modernbert_seq")
        for backend in ("tsfel", "catch22")
        for _ in range(3)
    ]
    island_ids = assign_islands(population, CONFIG)
    assert sorted(set(island_ids)) == [0, 1, 2]
    pool = same_species_pool(population, island_ids, 0)
    assert all(species_key(population[index]) == species_key(population[0])
               for index in pool)
    fitness = [0.5 + 0.01 * index for index in range(len(population))]
    scores = selection_scores(
        population, fitness, [0.0] * len(population),
        [0] * len(population), parent_generation=0, config=CONFIG,
    )
    elites = elite_indices(scores, island_ids, CONFIG)
    assert len(elites) == 3
    assert sorted(island_ids[index] for index in elites) == [0, 1, 2]
    assert migration_plan(scores, island_ids, 1, CONFIG) == []
    plan = migration_plan(scores, island_ids, 2, CONFIG)
    assert len(plan) == 3
    assert all(entry["to_island"] == (entry["from_island"] + 1) % 3
               for entry in plan)


def test_operators_and_repair():
    rng = np.random.default_rng(1)
    space = {
        "estimator__arch": FakeCategorical(["conv1d", "modernbert_seq"]),
        "estimator__branch_units": FakeInt(32, 900),
        "estimator__batch_size": FakeInt(8, 128),
        "estimator__learning_rate": FakeFloat(1e-5, 1e-1, "log-uniform"),
    }
    parent_one = make_params()
    parent_two = make_params(arch="modernbert_seq", branch_units=900,
                             batch_size=16, learning_rate=0.05)
    child = uniform_crossover(parent_one, parent_two, rng)
    assert set(child) == set(parent_one)
    mutated = mutate_params(child, space, 1.0, rng, CONFIG)
    assert mutated["estimator__arch"] != child["estimator__arch"]
    assert 32 <= mutated["estimator__branch_units"] <= 900
    assert 1e-5 <= mutated["estimator__learning_rate"] <= 1e-1
    repaired, repairs = repair_params(parent_two, space, rng, CONFIG)
    assert repaired["estimator__learning_rate"] == pytest.approx(1e-4)
    assert repairs


def test_mutation_rate_gene_stays_in_bounds():
    rng = np.random.default_rng(2)
    rate = CONFIG.base_mutation_rate
    for _ in range(200):
        rate = adapt_mutation_rate(rate, rng, CONFIG)
        assert CONFIG.mutation_rate_minimum <= rate <= CONFIG.mutation_rate_maximum
    child_rate = inherit_mutation_rate(0.05, 0.30, rng, CONFIG)
    assert CONFIG.mutation_rate_minimum <= child_rate <= CONFIG.mutation_rate_maximum


def test_child_metadata_carries_parent_ids():
    metadata = child_metadata(
        generation=3, position=17, parent_ids=["g02p01", "g02p09"],
        island_id=1, species=("conv1d", "tsfel"), mutation_rate=0.15,
        repairs=[],
    )
    assert metadata["candidate_id"] == candidate_id(3, 17) == "g03p17"
    assert metadata["parent_ids"] == ["g02p01", "g02p09"]


def test_novelty_notebook_wide_unit_ranges_and_exposed_keys():
    """Keith 2 Jan: unit ranges genuinely wide; constructor keys exposed.

    232 leaf constructor keys, evolution space exposes 231; only
    estimator__candidate_failure_log (infra log path set by notebook)
    is excluded.
    """
    import ast
    import json

    notebook = json.loads(
        (Path(__file__).resolve().parents[1]
         / "notebooks/novelty_evolution_chain"
         / "multibranch-novelty-evolution.ipynb").read_text(encoding="utf-8"))
    source = next(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
        if "EVOLUTIONARY_PARAM_SPACE = {" in "".join(cell.get("source", [])))
    assignment = next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "EVOLUTIONARY_PARAM_SPACE"
                for t in node.targets)
        and isinstance(node.value, ast.Dict))
    space = {ast.literal_eval(k): ast.unparse(v)
             for k, v in zip(assignment.value.keys, assignment.value.values)}
    assert space["estimator__branch_filters"].startswith("EInt(50, 1000)")
    assert space["estimator__branch_units"].startswith("EInt(50, 1000)")
    assert space["estimator__fusion_units"].startswith("EInt(50, 1000)")
    assert space["estimator__dense_units"].startswith("EInt(10, 600)")
    assert space["estimator__static_units"].startswith("EInt(16, 500)")
    for key in (
        "estimator__extractor__filter_problematic_sequences",
        "estimator__adaptive_early_stopping",
        "estimator__hopeless_abort_enabled",
        "estimator__hopeless_abort_min_epochs",
        "estimator__hopeless_abort_loss_factor",
        "estimator__hopeless_abort_val_loss_threshold",
        "estimator__use_fused_optimizer",
        "estimator__use_torch_compile",
        "estimator__torch_compile_mode",
    ):
        assert key in space, key
    assert "estimator__candidate_failure_log" not in space
    assert len(space) == 231


def _novelty_space():
    import ast
    import json
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/novelty_evolution_chain"
                           / "multibranch-novelty-evolution.ipynb").read_text())
    source = next("".join(c.get("source", [])) for c in notebook["cells"]
                  if "EVOLUTIONARY_PARAM_SPACE = {" in "".join(c.get("source", [])))
    assignment = next(n for n in ast.walk(ast.parse(source))
                      if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name)
                              and t.id == "EVOLUTIONARY_PARAM_SPACE" for t in n.targets)
                      and isinstance(n.value, ast.Dict))
    space = {}
    for k, v in zip(assignment.value.keys, assignment.value.values):
        # ECat([...]) -> literal list; EInt(a, b) -> tuple
        try:
            space[ast.literal_eval(k)] = ast.literal_eval(v.args[0]) if v.args else None
        except (ValueError, SyntaxError):
            space[ast.literal_eval(k)] = None
        if isinstance(v, ast.Call) and getattr(v.func, "id", "") in {"EInt", "EFloat"}:
            space[ast.literal_eval(k)] = tuple(ast.literal_eval(a) for a in v.args)
    return root, space


def test_novelty_sensor_combinations_twenty_each_and_valid_tokens():
    """Keith 2 Jan: max 20 combos/sensor incl. None, raw, all-together.

    Tokens must be subsets of the extractor's allowed sets in src/utils.py
    (acc/thm literals in _modes, ROTATION_MODE_SET, TOF_MODE_SET).
    """
    import ast
    import re
    root, space = _novelty_space()
    utils_src = (root / "src/utils.py").read_text()
    allowed = {}
    for name in ("ROTATION_MODE_SET", "TOF_MODE_SET"):
        allowed[name] = set(ast.literal_eval(
            re.search(rf"{name} = (\{{[^}}]+\}})", utils_src).group(1)))
    allowed["acc"] = set(ast.literal_eval(re.search(
        r'_pipe_modes\(self\.acc_modes, (\{[^}]+\})', utils_src).group(1)))
    allowed["thm"] = set(ast.literal_eval(re.search(
        r'_pipe_modes\(self\.thm_modes, (\{[^}]+\})', utils_src).group(1)))
    checks = {
        "estimator__extractor__acc_modes": allowed["acc"],
        "estimator__extractor__rotation_modes": allowed["ROTATION_MODE_SET"],
        "estimator__extractor__tof_modes": allowed["TOF_MODE_SET"],
        "estimator__extractor__thm_modes": allowed["thm"],
    }
    for key, tokens_allowed in checks.items():
        combos = space[key]
        assert len(combos) == 20, key
        assert len({str(c) for c in combos}) == 20, key
        assert None in combos and "raw" in combos, key
        # all-together combo present
        assert any(c and set(c.split("|")) == tokens_allowed for c in combos), key
        for combo in combos:
            if combo is not None:
                assert set(combo.split("|")) <= tokens_allowed, (key, combo)
    assert space["estimator__attention_heads"] == (1, 8)
    # None can show phenotypically: preset/orientation/magnitudes open
    assert space["estimator__extractor__imu_feature_preset"] == [None, "public_core"]
    assert space["estimator__extractor__orientation_features"] == [False, True]


def test_novelty_descriptor_distinguishes_sensor_none():
    from novelty_evolution_utils import behaviour_descriptor
    base = make_params()
    none_params = dict(base, **{
        "estimator__extractor__acc_modes": None,
        "estimator__extractor__rotation_modes": None,
        "estimator__extractor__tof_modes": None,
        "estimator__extractor__thm_modes": None})
    raw_params = dict(base, **{
        "estimator__extractor__acc_modes": "raw",
        "estimator__extractor__rotation_modes": "raw",
        "estimator__extractor__tof_modes": "raw",
        "estimator__extractor__thm_modes": "raw"})
    archs, fams = ["conv1d"], ["tsfel"]
    d_none = behaviour_descriptor(none_params, archs, fams, 1)
    d_raw = behaviour_descriptor(raw_params, archs, fams, 1)
    assert d_none.shape == d_raw.shape
    assert not np.allclose(d_none, d_raw)


def test_novelty_signal_descriptor_expansion_valid():
    """Keith 2 Jan: descriptors expanded; every choice validates.

    Baseline band (2, 50) first, bands chopped to 50 reusing old
    grid/default/tsfresh/STFT definitions found in repo notebooks/src.
    Nyquist stays 'clip': 'error' would invalidate band hi=50 on
    20 Hz thermopile/ToF descriptor branches.
    """
    import itertools
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from base_utils import SignalDescriptorOptions
    root, space = _novelty_space()
    pre = "estimator__extractor__signal_descriptors__"
    choices = {k[len(pre):]: v for k, v in space.items() if k.startswith(pre)}
    assert len(choices["motion_stats"]) == 20
    assert len(choices["spectral_stats"]) == 20
    assert choices["periodicity"] == [None, "acf", "acf_harmonic_checked",
                                       "acf_cadence", "acf_parabolic_fundamental"]
    assert choices["quality"] == [None, "report", "features"]
    assert choices["signal"] == ["raw", "linear", "angular_speed"]
    assert choices["detrend"] == ["constant", "linear"]
    assert choices["nyquist_policy"] == ["clip"]
    assert choices["band"][0] == (2, 50)
    assert (0.5, 15.0) in choices["band"] and (0.5, 8.0) in choices["band"]
    assert choices["bands"][0][-1] == (40, 50)
    assert ((0.5, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 15.0)) in choices["bands"]
    assert ((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12),
            (12, 20), (20, 50)) in choices["bands"]
    assert (1.2, 3.5) in choices["cadence_band"]
    assert space["estimator__extractor__tsfresh_fft_bands"] == choices["bands"]
    base = dict(motion_stats="full", periodicity="acf_harmonic_checked",
                spectral_stats="peak_fraction|peak_neighbourhood_fraction|"
                               "band_fractions|entropy|peakedness",
                quality="features")
    for key, values in choices.items():
        assert 1 <= len(values) <= 20, key
        for value in values:
            SignalDescriptorOptions(**{**base, key: value}).validate(100.0)
            SignalDescriptorOptions(**{**base, key: value}).validate(20.0)
    for per, cad, band in itertools.product(
            choices["periodicity"], choices["cadence_band"], choices["band"]):
        SignalDescriptorOptions(
            periodicity=per, cadence_band=cad, band=band,
            spectral_stats="band_fractions",
            bands=choices["bands"][0]).validate(100.0)


def test_novelty_static_and_time_domain_expansion():
    """Keith 2 Jan: static channels + time domain, all options available."""
    root, space = _novelty_space()
    pre = "estimator__extractor__"
    channels = space[pre + "static_channels"]
    assert len(channels) == 20 and len({str(c) for c in channels}) == 20
    assert None in channels
    sources = {"acc_mag", "lin_mag", "ang_speed", "thm_mean", "tof_mean"}
    for single in sources:
        assert single in channels
    assert any(c and set(c.split("|")) == sources for c in channels)
    for combo in channels:
        if combo is not None:
            assert set(combo.split("|")) <= sources
    # all STATIC_BACKENDS except 'none' (duplicate phenotype of None)
    assert space[pre + "static_backend"] == [
        None, "tsfel", "tsfresh", "catch22", "tsflex", "seglearn", "sktime"]
    assert space[pre + "static_clip"] == [None, 3.0, 5.0, 10.0, 20.0]
    assert space["estimator__static_top_k"] == [None, 16, 32, 64, 128, 256]
    domains = space[pre + "tsfel_domains"]
    assert len(domains) == 16 and domains[0] is None  # None + 15 subsets
    assert "statistical|temporal|spectral|fractal" in domains
    assert "fractal" in domains and "statistical" in domains
    assert space[pre + "tsfel_features"] == [
        None, "all", "compact", "kinematic", "spectral_rich",
        "fractal_complexity"]
    assert space[pre + "tsfresh_profile"] == ["minimal", "efficient"]
    # tsfresh fft bands already chopped to 50 (previous expansion)
    assert space[pre + "tsfresh_fft_bands"][0][-1] == (40, 50)
    assert len(space[pre + "tsfresh_fft_bands"]) == 10


def test_repair_tsfel_preset_domain():
    rng = np.random.default_rng(3)
    base = make_params(backend="tsfel")
    # spectral preset with statistical-only domains -> domain added
    params = dict(base, **{
        "estimator__extractor__tsfel_domains": "statistical",
        "estimator__extractor__tsfel_features": "spectral_rich"})
    repaired, repairs = repair_params(params, {}, rng, CONFIG)
    assert repaired["estimator__extractor__tsfel_domains"] == \
        "statistical|spectral"
    assert repairs
    # fractal preset with None domains (defaults stat/temp/spec) -> fractal added
    params = dict(base, **{
        "estimator__extractor__tsfel_domains": None,
        "estimator__extractor__tsfel_features": "fractal_complexity"})
    repaired, _ = repair_params(params, {}, rng, CONFIG)
    assert repaired["estimator__extractor__tsfel_domains"] == \
        "statistical|temporal|spectral|fractal"
    # default features with fractal-only domains -> features 'all'
    params = dict(base, **{
        "estimator__extractor__tsfel_domains": "fractal",
        "estimator__extractor__tsfel_features": None})
    repaired, _ = repair_params(params, {}, rng, CONFIG)
    assert repaired["estimator__extractor__tsfel_features"] == "all"
    # valid combo and non-tsfel backend untouched
    params = dict(base, **{
        "estimator__extractor__tsfel_domains": "spectral",
        "estimator__extractor__tsfel_features": "spectral_rich"})
    repaired, repairs = repair_params(params, {}, rng, CONFIG)
    assert repaired == params and repairs == []
    params = dict(make_params(backend="catch22"), **{
        "estimator__extractor__tsfel_domains": "statistical",
        "estimator__extractor__tsfel_features": "spectral_rich"})
    repaired, repairs = repair_params(params, {}, rng, CONFIG)
    assert repaired == params and repairs == []


def test_novelty_focal_gamma_expanded():
    """Keith 2 Jan: focal_gamma fixed 0.0 -> continuous 0-5, loss focal."""
    root, space = _novelty_space()
    assert space["estimator__loss_name"] == ["focal"]
    lower, upper = space["estimator__focal_gamma"]
    assert (lower, upper) == (0.0, 5.0)
    for gamma in (0.0, 1.0, 2.0, 3.0):
        assert lower <= gamma <= upper
    # mutation stays in bounds; repair clips out-of-range genes
    rng = np.random.default_rng(4)
    descriptor = {"estimator__focal_gamma": FakeFloat(lower, upper)}
    for _ in range(200):
        mutated = mutate_params(
            {"estimator__focal_gamma": 2.0}, descriptor, 1.0, rng, CONFIG)
        assert lower <= mutated["estimator__focal_gamma"] <= upper
    repaired, _ = repair_params(
        {"estimator__focal_gamma": 99.0}, descriptor, rng, CONFIG)
    assert repaired["estimator__focal_gamma"] == upper
    repaired, _ = repair_params(
        {"estimator__focal_gamma": -1.0}, descriptor, rng, CONFIG)
    assert repaired["estimator__focal_gamma"] == lower


def test_novelty_early_stopping_patience_ten():
    """Keith 2 Jan: novelty early-stopping patience 1 -> 10."""
    root, space = _novelty_space()
    assert space["estimator__early_stopping_patience"] == [10]
    assert space["estimator__epochs"] == [50]
    assert space["estimator__lr_factor"] == [0.2]  # Keith 2 Jan: 0.5 -> 0.2
