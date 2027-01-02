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
    assert space["estimator__branch_filters"].startswith("EInt(50, 800)")
    assert space["estimator__branch_units"].startswith("EInt(50, 800)")
    assert space["estimator__fusion_units"].startswith("EInt(50, 600)")
    assert space["estimator__dense_units"].startswith("EInt(10, 600)")
    assert space["estimator__static_units"].startswith("EInt(16, 128)")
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
