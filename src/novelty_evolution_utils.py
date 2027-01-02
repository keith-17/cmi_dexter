"""Novelty-blended evolution layer for ``MultiBranchGASearchCV``.

Pure selection/operator helpers: no estimator, cache or evaluation code, and
no import of ``utils``/``base_utils`` (gene descriptors are duck-typed:
``choices`` for categorical, ``lower``/``upper``/``distribution`` for numeric),
so this module is unit-testable without torch/DEAP/pymoo and cannot create an
import cycle. NSGA-II ranks themselves stay in ``utils.nsga2_ranks``
(pymoo ``NonDominatedSorting`` with fallback); this module only consumes them
as a secondary key. Novelty distances use ``scipy.spatial.distance.cdist``
and ranks use ``scipy.stats.rankdata`` rather than hand-rolled loops.

Selection semantics (Keith, novelty run pop40/gen10):
  * blended = fitness_weight * adjusted_fitness_percentile
              + novelty_weight * novelty_percentile   (0 = best, lower wins)
  * weights 0.8/0.2 for parent generations 0-4, 0.9/0.1 from generation 5
  * fitness percentile is worsened by a mild species-sharing penalty
  * NSGA-II rank (score up, time down, fold-variance down) is the secondary
    key, raw fitness the tertiary key
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

ARCHITECTURE_KEYS = ("estimator__arch", "arch")
EXTRACTOR_FAMILY_KEYS = (
    "estimator__extractor__static_backend",
    "extractor__static_backend",
)
AUXILIARY_KEYS = (
    "estimator__use_auxiliary_heads",
    "use_auxiliary_heads",
    "estimator__use_gesture_auxiliary_head",
    "estimator__use_orientation_auxiliary_head",
    "estimator__use_phase_auxiliary_head",
)
SPECTROGRAM_KEYS = ("estimator__use_spectrogram_branch", "use_spectrogram_branch")
SIZE_UNIT_KEYS = (
    "estimator__branch_units",
    "estimator__fusion_units",
    "estimator__dense_units",
    "estimator__static_units",
    "estimator__branch_filters",
    "branch_units",
    "fusion_units",
    "dense_units",
    "static_units",
    "branch_filters",
)
BRANCH_UNITS_KEYS = ("estimator__branch_units", "branch_units")
BATCH_SIZE_KEYS = ("estimator__batch_size", "batch_size")
LEARNING_RATE_KEYS = ("estimator__learning_rate", "learning_rate")


@dataclass(frozen=True)
class NoveltyEvolutionConfig:
    """All novelty/operator constants in one place (no magic numbers below)."""

    novelty_neighbours: int = 15
    early_fitness_weight: float = 0.8
    early_novelty_weight: float = 0.2
    late_fitness_weight: float = 0.9
    late_novelty_weight: float = 0.1
    late_weight_start_generation: int = 5
    tournament_size: int = 3
    elite_count: int = 3
    island_count: int = 3
    migration_interval_generations: int = 2
    base_mutation_rate: float = 0.15
    mutation_rate_minimum: float = 0.05
    mutation_rate_maximum: float = 0.30
    mutation_rate_adaptation_sigma: float = 0.2
    continuous_mutation_sigma_fraction: float = 0.15
    sharing_penalty_per_species_doubling: float = 0.05
    repair_branch_units_threshold: float = 600.0
    repair_batch_size_threshold: float = 32.0
    repair_learning_rate_cap: float = 1e-4


@dataclass(frozen=True)
class SelectionScores:
    """Per-individual selection components for one parent generation."""

    fitness_percentile: np.ndarray
    novelty_percentile: np.ndarray
    sharing_penalty: np.ndarray
    blended_score: np.ndarray
    ranked_indices: List[int]


def blend_weights(
    parent_generation: int,
    config: NoveltyEvolutionConfig,
) -> Tuple[float, float]:
    """Return (fitness_weight, novelty_weight) for selecting from a generation."""
    if int(parent_generation) >= config.late_weight_start_generation:
        return config.late_fitness_weight, config.late_novelty_weight
    return config.early_fitness_weight, config.early_novelty_weight


def _first_present_value(
    params: Mapping[str, Any],
    candidate_keys: Sequence[str],
    default: Any = None,
) -> Any:
    for key in candidate_keys:
        if key in params:
            return params[key]
    return default


def _first_present_key(
    params: Mapping[str, Any],
    candidate_keys: Sequence[str],
) -> Optional[str]:
    for key in candidate_keys:
        if key in params:
            return key
    return None


def architecture_name(params: Mapping[str, Any]) -> str:
    """Architecture gene, mirroring ``utils.architecture_name_from_params``."""
    return str(_first_present_value(params, ARCHITECTURE_KEYS, "unknown"))


def extractor_family_name(params: Mapping[str, Any]) -> str:
    """Extractor family gene (static backend: tsfel/tsfresh/catch22/.../none)."""
    return str(_first_present_value(params, EXTRACTOR_FAMILY_KEYS, "unknown"))


def species_key(params: Mapping[str, Any]) -> Tuple[str, str]:
    """Species = architecture + extractor family."""
    return architecture_name(params), extractor_family_name(params)


def auxiliary_heads_enabled(params: Mapping[str, Any]) -> bool:
    """True if any auxiliary-head switch gene is on."""
    for key in AUXILIARY_KEYS:
        if bool(params.get(key, False)):
            return True
    return False


def spectrogram_enabled(params: Mapping[str, Any]) -> bool:
    """True if the spectrogram branch switch gene is on."""
    return bool(_first_present_value(params, SPECTROGRAM_KEYS, False))


def size_proxy(params: Mapping[str, Any]) -> float:
    """Log-scale model-size proxy from the wide unit genes that are present."""
    total = 0.0
    seen_suffixes = set()
    for key in SIZE_UNIT_KEYS:
        suffix = key.rsplit("__", 1)[-1]
        if key in params and suffix not in seen_suffixes:
            seen_suffixes.add(suffix)
            total += math.log1p(max(0.0, float(params[key])))
    return total


def descriptor_categories(
    space: Optional[Mapping[str, Any]],
    population: Sequence[Mapping[str, Any]],
    archive: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Fixed architecture/extractor category lists for one-hot descriptors.

    Prefer the search-space choices (stable even if pruning later narrows the
    space); fall back to the sorted observed values.
    """
    architectures = _space_choices(space, ARCHITECTURE_KEYS)
    extractor_families = _space_choices(space, EXTRACTOR_FAMILY_KEYS)
    everyone = list(population) + list(archive)
    if not architectures:
        architectures = sorted({architecture_name(params) for params in everyone})
    if not extractor_families:
        extractor_families = sorted(
            {extractor_family_name(params) for params in everyone}
        )
    return architectures, extractor_families


def _space_choices(
    space: Optional[Mapping[str, Any]],
    candidate_keys: Sequence[str],
) -> List[str]:
    if not space:
        return []
    for key in candidate_keys:
        descriptor = space.get(key)
        choices = getattr(descriptor, "choices", None)
        if choices:
            return [str(choice) for choice in choices]
    return []


def _one_hot_block(value: str, categories: Sequence[str]) -> np.ndarray:
    """One-hot block scaled so a category change has distance exactly 1."""
    block = np.zeros(len(categories), dtype=float)
    if value in categories:
        block[list(categories).index(value)] = 1.0 / math.sqrt(2.0)
    return block


def behaviour_descriptor(
    params: Mapping[str, Any],
    architectures: Sequence[str],
    extractor_families: Sequence[str],
    size_tercile: int,
) -> np.ndarray:
    """Behaviour descriptor: architecture, extractor, aux, spectrogram, size."""
    def _mode_count(*keys):
        for key in keys:
            if key in params:
                value = params[key]
                if value is None:
                    return 0.0
                return float(len([t for t in str(value).split("|") if t.strip()]))
        return 0.0
    # Sensor-combination genes (Keith 2 Jan): presence + breadth per sensor,
    # so None / raw / all-together are distinct novelty positions.
    sensor_block = np.array([
        1.0 if _mode_count("estimator__extractor__acc_modes", "extractor__acc_modes") else 0.0,
        _mode_count("estimator__extractor__acc_modes", "extractor__acc_modes") / 9.0,
        1.0 if _mode_count("estimator__extractor__rotation_modes", "extractor__rotation_modes") else 0.0,
        _mode_count("estimator__extractor__rotation_modes", "extractor__rotation_modes") / 9.0,
        1.0 if _mode_count("estimator__extractor__tof_modes", "extractor__tof_modes") else 0.0,
        _mode_count("estimator__extractor__tof_modes", "extractor__tof_modes") / 5.0,
        1.0 if _mode_count("estimator__extractor__thm_modes", "extractor__thm_modes") else 0.0,
        _mode_count("estimator__extractor__thm_modes", "extractor__thm_modes") / 7.0,
    ])
    blocks = [
        _one_hot_block(architecture_name(params), architectures),
        _one_hot_block(extractor_family_name(params), extractor_families),
        np.array([1.0 if auxiliary_heads_enabled(params) else 0.0]),
        np.array([1.0 if spectrogram_enabled(params) else 0.0]),
        _one_hot_block(str(int(size_tercile)), ["0", "1", "2"]),
        sensor_block,
    ]
    return np.concatenate(blocks)


def _size_terciles(
    population: Sequence[Mapping[str, Any]],
    archive: Sequence[Mapping[str, Any]],
) -> Tuple[List[int], List[int]]:
    """Size tercile (0/1/2) per individual, edges from population + archive."""
    population_sizes = np.array([size_proxy(params) for params in population])
    archive_sizes = np.array([size_proxy(params) for params in archive])
    combined = np.concatenate([population_sizes, archive_sizes])
    if combined.size == 0 or float(np.max(combined)) <= float(np.min(combined)):
        return [1] * len(population), [1] * len(archive)
    edges = np.quantile(combined, [1.0 / 3.0, 2.0 / 3.0])
    population_terciles = np.digitize(population_sizes, edges).tolist()
    archive_terciles = np.digitize(archive_sizes, edges).tolist()
    return population_terciles, archive_terciles


def _descriptor_matrix(
    individuals: Sequence[Mapping[str, Any]],
    terciles: Sequence[int],
    architectures: Sequence[str],
    extractor_families: Sequence[str],
) -> np.ndarray:
    rows = [
        behaviour_descriptor(params, architectures, extractor_families, tercile)
        for params, tercile in zip(individuals, terciles)
    ]
    if not rows:
        width = len(architectures) + len(extractor_families) + 13  # aux+spectrogram+size(3)+sensor(8)
        return np.zeros((0, width), dtype=float)
    return np.vstack(rows)


def _deduplicated_archive(
    archive: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Archive with exact-duplicate parameter sets removed (elite re-records)."""
    seen_keys = set()
    unique: List[Mapping[str, Any]] = []
    for params in archive:
        key = json.dumps(dict(params), sort_keys=True, default=str)
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(params)
    return unique


def novelty_scores(
    population: Sequence[Mapping[str, Any]],
    archive: Sequence[Mapping[str, Any]],
    config: NoveltyEvolutionConfig,
    space: Optional[Mapping[str, Any]] = None,
) -> np.ndarray:
    """Mean descriptor distance to the k nearest in archive + population.

    The reference set is the deduplicated archive (every candidate evaluated
    so far) plus the current population; each individual's own row is
    excluded by index, so exact duplicates still count as distance-0
    neighbours. Prediction-correlation novelty is deliberately absent: the
    GA evaluation path stores fold scores/times only, no predictions, so it
    is not cheap to add here.
    """
    if not population:
        return np.zeros(0, dtype=float)
    unique_archive = _deduplicated_archive(archive)
    architectures, extractor_families = descriptor_categories(
        space, population, unique_archive
    )
    population_terciles, archive_terciles = _size_terciles(
        population, unique_archive
    )
    population_matrix = _descriptor_matrix(
        population, population_terciles, architectures, extractor_families
    )
    archive_matrix = _descriptor_matrix(
        unique_archive, archive_terciles, architectures, extractor_families
    )
    reference_matrix = np.vstack([archive_matrix, population_matrix])
    distances = cdist(population_matrix, reference_matrix)
    archive_count = len(unique_archive)
    for index in range(len(population)):
        distances[index, archive_count + index] = np.inf
    neighbour_count = min(
        int(config.novelty_neighbours), reference_matrix.shape[0] - 1
    )
    if neighbour_count < 1:
        return np.zeros(len(population), dtype=float)
    nearest = np.partition(distances, neighbour_count - 1, axis=1)[
        :, :neighbour_count
    ]
    return np.mean(nearest, axis=1)


def rank_percentiles(values: Sequence[float], maximise: bool) -> np.ndarray:
    """Rank percentiles in [0, 1] with 0 = best; average ranks for ties."""
    numeric = np.asarray(values, dtype=float)
    if numeric.size == 0:
        return numeric
    if numeric.size == 1:
        return np.zeros(1, dtype=float)
    signed = -numeric if maximise else numeric
    ranks = rankdata(signed, method="average")
    return (ranks - 1.0) / float(numeric.size - 1)


def sharing_penalties(
    population: Sequence[Mapping[str, Any]],
    config: NoveltyEvolutionConfig,
) -> np.ndarray:
    """Fitness-sharing penalty: percentile points per species-size doubling."""
    species_counts: Dict[Tuple[str, str], int] = {}
    for params in population:
        key = species_key(params)
        species_counts[key] = species_counts.get(key, 0) + 1
    penalties = [
        config.sharing_penalty_per_species_doubling
        * math.log2(species_counts[species_key(params)])
        for params in population
    ]
    return np.asarray(penalties, dtype=float)


def selection_scores(
    population: Sequence[Mapping[str, Any]],
    fitness: Sequence[float],
    novelty: Sequence[float],
    nsga2_ranks: Sequence[int],
    parent_generation: int,
    config: NoveltyEvolutionConfig,
) -> SelectionScores:
    """Blended rank scores and the resulting best-first index order.

    Order key: (blended score, NSGA-II rank, -fitness). NSGA-II is strictly
    secondary, so it only separates near-identical blended scores.
    """
    fitness_weight, novelty_weight = blend_weights(parent_generation, config)
    fitness_percentile = rank_percentiles(fitness, maximise=True)
    novelty_percentile = rank_percentiles(novelty, maximise=True)
    penalties = sharing_penalties(population, config)
    adjusted_fitness = np.clip(fitness_percentile + penalties, 0.0, 1.0)
    blended = fitness_weight * adjusted_fitness + novelty_weight * novelty_percentile
    order_keys = [
        (float(blended[index]), int(nsga2_ranks[index]), -float(fitness[index]), index)
        for index in range(len(population))
    ]
    ranked_indices = [key[3] for key in sorted(order_keys)]
    return SelectionScores(
        fitness_percentile=fitness_percentile,
        novelty_percentile=novelty_percentile,
        sharing_penalty=penalties,
        blended_score=blended,
        ranked_indices=ranked_indices,
    )


def tournament_winner(
    pool_indices: Sequence[int],
    scores: SelectionScores,
    fitness: Sequence[float],
    nsga2_ranks: Sequence[int],
    rng: np.random.Generator,
    config: NoveltyEvolutionConfig,
) -> int:
    """Tournament (size from config, default 3) on the blended selection key."""
    pool = list(pool_indices)
    if not pool:
        raise ValueError("tournament_winner requires a non-empty pool")
    tournament_size = min(len(pool), max(1, int(config.tournament_size)))
    contestants = rng.choice(pool, size=tournament_size, replace=False)
    winner = int(contestants[0])
    winner_key = _selection_key(winner, scores, fitness, nsga2_ranks)
    for contestant in contestants[1:]:
        candidate_key = _selection_key(
            int(contestant), scores, fitness, nsga2_ranks
        )
        if candidate_key < winner_key:
            winner = int(contestant)
            winner_key = candidate_key
    return winner


def _selection_key(
    index: int,
    scores: SelectionScores,
    fitness: Sequence[float],
    nsga2_ranks: Sequence[int],
) -> Tuple[float, int, float]:
    return (
        float(scores.blended_score[index]),
        int(nsga2_ranks[index]),
        -float(fitness[index]),
    )


def assign_islands(
    population: Sequence[Mapping[str, Any]],
    config: NoveltyEvolutionConfig,
) -> List[int]:
    """Persistent island ids, species-stratified round-robin assignment."""
    island_count = max(1, int(config.island_count))
    species_ordered = sorted(
        (species_key(params), index) for index, params in enumerate(population)
    )
    island_ids = [0] * len(population)
    for position, (_species, index) in enumerate(species_ordered):
        island_ids[index] = position % island_count
    return island_ids


def island_pool(island_ids: Sequence[int], island_id: int) -> List[int]:
    """Population indices belonging to one island."""
    return [
        index for index, owner in enumerate(island_ids) if int(owner) == int(island_id)
    ]


def same_species_pool(
    population: Sequence[Mapping[str, Any]],
    island_ids: Sequence[int],
    parent_index: int,
) -> List[int]:
    """Same-island, same-species indices (preferred second-parent pool)."""
    parent_species = species_key(population[parent_index])
    parent_island = int(island_ids[parent_index])
    return [
        index
        for index, params in enumerate(population)
        if int(island_ids[index]) == parent_island
        and species_key(params) == parent_species
    ]


def elite_indices(
    scores: SelectionScores,
    island_ids: Sequence[int],
    config: NoveltyEvolutionConfig,
) -> List[int]:
    """Elites copied unchanged: best per island when counts match, else global."""
    island_count = max(1, int(config.island_count))
    if int(config.elite_count) == island_count and island_ids:
        elites: List[int] = []
        for island_id in range(island_count):
            for index in scores.ranked_indices:
                if int(island_ids[index]) == island_id:
                    elites.append(index)
                    break
        return elites
    return scores.ranked_indices[: max(0, int(config.elite_count))]


def migration_plan(
    scores: SelectionScores,
    island_ids: Sequence[int],
    child_generation: int,
    config: NoveltyEvolutionConfig,
) -> List[Dict[str, int]]:
    """Ring migration: each island's best moves to the next island.

    Returns one entry per island on migration generations (every
    ``migration_interval_generations`` child generations), else empty. The
    caller copies the migrant into a child slot of the target island,
    replacing a generated child, and records ``migrated_from_island``.
    """
    interval = max(1, int(config.migration_interval_generations))
    island_count = max(1, int(config.island_count))
    if island_count < 2 or int(child_generation) % interval != 0:
        return []
    plan: List[Dict[str, int]] = []
    for island_id in range(island_count):
        for index in scores.ranked_indices:
            if int(island_ids[index]) == island_id:
                plan.append(
                    {
                        "source_index": int(index),
                        "from_island": int(island_id),
                        "to_island": int((island_id + 1) % island_count),
                    }
                )
                break
    return plan


def uniform_crossover(
    parent_one: Mapping[str, Any],
    parent_two: Mapping[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Uniform per-gene crossover over the union of parent genes."""
    child: Dict[str, Any] = {}
    for key in list(parent_one.keys()) + [
        key for key in parent_two.keys() if key not in parent_one
    ]:
        if key in parent_one and key in parent_two:
            child[key] = parent_one[key] if rng.random() < 0.5 else parent_two[key]
        elif key in parent_one:
            child[key] = parent_one[key]
        else:
            child[key] = parent_two[key]
    return child


def _mutate_categorical(
    value: Any,
    choices: Sequence[Any],
    rng: np.random.Generator,
) -> Any:
    """Resample a categorical gene to a different choice."""
    others = [choice for choice in choices if choice != value]
    if not others:
        return value
    return others[int(rng.integers(0, len(others)))]


def _mutate_numeric(
    value: Any,
    descriptor: Any,
    rng: np.random.Generator,
    sigma_fraction: float,
) -> Any:
    """Gaussian mutation, sigma = fraction of range (log range if log-uniform)."""
    lower = float(descriptor.lower)
    upper = float(descriptor.upper)
    if upper <= lower:
        return value
    distribution = str(getattr(descriptor, "distribution", "uniform")).lower()
    if distribution in {"log-uniform", "log_uniform", "log"} and lower > 0:
        log_lower, log_upper = math.log(lower), math.log(upper)
        current = math.log(min(max(float(value), lower), upper))
        step = rng.normal(0.0, sigma_fraction * (log_upper - log_lower))
        return float(math.exp(min(max(current + step, log_lower), log_upper)))
    step = rng.normal(0.0, sigma_fraction * (upper - lower))
    mutated = min(max(float(value) + step, lower), upper)
    if isinstance(descriptor.lower, int) and not isinstance(descriptor.lower, bool):
        return int(round(mutated))
    return float(mutated)


def mutate_params(
    params: Mapping[str, Any],
    space: Mapping[str, Any],
    mutation_rate: float,
    rng: np.random.Generator,
    config: NoveltyEvolutionConfig,
) -> Dict[str, Any]:
    """Per-gene mutation at the individual's (self-adaptive) mutation rate."""
    sigma_fraction = min(
        max(float(config.continuous_mutation_sigma_fraction), 0.10), 0.20
    )
    mutated = dict(params)
    for key, descriptor in space.items():
        if key not in mutated or rng.random() >= float(mutation_rate):
            continue
        choices = getattr(descriptor, "choices", None)
        if choices is not None:
            mutated[key] = _mutate_categorical(mutated[key], choices, rng)
        elif hasattr(descriptor, "lower") and hasattr(descriptor, "upper"):
            mutated[key] = _mutate_numeric(
                mutated[key], descriptor, rng, sigma_fraction
            )
    return mutated


def adapt_mutation_rate(
    mutation_rate: float,
    rng: np.random.Generator,
    config: NoveltyEvolutionConfig,
) -> float:
    """Self-adaptive mutation-rate gene: lognormal step, clipped to bounds."""
    step = rng.normal(0.0, float(config.mutation_rate_adaptation_sigma))
    adapted = float(mutation_rate) * math.exp(float(step))
    return min(
        max(adapted, float(config.mutation_rate_minimum)),
        float(config.mutation_rate_maximum),
    )


def inherit_mutation_rate(
    parent_one_rate: float,
    parent_two_rate: float,
    rng: np.random.Generator,
    config: NoveltyEvolutionConfig,
) -> float:
    """Child mutation-rate gene: geometric mean of parents, then adapted."""
    parent_product = max(float(parent_one_rate), 1e-9) * max(
        float(parent_two_rate), 1e-9
    )
    geometric_mean = math.sqrt(parent_product)
    return adapt_mutation_rate(geometric_mean, rng, config)


def repair_params(
    params: Mapping[str, Any],
    space: Mapping[str, Any],
    rng: np.random.Generator,
    config: NoveltyEvolutionConfig,
) -> Tuple[Dict[str, Any], List[str]]:
    """Repair invalid genes; returns (repaired params, repair descriptions).

    Clips numeric genes to descriptor bounds, resamples categorical genes
    outside their choices, and clips the learning rate when a wide branch
    (branch_units above threshold) meets a small batch (below threshold).
    """
    repaired = dict(params)
    repairs: List[str] = []
    for key, descriptor in space.items():
        if key not in repaired:
            continue
        choices = getattr(descriptor, "choices", None)
        if choices is not None and repaired[key] not in choices:
            repaired[key] = _mutate_categorical(repaired[key], choices, rng)
            repairs.append(f"{key}: resampled invalid categorical value")
        elif hasattr(descriptor, "lower") and hasattr(descriptor, "upper"):
            clipped = min(
                max(float(repaired[key]), float(descriptor.lower)),
                float(descriptor.upper),
            )
            if clipped != float(repaired[key]):
                repaired[key] = (
                    int(round(clipped))
                    if isinstance(descriptor.lower, int)
                    else float(clipped)
                )
                repairs.append(f"{key}: clipped to descriptor bounds")
    repairs.extend(_repair_learning_rate(repaired, config))
    repairs.extend(_repair_tsfel_preset_domain(repaired))
    return repaired, repairs


# TSFEL feature preset -> a domain containing at least one of its features
# (src/base_utils.py TSFEL_PRESETS / TSFEL_DEFAULT_FEATURES). A preset with
# no feature in the chosen domains makes build_tsfel_config raise, so the
# repair adds the preset's domain instead of invalidating the candidate.
_TSFEL_PRESET_DOMAIN = {
    "compact": "statistical",
    "kinematic": "statistical",
    "spectral_rich": "spectral",
    "fractal_complexity": "fractal",
}
_TSFEL_DOMAIN_ORDER = ("statistical", "temporal", "spectral", "fractal")


def _repair_tsfel_preset_domain(repaired: Dict[str, Any]) -> List[str]:
    prefix = "estimator__extractor__"
    if repaired.get(f"{prefix}static_backend") != "tsfel":
        return []
    features = repaired.get(f"{prefix}tsfel_features")
    domains_value = repaired.get(f"{prefix}tsfel_domains")
    # build_tsfel_config: None/empty domains default to these three.
    domains = (
        {part.strip() for part in str(domains_value).split("|") if part.strip()}
        if domains_value
        else {"statistical", "temporal", "spectral"}
    )
    if features is None:
        # Default 16 features live in statistical/temporal/spectral; a
        # fractal-only domain set would match none of them.
        if domains <= {"fractal"}:
            repaired[f"{prefix}tsfel_features"] = "all"
            return [f"{prefix}tsfel_features: None -> 'all' "
                    "(default features absent from fractal-only domains)"]
        return []
    required = _TSFEL_PRESET_DOMAIN.get(str(features))
    if required is None or required in domains:
        return []
    domains.add(required)
    new_value = "|".join(d for d in _TSFEL_DOMAIN_ORDER if d in domains)
    repaired[f"{prefix}tsfel_domains"] = new_value
    return [f"{prefix}tsfel_domains: {domains_value!r} -> {new_value!r} "
            f"(preset {features!r} needs {required} domain)"]


def _repair_learning_rate(
    repaired: Dict[str, Any],
    config: NoveltyEvolutionConfig,
) -> List[str]:
    branch_units = _first_present_value(repaired, BRANCH_UNITS_KEYS)
    batch_size = _first_present_value(repaired, BATCH_SIZE_KEYS)
    learning_rate_key = _first_present_key(repaired, LEARNING_RATE_KEYS)
    if branch_units is None or batch_size is None or learning_rate_key is None:
        return []
    wide_branch = float(branch_units) > config.repair_branch_units_threshold
    small_batch = float(batch_size) < config.repair_batch_size_threshold
    if not (wide_branch and small_batch):
        return []
    current_rate = float(repaired[learning_rate_key])
    if current_rate <= config.repair_learning_rate_cap:
        return []
    repaired[learning_rate_key] = float(config.repair_learning_rate_cap)
    return [
        f"{learning_rate_key}: clipped {current_rate} to "
        f"{config.repair_learning_rate_cap} (branch_units>{config.repair_branch_units_threshold:g} "
        f"and batch_size<{config.repair_batch_size_threshold:g})"
    ]


def candidate_id(generation: int, position: int) -> str:
    """Stable candidate identity, e.g. ``g03p17`` (generation, 1-based slot)."""
    return f"g{int(generation):02d}p{int(position):02d}"


def child_metadata(
    generation: int,
    position: int,
    parent_ids: Sequence[str],
    island_id: int,
    species: Tuple[str, str],
    mutation_rate: float,
    repairs: Sequence[str],
    migrated_from_island: Optional[int] = None,
) -> Dict[str, Any]:
    """JSON-serialisable sidecar metadata carried beside each individual.

    Kept out of the parameter dict so candidate validation, cache keys and
    ``set_params`` never see it; merged into ``candidate_metadata`` at record
    time so parent IDs reach ``cv_results_`` and the pedigree plots.
    """
    return {
        "candidate_id": candidate_id(generation, position),
        "parent_ids": [str(parent_id) for parent_id in parent_ids],
        "island_id": int(island_id),
        "species_architecture": species[0],
        "species_extractor_family": species[1],
        "mutation_rate": float(mutation_rate),
        "repairs": [str(repair) for repair in repairs],
        "migrated_from_island": migrated_from_island,
    }
