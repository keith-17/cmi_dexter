"""NEAT CPU experiment utilities: cached sequence features, vectorised
forward-only genome evaluation, novelty, history, plots and triple-fold
elite checking. Uses neat-python (import neat), networkx, seaborn, plotly.
"""
from __future__ import annotations

import copy
import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

try:
    import neat
    NEAT_AVAILABLE = True
except ImportError:
    neat = None
    NEAT_AVAILABLE = False
try:
    import networkx as nx
except ImportError:
    nx = None
try:
    import seaborn as sns
except ImportError:
    sns = None
try:
    import plotly.graph_objects as go
except ImportError:
    go = None

BACKGROUND = "#111827"
TEXT = "#e6edf3"
COLOURS = ["#38bdf8", "#facc15", "#22c55e", "#fb923c", "#f472b6", "#a78bfa",
           "#34d399", "#f87171", "#60a5fa", "#e879f9", "#fbbf24", "#4ade80"]

_FITNESS_X = None
_FITNESS_Y = None
_FITNESS_CLASSES = None
_NOVELTY_ARCHIVE: List[np.ndarray] = []
_NOVELTY_WEIGHT = 0.05


def competition_metric(y_true: np.ndarray, y_pred: np.ndarray, non_target_index: int) -> float:
    """0.5 binary F1 + 0.5 macro gesture F1 with non-target collapsed."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    binary_true = (y_true != non_target_index).astype(int)
    binary_pred = (y_pred != non_target_index).astype(int)
    binary_f1 = f1_score(binary_true, binary_pred, average="binary", zero_division=0)
    gesture_true = np.where(binary_true == 1, y_true, non_target_index)
    gesture_pred = np.where(binary_pred == 1, y_pred, non_target_index)
    gesture_f1 = f1_score(gesture_true, gesture_pred, average="macro", zero_division=0)
    return float(0.5 * binary_f1 + 0.5 * gesture_f1)


def extract_sequence_features(train_df: pd.DataFrame, max_features: int = 192) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """Aggregate each sequence into 128-256 cached features.

    IMU/thermopile channels get mean/std/min/max/first/last/slope/diff stats;
    each ToF sensor is summarised over its 64 pixels first. This is the
    cached elite-style feature table NEAT evolves on (forward only).
    """
    base_cols = [c for c in train_df.columns if c.startswith(("acc_", "rot_", "thm_"))]
    tof_cols = [c for c in train_df.columns if c.startswith("tof_")]
    frame = train_df[["sequence_id"] + base_cols].copy()
    for sensor in range(1, 6):
        cols = [c for c in tof_cols if c.startswith(f"tof_{sensor}_")]
        if cols:
            values = train_df[cols].to_numpy(dtype=np.float32)
            frame[f"tof{sensor}_pixel_mean"] = np.nanmean(values, axis=1)
            frame[f"tof{sensor}_pixel_std"] = np.nanstd(values, axis=1)
            frame[f"tof{sensor}_pixel_max"] = np.nanmax(values, axis=1)
            frame[f"tof{sensor}_missing"] = np.isnan(values).mean(axis=1)
    feature_cols = [c for c in frame.columns if c != "sequence_id"]
    grouped = frame.groupby("sequence_id", sort=False)[feature_cols]
    parts = [grouped.mean().add_suffix("_mean"), grouped.std().add_suffix("_std"),
             grouped.min().add_suffix("_min"), grouped.max().add_suffix("_max"),
             grouped.first().add_suffix("_first"), grouped.last().add_suffix("_last")]
    diffs = frame.groupby("sequence_id", sort=False)[feature_cols].diff()
    diffs["sequence_id"] = frame["sequence_id"].to_numpy()
    diff_grouped = diffs.groupby("sequence_id", sort=False)[feature_cols]
    parts.append(diff_grouped.mean().add_suffix("_diff_mean"))
    parts.append(diff_grouped.std().add_suffix("_diff_std"))
    features = pd.concat(parts, axis=1)
    features["sequence_length"] = grouped.size().astype(float)
    meta_cols = [c for c in ["sequence_id", "subject", "gesture", "is_target", "sequence_type"] if c in train_df.columns]
    meta = train_df[meta_cols].drop_duplicates("sequence_id").set_index("sequence_id")
    meta = meta.reindex(features.index).reset_index()
    matrix = features.to_numpy(dtype=np.float64)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    variances = np.var(matrix, axis=0)
    keep = np.argsort(-variances)[:int(max_features)]
    keep = np.sort(keep)
    names = [str(features.columns[i]) for i in keep]
    return matrix[:, keep], names, meta


def standardise_features(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.median(matrix, axis=0)
    q25, q75 = np.percentile(matrix, [25, 75], axis=0)
    scale = np.where((q75 - q25) > 1e-9, q75 - q25, 1.0)
    scaled = np.clip((matrix - median) / scale, -6.0, 6.0)
    return scaled.astype(np.float64), median, scale


def write_neat_config(path: str, num_inputs: int, num_outputs: int,
                      pop_size: int = 300, compatibility_threshold: float = 2.6) -> str:
    text = f"""[NEAT]
fitness_criterion     = max
fitness_threshold     = 0.95
pop_size              = {int(pop_size)}
reset_on_extinction   = True
no_fitness_termination = False

[DefaultGenome]
activation_default      = tanh
activation_mutate_rate  = 0.05
activation_options       = tanh sigmoid relu
aggregation_default      = sum
aggregation_mutate_rate  = 0.0
aggregation_options       = sum
bias_init_mean           = 0.0
bias_init_stdev          = 0.5
bias_max_value           = 10.0
bias_min_value           = -10.0
bias_mutate_power        = 0.3
bias_mutate_rate         = 0.3
bias_replace_rate        = 0.05
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob            = 0.15
conn_delete_prob         = 0.03
enabled_default          = True
enabled_mutate_rate      = 0.01
feed_forward             = True
initial_connection       = partial_direct 0.20
node_add_prob            = 0.08
node_delete_prob         = 0.02
num_hidden               = 0
num_inputs               = {int(num_inputs)}
num_outputs              = {int(num_outputs)}
response_init_mean       = 1.0
response_init_stdev      = 0.0
response_max_value       = 10.0
response_min_value       = -10.0
response_mutate_power    = 0.0
response_mutate_rate     = 0.0
response_replace_rate    = 0.0
weight_init_mean         = 0.0
weight_init_stdev        = 0.7
weight_max_value         = 8.0
weight_min_value         = -8.0
weight_mutate_power      = 0.35
weight_mutate_rate       = 0.45
weight_replace_rate      = 0.05

[DefaultSpeciesSet]
compatibility_threshold = {float(compatibility_threshold)}

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 40
species_elitism      = 2

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.40
min_species_size   = 2
"""
    Path(path).write_text(text)
    return str(path)


def _activate(name: str, values: np.ndarray) -> np.ndarray:
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))
    if name == "relu":
        return np.maximum(values, 0.0)
    if name == "identity":
        return values
    return np.tanh(values)


def genome_forward(genome: Any, config: Any, matrix: np.ndarray) -> np.ndarray:
    """Vectorised forward-only evaluation of one NEAT genome."""
    num_inputs = config.genome_config.num_inputs
    num_outputs = config.genome_config.num_outputs
    values: Dict[int, np.ndarray] = {}
    for index in range(num_inputs):
        values[-index - 1] = matrix[:, index]
    incoming: Dict[int, List[Tuple[int, float]]] = {}
    for connection in genome.connections.values():
        if connection.enabled:
            incoming.setdefault(connection.key[1], []).append((connection.key[0], float(connection.weight)))
    # Topological order over non-input nodes (feed_forward=True).
    remaining = [key for key in genome.nodes if key not in values]
    ordered: List[int] = []
    seen = set(values)
    while remaining:
        progressed = False
        for key in list(remaining):
            sources = [source for source, _ in incoming.get(key, [])]
            if all(source in seen or source not in genome.nodes for source in sources):
                ordered.append(key); seen.add(key); remaining.remove(key); progressed = True
        if not progressed:
            ordered.extend(remaining); break
    for key in ordered:
        node = genome.nodes[key]
        total = np.full(matrix.shape[0], float(node.bias), dtype=np.float64)
        for source, weight in incoming.get(key, []):
            if source in values:
                total = total + weight * values[source]
        values[key] = _activate(str(node.activation), total * float(node.response))
    outputs = np.column_stack([values.get(index, np.zeros(matrix.shape[0])) for index in range(num_outputs)])
    return outputs


def set_fitness_data(matrix: np.ndarray, labels: np.ndarray, classes: Sequence[str],
                     novelty_archive: Optional[Sequence[np.ndarray]] = None,
                     novelty_weight: float = 0.05) -> None:
    global _FITNESS_X, _FITNESS_Y, _FITNESS_CLASSES, _NOVELTY_ARCHIVE, _NOVELTY_WEIGHT
    _FITNESS_X = matrix; _FITNESS_Y = labels; _FITNESS_CLASSES = list(classes)
    _NOVELTY_ARCHIVE = [np.asarray(v, dtype=float) for v in (novelty_archive or [])]
    _NOVELTY_WEIGHT = float(novelty_weight)


def evaluate_genome(genome: Any, config: Any) -> float:
    """Fitness = competition metric + small novelty bonus (behaviour =
    predicted class distribution). Top-level for multiprocessing."""
    outputs = genome_forward(genome, config, _FITNESS_X)
    predicted = np.argmax(outputs, axis=1)
    non_target = _FITNESS_CLASSES.index("non_bfrb") if "non_bfrb" in _FITNESS_CLASSES else 0
    metric = competition_metric(_FITNESS_Y, predicted, non_target)
    behaviour = np.bincount(predicted, minlength=len(_FITNESS_CLASSES)).astype(float)
    behaviour = behaviour / max(1.0, behaviour.sum())
    genome.behaviour_ = behaviour
    genome.metric_ = metric
    if _NOVELTY_ARCHIVE:
        distances = [float(np.linalg.norm(behaviour - archived)) for archived in _NOVELTY_ARCHIVE]
        novelty = float(np.mean(sorted(distances)[:5]))
    else:
        novelty = float(np.linalg.norm(behaviour - np.full(len(behaviour), 1.0 / len(behaviour))))
    genome.novelty_ = novelty
    return float(metric + _NOVELTY_WEIGHT * novelty)


class NeatHistoryReporter(neat.reporting.BaseReporter if NEAT_AVAILABLE else object):
    """Records generation history, species, pedigree rows and top genomes."""

    def __init__(self, top_count: int = 20):
        self.history: List[Dict[str, Any]] = []
        self.pedigree_rows: List[Dict[str, Any]] = []
        self.top_genomes: Dict[int, Tuple[float, Any]] = {}
        self.top_count = int(top_count)
        self.generation = 0
        self.novelty_archive: List[np.ndarray] = []
        self.fitness_matrix = None
        self.fitness_labels = None
        self.classes: List[str] = []

    def start_generation(self, generation: int) -> None:
        self.generation = int(generation)

    def post_evaluate(self, config: Any, population: Any, species: Any, best_genome: Any) -> None:
        genomes = list(population.values())
        fitness = np.asarray([float(g.fitness or 0.0) for g in genomes], dtype=float)
        metrics = np.asarray([float(getattr(g, "metric_", g.fitness or 0.0)) for g in genomes], dtype=float)
        novelties = np.asarray([float(getattr(g, "novelty_", 0.0)) for g in genomes], dtype=float)
        nodes = np.asarray([len(g.nodes) for g in genomes], dtype=float)
        connections = np.asarray([sum(1 for c in g.connections.values() if c.enabled) for g in genomes], dtype=float)
        inputs_used = np.asarray([
            len({source for (source, _), connection in g.connections.items() if connection.enabled and source < 0})
            for g in genomes], dtype=float)
        species_of = {}
        for species_id, specie in species.species.items():
            for key in specie.members:
                species_of[key] = int(species_id)
        self.history.append({
            "generation": self.generation, "best_fitness": float(fitness.max()),
            "mean_fitness": float(fitness.mean()), "best_metric": float(metrics.max()),
            "mean_metric": float(metrics.mean()), "mean_novelty": float(novelties.mean()),
            "best_novelty": float(novelties.max()), "species": int(len(species.species)),
            "mean_nodes": float(nodes.mean()), "max_nodes": float(nodes.max()),
            "mean_connections": float(connections.mean()), "max_connections": float(connections.max()),
            "mean_inputs_used": float(inputs_used.mean()), "max_inputs_used": float(inputs_used.max()),
        })
        if self.generation % 10 == 0 or self.generation < 3:
            ordered = sorted(genomes, key=lambda g: (species_of.get(g.key, -1), -(g.fitness or 0.0)))
            for position, genome in enumerate(ordered):
                self.pedigree_rows.append({
                    "generation": self.generation, "position": position,
                    "genome_id": int(genome.key), "species": species_of.get(genome.key, -1),
                    "fitness": float(genome.fitness or 0.0), "nodes": len(genome.nodes),
                })
        if self.fitness_matrix is not None and self.classes:
            for genome in sorted(genomes, key=lambda g: -(g.fitness or 0.0))[:10]:
                predicted = np.argmax(genome_forward(genome, config, self.fitness_matrix), axis=1)
                behaviour = np.bincount(predicted, minlength=len(self.classes)).astype(float)
                behaviour = behaviour / max(1.0, behaviour.sum())
                if self.novelty_archive:
                    distances = [float(np.linalg.norm(behaviour - archived)) for archived in self.novelty_archive]
                    genome.novelty_ = float(np.mean(sorted(distances)[:5]))
                self.novelty_archive.append(behaviour)
            self.novelty_archive = self.novelty_archive[-200:]
            self.history[-1]["mean_novelty"] = float(np.mean([
                float(getattr(g, "novelty_", 0.0)) for g in sorted(genomes, key=lambda g: -(g.fitness or 0.0))[:10]]))
        # Fitness sharing: divide by sqrt(species size) to protect niches.
        species_sizes = {species_id: max(1, len(specie.members)) for species_id, specie in species.species.items()}
        for genome in genomes:
            genome.fitness = float(genome.fitness or 0.0) / math.sqrt(species_sizes.get(species_of.get(genome.key, -1), 1))
        for genome in sorted(genomes, key=lambda g: -(g.fitness or 0.0))[:5]:
            self.top_genomes[int(genome.key)] = (float(genome.fitness or 0.0), copy.deepcopy(genome))
            behaviour = getattr(genome, "behaviour_", None)
            if behaviour is not None:
                self.novelty_archive.append(np.asarray(behaviour, dtype=float))
        self.novelty_archive = self.novelty_archive[-200:]
        ranked = sorted(self.top_genomes.items(), key=lambda item: -item[1][0])[:self.top_count]
        self.top_genomes = dict(ranked)
        print(f"[NEAT gen {self.generation}] best_metric={metrics.max():.4f} "
              f"mean_metric={metrics.mean():.4f} species={len(species.species)} "
              f"mean_nodes={nodes.mean():.1f} mean_novelty={novelties.mean():.4f}", flush=True)


def triple_fold_top_genomes(top_genomes: Mapping[int, Tuple[float, Any]], config: Any,
                            matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                            classes: Sequence[str]) -> pd.DataFrame:
    """Evaluate top genomes on 3 subject-group folds (forward only)."""
    non_target = list(classes).index("non_bfrb") if "non_bfrb" in classes else 0
    splitter = GroupKFold(n_splits=3)
    folds = list(splitter.split(matrix, labels, groups))
    rows = []
    for genome_id, (fitness, genome) in top_genomes.items():
        scores = []
        for _, test_index in folds:
            predicted = np.argmax(genome_forward(genome, config, matrix[test_index]), axis=1)
            scores.append(competition_metric(labels[test_index], predicted, non_target))
        rows.append({"genome_id": int(genome_id), "evolution_fitness": float(fitness),
                     "fold1": scores[0], "fold2": scores[1], "fold3": scores[2],
                     "triple_fold_mean": float(np.mean(scores)),
                     "triple_fold_std": float(np.std(scores)),
                     "nodes": len(genome.nodes),
                     "connections": sum(1 for c in genome.connections.values() if c.enabled)})
    return pd.DataFrame(rows).sort_values("triple_fold_mean", ascending=False).reset_index(drop=True)


def _style(axis: Any, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_facecolor(BACKGROUND); axis.set_title(title, color=TEXT)
    axis.set_xlabel(xlabel, color=TEXT); axis.set_ylabel(ylabel, color=TEXT)
    axis.tick_params(colors=TEXT)
    for spine in axis.spines.values():
        spine.set_color(TEXT)
    axis.grid(alpha=0.25)


def plot_neat_history(history: Sequence[Mapping[str, Any]], pedigree_rows: Sequence[Mapping[str, Any]],
                      best_genome: Any, output_directory: str) -> Dict[str, Path]:
    directory = Path(output_directory); directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(history))
    paths: Dict[str, Path] = {}
    figure, axes = plt.subplots(2, 2, figsize=(15, 10)); figure.patch.set_facecolor(BACKGROUND)
    axes[0, 0].plot(frame["generation"], frame["best_metric"], color="#facc15", label="best")
    axes[0, 0].plot(frame["generation"], frame["mean_metric"], color="#38bdf8", label="mean")
    axes[0, 0].legend(); _style(axes[0, 0], "Best and mean metric", "Generation", "Competition metric")
    axes[0, 1].plot(frame["generation"], frame["species"], color="#22c55e")
    _style(axes[0, 1], "Species count", "Generation", "Species")
    axes[1, 0].plot(frame["generation"], frame["mean_nodes"], color="#fb923c", label="mean nodes")
    axes[1, 0].plot(frame["generation"], frame["mean_connections"], color="#f472b6", label="mean connections")
    if "mean_inputs_used" in frame:
        axes[1, 0].plot(frame["generation"], frame["mean_inputs_used"], color="#34d399", label="mean inputs used")
    axes[1, 0].legend(); _style(axes[1, 0], "Genome size", "Generation", "Count")
    axes[1, 1].plot(frame["generation"], frame["mean_novelty"], color="#a78bfa", label="mean novelty")
    axes[1, 1].plot(frame["generation"], frame["best_novelty"], color="#facc15", label="best novelty")
    axes[1, 1].legend(); _style(axes[1, 1], "Novelty", "Generation", "Behaviour distance")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        path = directory / f"neat_history.{suffix}"; figure.savefig(path, facecolor=BACKGROUND); paths[suffix] = path
    plt.close(figure)

    pedigree = pd.DataFrame(list(pedigree_rows))
    figure, axis = plt.subplots(figsize=(16, 10)); figure.patch.set_facecolor(BACKGROUND)
    if not pedigree.empty:
        if sns is not None:
            sns.scatterplot(data=pedigree, x="generation", y="position", hue="species",
                            size="fitness", palette="tab20", ax=axis, legend=False)
        else:
            axis.scatter(pedigree["generation"], pedigree["position"], c=pedigree["species"], cmap="tab20", s=8)
        # Exact genome-id persistence (elites) as pedigree links.
        for genome_id, rows in pedigree.groupby("genome_id"):
            if len(rows) > 1:
                axis.plot(rows["generation"], rows["position"], color=TEXT, alpha=0.25, linewidth=0.6)
    _style(axis, "NEAT pedigree (species colours, sampled generations)", "Generation", "Individual")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        path = directory / f"neat_pedigree.{suffix}"; figure.savefig(path, facecolor=BACKGROUND)
        paths[f"pedigree_{suffix}"] = path
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(14, 10)); figure.patch.set_facecolor(BACKGROUND)
    if nx is not None and best_genome is not None:
        graph = nx.DiGraph()
        for connection in best_genome.connections.values():
            if connection.enabled:
                graph.add_edge(connection.key[0], connection.key[1], weight=float(connection.weight))
        positions = nx.spring_layout(graph, seed=42)
        nx.draw_networkx_nodes(graph, positions, ax=axis, node_size=90, node_color="#38bdf8")
        nx.draw_networkx_edges(graph, positions, ax=axis, edge_color=TEXT, alpha=0.5, arrows=True)
        nx.draw_networkx_labels(graph, positions, ax=axis, font_size=6, font_color=TEXT)
        if go is not None:
            edge_x, edge_y = [], []
            for source, target in graph.edges():
                edge_x += [positions[source][0], positions[target][0], None]
                edge_y += [positions[source][1], positions[target][1], None]
            plotly_figure = go.Figure(data=[
                go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"color": "#94a3b8", "width": 0.6}),
                go.Scatter(x=[positions[n][0] for n in graph.nodes()],
                           y=[positions[n][1] for n in graph.nodes()], mode="markers+text",
                           text=[str(n) for n in graph.nodes()], marker={"size": 9, "color": "#38bdf8"}),
            ])
            plotly_figure.update_layout(title="Best NEAT genome", template="plotly_dark")
            html_path = directory / "neat_best_genome_interactive.html"
            plotly_figure.write_html(str(html_path)); paths["genome_html"] = html_path
    _style(axis, "Best NEAT genome", "", "")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        path = directory / f"neat_best_genome.{suffix}"; figure.savefig(path, facecolor=BACKGROUND)
        paths[f"genome_{suffix}"] = path
    plt.close(figure)
    return paths


def seed_layered_genome(genome: Any, config: Any, rng: np.random.Generator,
                        layers: Sequence[int] = (20, 20, 20)) -> Any:
    """Seed a genome as input -> 20 -> 20 -> 20 -> output, sparse links."""
    num_inputs = config.genome_config.num_inputs
    num_outputs = config.genome_config.num_outputs
    genome.connections.clear()
    layer_keys: List[List[int]] = []
    next_key = 1000
    for width in layers:
        keys = list(range(next_key, next_key + int(width)))
        next_key += int(width)
        layer_keys.append(keys)
        for key in keys:
            node = neat.genes.DefaultNodeGene(key)
            node.init_attributes(config.genome_config)
            node.bias = float(rng.normal(0, 0.2))
            node.activation = "tanh"
            genome.nodes[key] = node
    innovation = [1]

    def add_connection(source: int, target: int, probability: float, scale: float = 0.5) -> None:
        if rng.random() > probability or (source, target) in genome.connections:
            return
        connection = neat.genes.DefaultConnectionGene((source, target), int((source + 10000) * 20000 + (target + 10000)))
        innovation[0] += 1
        connection.init_attributes(config.genome_config)
        connection.weight = float(rng.normal(0, scale))
        connection.enabled = True
        if hasattr(connection, "innovation"):
            try:
                connection.innovation = int((source + 10000) * 20000 + (target + 10000))
            except Exception:
                pass
        genome.connections[(source, target)] = connection

    input_keys = [-index - 1 for index in range(num_inputs)]
    previous = input_keys
    for keys in layer_keys:
        for source in previous:
            for target in keys:
                add_connection(source, target, 0.30)
        previous = keys
    for source in previous:
        for target in range(num_outputs):
            add_connection(source, target, 0.60, scale=0.4)
    for source in input_keys:
        for target in range(num_outputs):
            add_connection(source, target, 0.05, scale=0.3)
    return genome


def seed_layered_population(population: Any, config: Any, seed: int = 42,
                            layers: Sequence[int] = (20, 20, 20)) -> Any:
    rng = np.random.default_rng(seed)
    for genome in population.population.values():
        seed_layered_genome(genome, config, rng, layers=layers)
    population.species.speciate(config, population.population, population.generation)
    return population


def inject_immigrants(population: Any, config: Any, fraction: float = 0.05,
                      seed: int = 123) -> int:
    """Replace worst genomes with fresh layered immigrants."""
    rng = np.random.default_rng(seed + int(population.generation))
    genomes = sorted(population.population.values(), key=lambda g: float(g.fitness or 0.0))
    count = max(1, int(len(genomes) * float(fraction)))
    for genome in genomes[:count]:
        immigrant = neat.DefaultGenome(genome.key)
        immigrant.configure_new(config.genome_config)
        seed_layered_genome(immigrant, config, rng)
        population.population[genome.key] = immigrant
    population.species.speciate(config, population.population, population.generation)
    return count


def polish_genome_gradient(genome: Any, config: Any, matrix: np.ndarray,
                           labels: np.ndarray, epochs: int = 250,
                           learning_rate: float = 0.01) -> Tuple[Any, Dict[str, float]]:
    """Hybrid gradient polish of connection weights and node biases (CPU)."""
    import torch
    polished = copy.deepcopy(genome)
    connections = [c for c in polished.connections.values() if c.enabled]
    weights = torch.nn.Parameter(torch.tensor([float(c.weight) for c in connections], dtype=torch.float32))
    node_keys = sorted(polished.nodes)
    biases = torch.nn.Parameter(torch.tensor([float(polished.nodes[k].bias) for k in node_keys], dtype=torch.float32))
    bias_index = {key: index for index, key in enumerate(node_keys)}
    data = torch.tensor(matrix, dtype=torch.float32)
    truth = torch.tensor(labels, dtype=torch.long)
    optimiser = torch.optim.Adam([weights, biases], lr=float(learning_rate))
    num_inputs = config.genome_config.num_inputs
    num_outputs = config.genome_config.num_outputs
    incoming: Dict[int, List[Tuple[int, int]]] = {}
    for index, connection in enumerate(connections):
        incoming.setdefault(connection.key[1], []).append((connection.key[0], index))
    ordered: List[int] = []
    seen = {-index - 1 for index in range(num_inputs)}
    remaining = [key for key in node_keys if key not in seen]
    while remaining:
        progressed = False
        for key in list(remaining):
            if all(source in seen or source not in polished.nodes for source, _ in incoming.get(key, [])):
                ordered.append(key); seen.add(key); remaining.remove(key); progressed = True
        if not progressed:
            ordered.extend(remaining); break
    first_loss = None
    for epoch in range(int(epochs)):
        values = {-index - 1: data[:, index] for index in range(num_inputs)}
        for key in ordered:
            total = biases[bias_index[key]].expand(data.shape[0])
            for source, index in incoming.get(key, []):
                if source in values:
                    total = total + weights[index] * values[source]
            activation = str(polished.nodes[key].activation)
            values[key] = torch.sigmoid(total) if activation == "sigmoid" else torch.relu(total) if activation == "relu" else torch.tanh(total)
        logits = torch.column_stack([values.get(index, torch.zeros(data.shape[0])) for index in range(num_outputs)])
        loss = torch.nn.functional.cross_entropy(logits, truth)
        if first_loss is None:
            first_loss = float(loss.detach())
        optimiser.zero_grad(); loss.backward(); optimiser.step()
    for connection, weight in zip(connections, weights.detach().numpy()):
        connection.weight = float(weight)
    for key, bias in zip(node_keys, biases.detach().numpy()):
        polished.nodes[key].bias = float(bias)
    return polished, {"first_loss": float(first_loss or 0.0), "final_loss": float(loss.detach())}


def extract_raw_window_features(train_df: pd.DataFrame, max_features: int = 128) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """Raw sequence window features: quarters, derivatives, FFT bands,
    rolling stats for acc/rotation/thm/tof-sensor channels."""
    base_cols = [c for c in train_df.columns if c.startswith(("acc_", "rot_", "thm_"))]
    frame = train_df[["sequence_id"] + base_cols].copy()
    tof_cols = [c for c in train_df.columns if c.startswith("tof_")]
    for sensor in range(1, 6):
        cols = [c for c in tof_cols if c.startswith(f"tof_{sensor}_")]
        if cols:
            values = train_df[cols].to_numpy(dtype=np.float32)
            frame[f"tof{sensor}_mean"] = np.nanmean(values, axis=1)
            frame[f"tof{sensor}_std"] = np.nanstd(values, axis=1)
    channels = [c for c in frame.columns if c != "sequence_id"]
    rows = []
    sequence_ids = []
    for sequence_id, group in frame.groupby("sequence_id", sort=False):
        values = np.nan_to_num(group[channels].to_numpy(dtype=np.float64), nan=0.0)
        features: List[float] = []
        quarters = np.array_split(values, 4, axis=0)
        for quarter in quarters:
            features.extend(np.mean(quarter, axis=0).tolist())
            features.extend(np.std(quarter, axis=0).tolist())
        diffs = np.diff(values, axis=0) if len(values) > 1 else np.zeros_like(values)
        features.extend(np.mean(np.abs(diffs), axis=0).tolist())
        features.extend(np.std(diffs, axis=0).tolist())
        spectrum = np.abs(np.fft.rfft(values - np.mean(values, axis=0), axis=0))
        bands = np.array_split(spectrum, 3, axis=0)
        for band in bands:
            features.extend(np.mean(band, axis=0).tolist())
        rolling = pd.DataFrame(values).rolling(10, min_periods=1).std().fillna(0).to_numpy()
        features.extend(np.mean(rolling, axis=0).tolist())
        features.extend(np.max(rolling, axis=0).tolist())
        rows.append(features); sequence_ids.append(sequence_id)
    matrix = np.asarray(rows, dtype=np.float64)
    names = [f"raw_window_{index}" for index in range(matrix.shape[1])]
    variances = np.var(matrix, axis=0)
    keep = np.sort(np.argsort(-variances)[:int(max_features)])
    meta_cols = [c for c in ["sequence_id", "subject", "gesture", "is_target", "sequence_type"] if c in train_df.columns]
    meta = train_df[meta_cols].drop_duplicates("sequence_id").set_index("sequence_id")
    meta = meta.reindex(sequence_ids).reset_index()
    return matrix[:, keep], [names[i] for i in keep], meta
