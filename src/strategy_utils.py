"""CPU strategy experiments on cached sequence features.

CMA-ES (cma library), MAP-Elites archive, Genetic Programming (DEAP GP),
OpenAI-ES antithetic perturbations. Forward-only linear-head evaluation on
PCA-compressed cached acc/rotation/thm/tof sequence features. Trial only:
no submission is built from these kernels.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from neat_utils import competition_metric

try:
    import cma
except ImportError:
    cma = None
try:
    from deap import base, creator, gp, tools
except ImportError:
    base = creator = gp = tools = None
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
_X = None
_Y = None
_CLASSES: List[str] = []
_PCA_DIM = 32


def prepare_pca(scaled_features: np.ndarray, components: int = 32) -> Tuple[np.ndarray, PCA]:
    pca = PCA(n_components=int(components), random_state=42)
    return pca.fit_transform(scaled_features).astype(np.float64), pca


def set_eval_data(matrix: np.ndarray, labels: np.ndarray, classes: Sequence[str]) -> None:
    global _X, _Y, _CLASSES, _PCA_DIM
    _X = matrix; _Y = labels; _CLASSES = list(classes); _PCA_DIM = int(matrix.shape[1])


def evaluate_weight_vector(vector: np.ndarray, matrix: Optional[np.ndarray] = None,
                           labels: Optional[np.ndarray] = None) -> float:
    data = _X if matrix is None else matrix
    truth = _Y if labels is None else labels
    weights = np.asarray(vector, dtype=np.float64).reshape(data.shape[1], len(_CLASSES))
    predicted = np.argmax(data @ weights, axis=1)
    non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
    return competition_metric(truth, predicted, non_target)


def _evaluate_one(vector: np.ndarray) -> float:
    return evaluate_weight_vector(vector)


def evaluate_batch(vectors: Sequence[np.ndarray], pool: Optional[Any] = None) -> np.ndarray:
    if pool is not None:
        return np.asarray(pool.map(_evaluate_one, [np.asarray(v) for v in vectors]), dtype=float)
    return np.asarray([_evaluate_one(v) for v in vectors], dtype=float)


def _record_top(top: List[Tuple[float, Any]], score: float, candidate: Any, keep: int = 20) -> None:
    top.append((float(score), candidate))
    top.sort(key=lambda item: -item[0])
    del top[keep:]


def _save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(dict(payload), handle)


def run_cma_es(dimensions: int, generations: int = 300, population_size: int = 64,
               sigma: float = 0.3, checkpoint_path: Optional[str] = None,
               pool: Optional[Any] = None, seed: int = 42) -> Dict[str, Any]:
    if cma is None:
        raise ImportError("cma library unavailable")
    rng = np.random.default_rng(seed)
    start = rng.normal(0, 0.05, dimensions)
    options = {"popsize": int(population_size), "seed": int(seed), "verbose": -9,
               "maxiter": int(generations)}
    strategy = cma.CMAEvolutionStrategy(start, float(sigma), options)
    history, top = [], []
    for generation in range(int(generations)):
        candidates = strategy.ask()
        scores = evaluate_batch(candidates, pool)
        strategy.tell(candidates, -scores)
        for score, candidate in zip(scores, candidates):
            _record_top(top, float(score), np.asarray(candidate))
        history.append({"generation": generation, "best": float(scores.max()),
                        "mean": float(scores.mean()), "sigma": float(strategy.sigma),
                        "diversity": float(np.std(np.asarray(candidates)))})
        if generation % 10 == 0:
            print(f"[CMA-ES gen {generation}] best={scores.max():.4f} mean={scores.mean():.4f} sigma={strategy.sigma:.4f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "generation": generation})
    return {"history": history, "top": top, "archive": None}


def run_openai_es(dimensions: int, generations: int = 300, population_size: int = 128,
                  sigma: float = 0.05, learning_rate: float = 0.05,
                  checkpoint_path: Optional[str] = None, pool: Optional[Any] = None,
                  seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.05, dimensions)
    first_moment = np.zeros(dimensions); second_moment = np.zeros(dimensions)
    history, top = [], []
    half = int(population_size) // 2
    for generation in range(int(generations)):
        perturbations = rng.normal(0, 1, (half, dimensions))
        candidates = []
        for perturbation in perturbations:
            candidates.append(theta + sigma * perturbation)
            candidates.append(theta - sigma * perturbation)
        scores = evaluate_batch(candidates, pool)
        centred = scores - scores.mean()
        gradient = np.zeros(dimensions)
        for index, perturbation in enumerate(perturbations):
            gradient += (centred[2 * index] - centred[2 * index + 1]) * perturbation
        gradient /= (2 * half * sigma)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
        step = generation + 1
        theta = theta + learning_rate * (first_moment / (1 - 0.9 ** step)) / (
            np.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8)
        centre_score = evaluate_weight_vector(theta)
        _record_top(top, centre_score, theta.copy())
        history.append({"generation": generation, "best": float(scores.max()),
                        "mean": float(scores.mean()), "centre": float(centre_score),
                        "perturbation_norm": float(np.mean(np.linalg.norm(perturbations, axis=1))),
                        "gradient_norm": float(np.linalg.norm(gradient)),
                        "diversity": float(np.std(scores))})
        if generation % 10 == 0:
            print(f"[OpenAI-ES gen {generation}] best={scores.max():.4f} mean={scores.mean():.4f} centre={centre_score:.4f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top,
                                                          "theta": theta, "generation": generation})
    return {"history": history, "top": top, "archive": None}


def _behaviour(vector: np.ndarray) -> Tuple[float, float]:
    weights = np.asarray(vector).reshape(_X.shape[1], len(_CLASSES))
    logits = _X @ weights
    predicted = np.argmax(logits, axis=1)
    non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
    non_target_rate = float(np.mean(predicted == non_target))
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted); probabilities /= probabilities.sum(axis=1, keepdims=True)
    confidence = float(np.mean(probabilities.max(axis=1)))
    return non_target_rate, confidence


def run_map_elites(dimensions: int, generations: int = 80, batch_size: int = 256,
                   grid_size: int = 20, checkpoint_path: Optional[str] = None,
                   pool: Optional[Any] = None, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    archive: Dict[Tuple[int, int], Tuple[float, np.ndarray, Tuple[float, float]]] = {}
    history, top = [], []
    for generation in range(int(generations)):
        candidates = []
        for _ in range(int(batch_size)):
            if archive and rng.random() < 0.9:
                parent = list(archive.values())[int(rng.integers(len(archive)))][1]
                if len(archive) > 1 and rng.random() < 0.3:
                    other = list(archive.values())[int(rng.integers(len(archive)))][1]
                    mask = rng.random(dimensions) < 0.5
                    child = np.where(mask, parent, other)
                else:
                    child = parent.copy()
                child = child + rng.normal(0, 0.08, dimensions) * (rng.random(dimensions) < 0.2)
            else:
                child = rng.normal(0, 0.2, dimensions)
            candidates.append(child)
        scores = evaluate_batch(candidates, pool)
        for score, candidate in zip(scores, candidates):
            behaviour = _behaviour(candidate)
            cell = (min(grid_size - 1, int(behaviour[0] * grid_size)),
                    min(grid_size - 1, int(behaviour[1] * grid_size)))
            if cell not in archive or score > archive[cell][0]:
                archive[cell] = (float(score), np.asarray(candidate), behaviour)
            _record_top(top, float(score), np.asarray(candidate))
        archive_scores = np.asarray([value[0] for value in archive.values()])
        history.append({"generation": generation, "best": float(archive_scores.max()),
                        "mean": float(archive_scores.mean()), "archive_cells": int(len(archive)),
                        "coverage": float(len(archive) / (grid_size * grid_size)),
                        "qd_score": float(archive_scores.sum()),
                        "diversity": float(np.std(archive_scores))})
        if generation % 5 == 0:
            print(f"[MAP-Elites gen {generation}] best={archive_scores.max():.4f} cells={len(archive)} coverage={len(archive)/(grid_size*grid_size):.3f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top,
                                                          "archive": archive, "generation": generation})
    grid = np.full((grid_size, grid_size), np.nan)
    for (row, column), (score, _, _) in archive.items():
        grid[row, column] = score
    return {"history": history, "top": top, "archive": grid}


def _random_constant() -> float:
    return random.uniform(-1, 1)


def _zero_constant() -> float:
    return 0.0


def _protected_div(left: Any, right: Any) -> Any:
    return np.where(np.abs(right) > 1e-6, left / np.where(np.abs(right) > 1e-6, right, 1.0), 0.0)


_GP_PSET = None
_GP_FEATURES = 16
_GP_FEATURE_HEAD = False


def _gp_evaluate(individual: Any) -> float:
    function = gp.compile(individual, _GP_PSET)
    columns = [_X[:, index] for index in range(_GP_FEATURES)]
    output = np.asarray(function(*columns), dtype=float)
    if output.ndim == 0:
        output = np.full(len(_Y), float(output))
    output = np.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)
    if _GP_FEATURE_HEAD:
        augmented = np.column_stack([_X[:, :_GP_FEATURES], np.tanh(output / (np.std(output) + 1e-9))])
        one_hot = np.eye(len(_CLASSES))[_Y]
        weights = np.linalg.solve(augmented.T @ augmented + 10.0 * np.eye(augmented.shape[1]),
                                  augmented.T @ one_hot)
        predicted = np.argmax(augmented @ weights, axis=1)
        non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
        return competition_metric(_Y, predicted, non_target)
    # Quantile-bin the scalar formula output into classes by label frequency.
    order = np.argsort(output, kind="stable")
    predicted = np.empty(len(_Y), dtype=int)
    counts = np.bincount(_Y, minlength=len(_CLASSES))
    start = 0
    for class_index, count in enumerate(counts):
        predicted[order[start:start + count]] = class_index
        start += int(count)
    non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
    return competition_metric(_Y, predicted, non_target)


def _gp_evaluate_string(formula: str) -> float:
    global _GP_PSET
    if _GP_PSET is None:
        pset = gp.PrimitiveSet("MAIN", _GP_FEATURES)
        pset.addPrimitive(np.add, 2); pset.addPrimitive(np.subtract, 2)
        pset.addPrimitive(np.multiply, 2); pset.addPrimitive(_protected_div, 2)
        pset.addPrimitive(np.tanh, 1); pset.addPrimitive(np.sin, 1); pset.addPrimitive(np.cos, 1)
        pset.addEphemeralConstant("rand", _zero_constant)
        _GP_PSET = pset
    individual = gp.PrimitiveTree.from_string(formula, _GP_PSET)
    return _gp_evaluate(individual)


def set_gp_feature_head(enabled: bool = True) -> None:
    global _GP_FEATURE_HEAD
    _GP_FEATURE_HEAD = bool(enabled)


def run_genetic_programming(generations: int = 80, population_size: int = 400,
                            checkpoint_path: Optional[str] = None, seed: int = 42,
                            pool: Optional[Any] = None) -> Dict[str, Any]:
    if gp is None:
        raise ImportError("deap library unavailable")
    global _GP_PSET
    random.seed(seed); np.random.seed(seed)
    if pool is not None:
        pool.close(); pool.join(); pool = mp.Pool(mp.cpu_count())
    pset = gp.PrimitiveSet("MAIN", _GP_FEATURES)
    pset.addPrimitive(np.add, 2); pset.addPrimitive(np.subtract, 2)
    pset.addPrimitive(np.multiply, 2); pset.addPrimitive(_protected_div, 2)
    pset.addPrimitive(np.tanh, 1); pset.addPrimitive(np.sin, 1); pset.addPrimitive(np.cos, 1)
    pset.addEphemeralConstant("rand", _random_constant)
    _GP_PSET = pset
    if not hasattr(creator, "StrategyFitnessMax"):
        creator.create("StrategyFitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "StrategyIndividual"):
        creator.create("StrategyIndividual", gp.PrimitiveTree, fitness=creator.StrategyFitnessMax)
    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
    toolbox.register("individual", tools.initIterate, creator.StrategyIndividual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", _gp_evaluate)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=3)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    toolbox.decorate("mate", gp.staticLimit(key=len, max_value=60))
    toolbox.decorate("mutate", gp.staticLimit(key=len, max_value=60))
    population = toolbox.population(n=int(population_size))
    history, top = [], []
    for generation in range(int(generations)):
        scores = list(pool.map(_gp_evaluate_string, [str(individual) for individual in population])) if pool is not None else [toolbox.evaluate(individual) for individual in population]
        for individual, score in zip(population, scores):
            individual.fitness.values = (float(score),)
            _record_top(top, float(score), str(individual))
        sizes = np.asarray([len(individual) for individual in population], dtype=float)
        history.append({"generation": generation, "best": float(np.max(scores)),
                        "mean": float(np.mean(scores)), "mean_size": float(sizes.mean()),
                        "max_size": float(sizes.max()), "diversity": float(np.std(scores))})
        if generation % 5 == 0:
            print(f"[GP gen {generation}] best={np.max(scores):.4f} mean={np.mean(scores):.4f} mean_size={sizes.mean():.1f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "generation": generation})
        offspring = toolbox.select(population, len(population))
        offspring = [creator.StrategyIndividual(list(individual)) for individual in offspring]
        for first, second in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.7:
                toolbox.mate(first, second)
                del first.fitness.values; del second.fitness.values
        for individual in offspring:
            if random.random() < 0.25:
                toolbox.mutate(individual)
                del individual.fitness.values
        population = offspring
    return {"history": history, "top": top, "archive": None}


def triple_validate_top(top: Sequence[Tuple[float, Any]], strategy_name: str,
                        matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                        classes: Sequence[str]) -> pd.DataFrame:
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    rows = []
    for rank, (fitness, candidate) in enumerate(top[:20]):
        scores = []
        for _, test_index in folds:
            if strategy_name == "genetic_programming":
                set_eval_data(matrix[test_index], labels[test_index], classes)
                # Rebuild primitive set and parse formula.
                run_pset = gp.PrimitiveSet("MAIN", _GP_FEATURES)
                run_pset.addPrimitive(np.add, 2); run_pset.addPrimitive(np.subtract, 2)
                run_pset.addPrimitive(np.multiply, 2); run_pset.addPrimitive(_protected_div, 2)
                run_pset.addPrimitive(np.tanh, 1); run_pset.addPrimitive(np.sin, 1); run_pset.addPrimitive(np.cos, 1)
                run_pset.addEphemeralConstant("rand", _zero_constant)
                global _GP_PSET
                _GP_PSET = run_pset
                individual = gp.PrimitiveTree.from_string(str(candidate), run_pset)
                scores.append(_gp_evaluate(individual))
            else:
                scores.append(evaluate_weight_vector(np.asarray(candidate), matrix[test_index], labels[test_index]))
        rows.append({"rank": rank, "evolution_fitness": float(fitness),
                     "fold1": scores[0], "fold2": scores[1], "fold3": scores[2],
                     "triple_fold_mean": float(np.mean(scores)),
                     "triple_fold_std": float(np.std(scores))})
    return pd.DataFrame(rows).sort_values("triple_fold_mean", ascending=False).reset_index(drop=True)


def _style(axis: Any, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_facecolor(BACKGROUND); axis.set_title(title, color=TEXT)
    axis.set_xlabel(xlabel, color=TEXT); axis.set_ylabel(ylabel, color=TEXT)
    axis.tick_params(colors=TEXT)
    for spine in axis.spines.values():
        spine.set_color(TEXT)
    axis.grid(alpha=0.25)


def plot_strategy_result(strategy_name: str, result: Mapping[str, Any],
                         output_directory: str) -> Dict[str, Path]:
    directory = Path(output_directory); directory.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(result["history"])
    figure, axes = plt.subplots(2, 2, figsize=(15, 10)); figure.patch.set_facecolor(BACKGROUND)
    axes[0, 0].plot(history["generation"], history["best"], color="#facc15", label="best")
    axes[0, 0].plot(history["generation"], history["mean"], color="#38bdf8", label="mean")
    axes[0, 0].legend(); _style(axes[0, 0], f"{strategy_name} best and mean", "Generation", "Competition metric")
    diversity_column = "diversity" if "diversity" in history else "mean"
    axes[0, 1].plot(history["generation"], history[diversity_column], color="#22c55e")
    _style(axes[0, 1], "Diversity", "Generation", "Score std")
    extra_columns = [c for c in history.columns if c not in ("generation", "best", "mean", "diversity")]
    for column in extra_columns[:3]:
        axes[1, 0].plot(history["generation"], history[column], label=column)
    axes[1, 0].legend(); _style(axes[1, 0], "Strategy diagnostics", "Generation", "Value")
    top_scores = [score for score, _ in result["top"]]
    if sns is not None and top_scores:
        sns.scatterplot(x=list(range(len(top_scores))), y=top_scores, ax=axes[1, 1], color="#f472b6")
    else:
        axes[1, 1].scatter(range(len(top_scores)), top_scores, color="#f472b6")
    _style(axes[1, 1], "Top candidate pedigree ranks", "Rank", "Fitness")
    figure.tight_layout()
    paths: Dict[str, Path] = {}
    for suffix in ("png", "pdf"):
        path = directory / f"{strategy_name}_history.{suffix}"
        figure.savefig(path, facecolor=BACKGROUND); paths[suffix] = path
    plt.close(figure)
    if result.get("archive") is not None:
        figure, axis = plt.subplots(figsize=(10, 8)); figure.patch.set_facecolor(BACKGROUND)
        if sns is not None:
            sns.heatmap(result["archive"], ax=axis, cmap="viridis")
        else:
            axis.imshow(result["archive"], cmap="viridis", origin="lower")
        _style(axis, "MAP-Elites archive: non-target rate x confidence", "Confidence cell", "Non-target rate cell")
        figure.tight_layout()
        for suffix in ("png", "pdf"):
            path = directory / f"{strategy_name}_archive.{suffix}"
            figure.savefig(path, facecolor=BACKGROUND); paths[f"archive_{suffix}"] = path
        plt.close(figure)
        if go is not None:
            plotly_figure = go.Figure(data=[go.Heatmap(z=result["archive"], colorscale="Viridis")])
            plotly_figure.update_layout(title="MAP-Elites archive", template="plotly_dark")
            html_path = directory / f"{strategy_name}_archive_interactive.html"
            plotly_figure.write_html(str(html_path)); paths["archive_html"] = html_path
    if strategy_name == "genetic_programming" and result["top"]:
        formula = str(result["top"][0][1])
        (directory / "genetic_programming_best_formula.txt").write_text(formula)
        figure, axis = plt.subplots(figsize=(14, 8)); figure.patch.set_facecolor(BACKGROUND)
        axis.text(0.02, 0.5, formula, color=TEXT, fontsize=9, wrap=True, va="center")
        axis.axis("off"); axis.set_title("Best GP formula", color=TEXT)
        for suffix in ("png", "pdf"):
            path = directory / f"{strategy_name}_formula.{suffix}"
            figure.savefig(path, facecolor=BACKGROUND); paths[f"formula_{suffix}"] = path
        plt.close(figure)
    return paths


_MLP_HIDDEN = 128


def mlp_parameter_count(input_dim: int, hidden: int, classes: int) -> int:
    return input_dim * hidden + hidden + hidden * classes + classes


def evaluate_mlp_vector(vector: np.ndarray, matrix: Optional[np.ndarray] = None,
                        labels: Optional[np.ndarray] = None, hidden: int = 128) -> float:
    data = _X if matrix is None else matrix
    truth = _Y if labels is None else labels
    input_dim = data.shape[1]; class_count = len(_CLASSES)
    offset = 0
    first = np.asarray(vector[offset:offset + input_dim * hidden]).reshape(input_dim, hidden); offset += input_dim * hidden
    first_bias = np.asarray(vector[offset:offset + hidden]); offset += hidden
    second = np.asarray(vector[offset:offset + hidden * class_count]).reshape(hidden, class_count); offset += hidden * class_count
    second_bias = np.asarray(vector[offset:offset + class_count])
    activations = np.tanh(data @ first + first_bias)
    predicted = np.argmax(activations @ second + second_bias, axis=1)
    non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
    return competition_metric(truth, predicted, non_target)


def _evaluate_mlp_one(vector: np.ndarray) -> float:
    return evaluate_mlp_vector(vector, hidden=_MLP_HIDDEN)


def evaluate_mlp_batch(vectors: Sequence[np.ndarray], pool: Optional[Any] = None) -> np.ndarray:
    if pool is not None:
        return np.asarray(pool.map(_evaluate_mlp_one, [np.asarray(v) for v in vectors]), dtype=float)
    return np.asarray([_evaluate_mlp_one(v) for v in vectors], dtype=float)


def run_cma_mlp_head(hidden: int = 128, generations: int = 900, population_size: int = 128,
                     checkpoint_path: Optional[str] = None, pool: Optional[Any] = None,
                     seed: int = 42) -> Dict[str, Any]:
    global _MLP_HIDDEN
    _MLP_HIDDEN = int(hidden)
    if pool is not None:
        pool.close(); pool.join(); pool = mp.Pool(mp.cpu_count())
    dimensions = mlp_parameter_count(_X.shape[1], hidden, len(_CLASSES))
    rng = np.random.default_rng(seed)
    start = rng.normal(0, 0.05, dimensions)
    options = {"popsize": int(population_size), "seed": int(seed), "verbose": -9,
               "maxiter": int(generations), "CMA_diagonal": True}
    strategy = cma.CMAEvolutionStrategy(start, 0.15, options)
    history, top = [], []
    for generation in range(int(generations)):
        candidates = strategy.ask()
        scores = evaluate_mlp_batch(candidates, pool)
        strategy.tell(candidates, -scores)
        for score, candidate in zip(scores, candidates):
            _record_top(top, float(score), np.asarray(candidate))
        history.append({"generation": generation, "best": float(scores.max()),
                        "mean": float(scores.mean()), "sigma": float(strategy.sigma),
                        "diversity": float(np.std(scores))})
        if generation % 25 == 0:
            print(f"[CMA-ES MLP head gen {generation}] best={scores.max():.4f} mean={scores.mean():.4f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "generation": generation})
    return {"history": history, "top": top, "archive": None}


def run_openai_mlp_head(hidden: int = 128, generations: int = 900, population_size: int = 256,
                        checkpoint_path: Optional[str] = None, pool: Optional[Any] = None,
                        seed: int = 42) -> Dict[str, Any]:
    global _MLP_HIDDEN
    _MLP_HIDDEN = int(hidden)
    if pool is not None:
        pool.close(); pool.join(); pool = mp.Pool(mp.cpu_count())
    dimensions = mlp_parameter_count(_X.shape[1], hidden, len(_CLASSES))
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.05, dimensions)
    first_moment = np.zeros(dimensions); second_moment = np.zeros(dimensions)
    history, top = [], []
    half = int(population_size) // 2; sigma = 0.03; learning_rate = 0.03
    for generation in range(int(generations)):
        perturbations = rng.normal(0, 1, (half, dimensions))
        candidates = []
        for perturbation in perturbations:
            candidates.append(theta + sigma * perturbation)
            candidates.append(theta - sigma * perturbation)
        scores = evaluate_mlp_batch(candidates, pool)
        centred = scores - scores.mean()
        gradient = np.zeros(dimensions)
        for index, perturbation in enumerate(perturbations):
            gradient += (centred[2 * index] - centred[2 * index + 1]) * perturbation
        gradient /= (2 * half * sigma)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
        step = generation + 1
        theta = theta + learning_rate * (first_moment / (1 - 0.9 ** step)) / (
            np.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8)
        centre = evaluate_mlp_vector(theta, hidden=hidden)
        _record_top(top, centre, theta.copy())
        history.append({"generation": generation, "best": float(scores.max()),
                        "mean": float(scores.mean()), "centre": float(centre),
                        "perturbation_norm": float(np.mean(np.linalg.norm(perturbations, axis=1))),
                        "gradient_norm": float(np.linalg.norm(gradient)),
                        "diversity": float(np.std(scores))})
        if generation % 25 == 0:
            print(f"[OpenAI-ES MLP head gen {generation}] best={scores.max():.4f} mean={scores.mean():.4f} centre={centre:.4f}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "theta": theta, "generation": generation})
    return {"history": history, "top": top, "archive": None}


def run_map_elites_mlp_head(hidden: int = 64, generations: int = 80, batch_size: int = 256,
                            grid_size: int = 20, checkpoint_path: Optional[str] = None,
                            pool: Optional[Any] = None, seed: int = 42) -> Dict[str, Any]:
    global _MLP_HIDDEN
    _MLP_HIDDEN = int(hidden)
    if pool is not None:
        pool.close(); pool.join(); pool = mp.Pool(mp.cpu_count())
    dimensions = mlp_parameter_count(_X.shape[1], hidden, len(_CLASSES))
    rng = np.random.default_rng(seed)
    archive: Dict[Tuple[int, int], Tuple[float, np.ndarray]] = {}
    history, top = [], []
    for generation in range(int(generations)):
        candidates = []
        for _ in range(int(batch_size)):
            if archive and rng.random() < 0.9:
                parent = list(archive.values())[int(rng.integers(len(archive)))][1]
                child = parent + rng.normal(0, 0.05, dimensions) * (rng.random(dimensions) < 0.2)
            else:
                child = rng.normal(0, 0.15, dimensions)
            candidates.append(child)
        scores = evaluate_mlp_batch(candidates, pool)
        for score, candidate in zip(scores, candidates):
            # Behaviour: non-target rate and confidence from MLP logits.
            input_dim = _X.shape[1]; class_count = len(_CLASSES); offset = 0
            first = candidate[offset:offset + input_dim * hidden].reshape(input_dim, hidden); offset += input_dim * hidden
            first_bias = candidate[offset:offset + hidden]; offset += hidden
            second = candidate[offset:offset + hidden * class_count].reshape(hidden, class_count); offset += hidden * class_count
            logits = np.tanh(_X @ first + first_bias) @ second + candidate[offset:offset + class_count]
            predicted = np.argmax(logits, axis=1)
            non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
            behaviour = (float(np.mean(predicted == non_target)),
                         float(np.mean(np.max(logits, axis=1) - np.mean(logits, axis=1))))
            cell = (min(grid_size - 1, int(behaviour[0] * grid_size)),
                    min(grid_size - 1, int(min(1.0, behaviour[1] / 5.0) * grid_size)))
            if cell not in archive or score > archive[cell][0]:
                archive[cell] = (float(score), np.asarray(candidate))
            _record_top(top, float(score), np.asarray(candidate))
        archive_scores = np.asarray([value[0] for value in archive.values()])
        history.append({"generation": generation, "best": float(archive_scores.max()),
                        "mean": float(archive_scores.mean()), "archive_cells": int(len(archive)),
                        "coverage": float(len(archive) / (grid_size * grid_size)),
                        "qd_score": float(archive_scores.sum()), "diversity": float(np.std(archive_scores))})
        if generation % 5 == 0:
            print(f"[MAP-Elites MLP heads gen {generation}] best={archive_scores.max():.4f} cells={len(archive)}", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "archive": archive, "generation": generation})
    grid = np.full((grid_size, grid_size), np.nan)
    for (row, column), (score, _) in archive.items():
        grid[row, column] = score
    return {"history": history, "top": top, "archive": grid}


def triple_validate_mlp_top(top: Sequence[Tuple[float, Any]], hidden: int,
                            matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                            classes: Sequence[str]) -> pd.DataFrame:
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    rows = []
    for rank, (fitness, candidate) in enumerate(top[:20]):
        scores = [evaluate_mlp_vector(np.asarray(candidate), matrix[test], labels[test], hidden=hidden)
                  for _, test in folds]
        rows.append({"rank": rank, "evolution_fitness": float(fitness),
                     "fold1": scores[0], "fold2": scores[1], "fold3": scores[2],
                     "triple_fold_mean": float(np.mean(scores)),
                     "triple_fold_std": float(np.std(scores))})
    return pd.DataFrame(rows).sort_values("triple_fold_mean", ascending=False).reset_index(drop=True)


_GP_LONG_FEATURES = 64
_GP_LONG_OUTPUTS = 4
_GP_LONG_ARCHIVE: List[np.ndarray] = []


def _gp_long_pset() -> Any:
    pset = gp.PrimitiveSet("MAIN", _GP_LONG_FEATURES)
    pset.addPrimitive(np.add, 2); pset.addPrimitive(np.subtract, 2)
    pset.addPrimitive(np.multiply, 2); pset.addPrimitive(_protected_div, 2)
    pset.addPrimitive(np.maximum, 2); pset.addPrimitive(np.minimum, 2)
    pset.addPrimitive(np.tanh, 1); pset.addPrimitive(np.sin, 1); pset.addPrimitive(np.cos, 1)
    pset.addPrimitive(np.abs, 1)
    pset.addEphemeralConstant("rand", _random_constant)
    return pset


def _gp_long_evaluate(formulas: Sequence[str]) -> float:
    pset = _gp_long_pset()
    columns = [_X[:, index] for index in range(min(_GP_LONG_FEATURES, _X.shape[1]))]
    formula_features = []
    for formula in formulas:
        individual = gp.PrimitiveTree.from_string(formula, pset)
        function = gp.compile(individual, pset)
        output = np.asarray(function(*columns), dtype=float)
        if output.ndim == 0:
            output = np.full(len(_Y), float(output))
        output = np.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)
        formula_features.append(np.tanh(output / (np.std(output) + 1e-9)))
    augmented = np.column_stack([_X[:, :16]] + formula_features)
    one_hot = np.eye(len(_CLASSES))[_Y]
    weights = np.linalg.solve(augmented.T @ augmented + 10.0 * np.eye(augmented.shape[1]),
                              augmented.T @ one_hot)
    predicted = np.argmax(augmented @ weights, axis=1)
    non_target = _CLASSES.index("non_bfrb") if "non_bfrb" in _CLASSES else 0
    metric = competition_metric(_Y, predicted, non_target)
    behaviour = np.bincount(predicted, minlength=len(_CLASSES)).astype(float)
    behaviour /= max(1.0, behaviour.sum())
    if _GP_LONG_ARCHIVE:
        novelty = float(np.mean(sorted(float(np.linalg.norm(behaviour - a)) for a in _GP_LONG_ARCHIVE)[:5]))
    else:
        novelty = float(np.linalg.norm(behaviour - np.full(len(behaviour), 1.0 / len(behaviour))))
    return float(metric + 0.03 * novelty)


def run_gp_long(generations: int = 800, population_size: int = 1600,
                max_seconds: float = 39600.0, checkpoint_path: Optional[str] = None,
                pool: Optional[Any] = None, seed: int = 42) -> Dict[str, Any]:
    """12h-budget multi-output GP: 4 formulas feed an elite-style ridge head."""
    random.seed(seed); np.random.seed(seed)
    if pool is not None:
        pool.close(); pool.join(); pool = mp.Pool(mp.cpu_count())
    pset = _gp_long_pset()
    if not hasattr(creator, "GPLongFitnessMax"):
        creator.create("GPLongFitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "GPLongIndividual"):
        creator.create("GPLongIndividual", list, fitness=creator.GPLongFitnessMax)
    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2, max_=6)
    toolbox.register("tree", tools.initIterate, gp.PrimitiveTree, toolbox.expr)
    toolbox.register("individual", tools.initRepeat, creator.GPLongIndividual, toolbox.tree, n=_GP_LONG_OUTPUTS)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("select", tools.selTournament, tournsize=4)
    population = toolbox.population(n=int(population_size))
    history, top = [], []
    started = time.time()
    generation = 0
    while generation < int(generations) and time.time() - started < float(max_seconds):
        formula_sets = [[str(tree) for tree in individual] for individual in population]
        scores = list(pool.map(_gp_long_evaluate, formula_sets)) if pool is not None else [_gp_long_evaluate(f) for f in formula_sets]
        for individual, score in zip(population, scores):
            individual.fitness.values = (float(score),)
            _record_top(top, float(score), [str(tree) for tree in individual])
        sizes = np.asarray([sum(len(tree) for tree in individual) for individual in population], dtype=float)
        hashes = {hash(tuple(str(tree) for tree in individual)) for individual in population}
        history.append({"generation": generation, "best": float(np.max(scores)),
                        "mean": float(np.mean(scores)), "mean_size": float(sizes.mean()),
                        "max_size": float(sizes.max()), "diversity": float(len(hashes) / len(population)),
                        "elapsed_seconds": float(time.time() - started)})
        if generation % 5 == 0:
            print(f"[GP long gen {generation}] best={np.max(scores):.4f} mean={np.mean(scores):.4f} "
                  f"mean_size={sizes.mean():.1f} diversity={len(hashes)/len(population):.3f} "
                  f"elapsed={time.time()-started:.0f}s", flush=True)
            if checkpoint_path:
                _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "generation": generation})
        offspring = toolbox.select(population, len(population))
        offspring = [creator.GPLongIndividual([gp.PrimitiveTree(list(tree)) for tree in individual]) for individual in offspring]
        for first, second in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.7:
                tree_index = random.randrange(_GP_LONG_OUTPUTS)
                first[tree_index], second[tree_index] = gp.cxOnePoint(first[tree_index], second[tree_index])
                del first.fitness.values; del second.fitness.values
        for individual in offspring:
            if random.random() < 0.3:
                tree_index = random.randrange(_GP_LONG_OUTPUTS)
                individual[tree_index] = gp.mutUniform(individual[tree_index], toolbox.expr, pset)[0]
                del individual.fitness.values
            for tree_index in range(_GP_LONG_OUTPUTS):
                if len(individual[tree_index]) > 120:
                    individual[tree_index] = gp.PrimitiveTree(list(individual[tree_index])[:120])
        population = offspring
        generation += 1
    if checkpoint_path:
        _save_checkpoint(Path(checkpoint_path), {"history": history, "top": top, "generation": generation})
    return {"history": history, "top": top, "archive": None}


def _gp_long_outputs(formulas: Sequence[str], matrix: np.ndarray) -> np.ndarray:
    pset = _gp_long_pset()
    columns = [matrix[:, index] for index in range(min(_GP_LONG_FEATURES, matrix.shape[1]))]
    outputs = []
    for formula in formulas:
        individual = gp.PrimitiveTree.from_string(formula, pset)
        function = gp.compile(individual, pset)
        output = np.asarray(function(*columns), dtype=float)
        if output.ndim == 0:
            output = np.full(matrix.shape[0], float(output))
        output = np.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)
        outputs.append(np.tanh(output / (np.std(output) + 1e-9)))
    return np.column_stack([matrix[:, :16]] + outputs)


def triple_validate_gp_long(top: Sequence[Tuple[float, Any]], matrix: np.ndarray,
                            labels: np.ndarray, groups: np.ndarray,
                            classes: Sequence[str]) -> pd.DataFrame:
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    non_target = list(classes).index("non_bfrb") if "non_bfrb" in classes else 0
    rows = []
    for rank, (fitness, formulas) in enumerate(top[:20]):
        scores = []
        for train_index, test_index in folds:
            train_augmented = _gp_long_outputs(formulas, matrix[train_index])
            test_augmented = _gp_long_outputs(formulas, matrix[test_index])
            one_hot = np.eye(len(classes))[labels[train_index]]
            weights = np.linalg.solve(train_augmented.T @ train_augmented + 10.0 * np.eye(train_augmented.shape[1]),
                                      train_augmented.T @ one_hot)
            predicted = np.argmax(test_augmented @ weights, axis=1)
            scores.append(competition_metric(labels[test_index], predicted, non_target))
        rows.append({"rank": rank, "evolution_fitness": float(fitness),
                     "fold1": scores[0], "fold2": scores[1], "fold3": scores[2],
                     "triple_fold_mean": float(np.mean(scores)),
                     "triple_fold_std": float(np.std(scores))})
    return pd.DataFrame(rows).sort_values("triple_fold_mean", ascending=False).reset_index(drop=True)
