"""Weight evolution from scratch: OpenAI-ES mirrored perturbations on GPU.

Medium-to-large MLP head on cached elite-style features. Population 128
(64 mirrored pairs), adaptive sigma, rank-shaped update, input-group and
rotation genes evolved alongside weights. Checkpoint/resume supported.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from neat_utils import competition_metric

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


def _rank_shape(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(scores))
    ranks = order / max(1, len(scores) - 1) - 0.5
    return ranks.astype(np.float64)


def run_weight_evolution(matrix: np.ndarray, labels: np.ndarray, classes: Sequence[str],
                         hidden: int = 512, generations: int = 2000,
                         population_size: int = 128, sigma: float = 0.02,
                         learning_rate: float = 0.03, max_seconds: float = 32400.0,
                         checkpoint_path: Optional[str] = None,
                         resume_path: Optional[str] = None, seed: int = 42) -> Dict[str, Any]:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Weight evolution device:", device, "GPUs:", torch.cuda.device_count(), flush=True)
    rng = np.random.default_rng(seed)
    input_dim = int(matrix.shape[1]); class_count = len(classes)
    dimensions = input_dim * hidden + hidden + hidden * class_count + class_count
    theta = rng.normal(0, 0.05, dimensions).astype(np.float64)
    # Genes alongside weights: input group scales (acc/rot/thm/tof quarters),
    # rotation augmentation angle, dropout-like feature noise, temperature.
    genes = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    first_moment = np.zeros(dimensions); second_moment = np.zeros(dimensions)
    history: List[Dict[str, Any]] = []
    top: List[Tuple[float, np.ndarray, np.ndarray]] = []
    start_generation = 0
    if resume_path and Path(resume_path).exists():
        with open(resume_path, "rb") as handle:
            saved = pickle.load(handle)
        theta = saved["theta"]; genes = saved["genes"]; history = saved["history"]
        top = saved["top"]; start_generation = int(saved["generation"]) + 1
        sigma = float(saved.get("sigma", sigma))
        print("Resumed weight evolution at generation", start_generation, flush=True)
    data = torch.tensor(matrix, dtype=torch.float32, device=device)
    truth = labels
    non_target = list(classes).index("non_bfrb") if "non_bfrb" in classes else 0
    half = int(population_size) // 2
    started = time.time()
    best_centre = -1.0
    for generation in range(start_generation, int(generations)):
        if time.time() - started > float(max_seconds):
            print("Weight evolution time budget reached at generation", generation, flush=True)
            break
        perturbations = rng.normal(0, 1, (half, dimensions)).astype(np.float32)
        candidates = np.empty((2 * half, dimensions), dtype=np.float32)
        candidates[0::2] = theta + sigma * perturbations
        candidates[1::2] = theta - sigma * perturbations
        # Input genes: scale feature quarters, rotate first two PCA axes.
        scaled = matrix.copy()
        quarter = input_dim // 4
        for group in range(4):
            scaled[:, group * quarter:(group + 1) * quarter] *= genes[group]
        angle = float(genes[4])
        if abs(angle) > 1e-9:
            first_axis = scaled[:, 0].copy(); second_axis = scaled[:, 1].copy()
            scaled[:, 0] = math.cos(angle) * first_axis - math.sin(angle) * second_axis
            scaled[:, 1] = math.sin(angle) * first_axis + math.cos(angle) * second_axis
        if genes[5] > 0:
            scaled = scaled + rng.normal(0, float(genes[5]), scaled.shape)
        batch_data = torch.tensor(scaled, dtype=torch.float32, device=device)
        scores = np.empty(2 * half, dtype=np.float64)
        with torch.no_grad():
            for start in range(0, 2 * half, 16):
                chunk = torch.tensor(candidates[start:start + 16], dtype=torch.float32, device=device)
                offset = 0
                first_weights = chunk[:, offset:offset + input_dim * hidden].reshape(-1, input_dim, hidden); offset += input_dim * hidden
                first_bias = chunk[:, offset:offset + hidden]; offset += hidden
                second_weights = chunk[:, offset:offset + hidden * class_count].reshape(-1, hidden, class_count); offset += hidden * class_count
                second_bias = chunk[:, offset:offset + class_count]
                activations = torch.tanh(torch.einsum("ni,pih->pnh", batch_data, first_weights) + first_bias[:, None, :])
                logits = torch.einsum("pnh,phc->pnc", activations, second_weights) + second_bias[:, None, :]
                predicted = torch.argmax(logits / max(0.1, float(genes[6])), dim=2).cpu().numpy()
                for row in range(predicted.shape[0]):
                    scores[start + row] = competition_metric(truth, predicted[row], non_target)
        shaped = _rank_shape(scores)
        gradient = np.zeros(dimensions, dtype=np.float64)
        for index in range(half):
            gradient += (shaped[2 * index] - shaped[2 * index + 1]) * perturbations[index]
        gradient /= (2 * half * sigma)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
        step = generation + 1
        theta = theta + learning_rate * (first_moment / (1 - 0.9 ** step)) / (
            np.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8)
        centre_score = float(np.mean(scores))
        # Gene mutation/crossover-style hill climb every 25 generations.
        if generation % 25 == 0 and generation > 0:
            genes = genes + rng.normal(0, [0.05, 0.05, 0.05, 0.05, 0.02, 0.005, 0.02])
            genes[:4] = np.clip(genes[:4], 0.2, 2.0)
            genes[5] = float(np.clip(genes[5], 0.0, 0.05))
            genes[6] = float(np.clip(genes[6], 0.5, 2.0))
        if scores.max() > best_centre:
            best_centre = float(scores.max())
            sigma = max(0.005, sigma * 0.995)
        else:
            sigma = min(0.05, sigma * 1.002)
        top.append((float(scores.max()), theta.copy(), genes.copy()))
        top.sort(key=lambda item: -item[0]); del top[20:]
        history.append({"generation": generation, "best": float(scores.max()),
                        "mean": float(scores.mean()), "sigma": float(sigma),
                        "diversity": float(np.std(scores)),
                        "acc_scale": float(genes[0]), "rot_scale": float(genes[1]),
                        "thm_scale": float(genes[2]), "tof_scale": float(genes[3]),
                        "rotation_angle": float(genes[4]), "feature_noise": float(genes[5]),
                        "temperature": float(genes[6]),
                        "elapsed_seconds": float(time.time() - started)})
        if generation % 10 == 0:
            print(f"[Weight evolution gen {generation}] best={scores.max():.4f} mean={scores.mean():.4f} "
                  f"sigma={sigma:.4f} genes={np.round(genes, 3)}", flush=True)
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "wb") as handle:
                    pickle.dump({"theta": theta, "genes": genes, "history": history,
                                 "top": top, "generation": generation, "sigma": sigma}, handle)
    return {"history": history, "top": top, "theta": theta, "genes": genes, "hidden": hidden}


def evaluate_theta(theta: np.ndarray, genes: np.ndarray, hidden: int,
                   matrix: np.ndarray, labels: np.ndarray, classes: Sequence[str]) -> float:
    input_dim = matrix.shape[1]; class_count = len(classes); offset = 0
    scaled = matrix.copy(); quarter = input_dim // 4
    for group in range(4):
        scaled[:, group * quarter:(group + 1) * quarter] *= genes[group]
    first = theta[offset:offset + input_dim * hidden].reshape(input_dim, hidden); offset += input_dim * hidden
    first_bias = theta[offset:offset + hidden]; offset += hidden
    second = theta[offset:offset + hidden * class_count].reshape(hidden, class_count); offset += hidden * class_count
    second_bias = theta[offset:offset + class_count]
    predicted = np.argmax(np.tanh(scaled @ first + first_bias) @ second + second_bias, axis=1)
    non_target = list(classes).index("non_bfrb") if "non_bfrb" in classes else 0
    return competition_metric(labels, predicted, non_target)


def triple_validate_weight_top(top: Sequence[Tuple[float, np.ndarray, np.ndarray]], hidden: int,
                               matrix: np.ndarray, labels: np.ndarray, groups: np.ndarray,
                               classes: Sequence[str]) -> pd.DataFrame:
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    rows = []
    for rank, (fitness, theta, genes) in enumerate(top[:20]):
        scores = [evaluate_theta(theta, genes, hidden, matrix[test], labels[test], classes)
                  for _, test in folds]
        rows.append({"rank": rank, "evolution_fitness": float(fitness),
                     "fold1": scores[0], "fold2": scores[1], "fold3": scores[2],
                     "triple_fold_mean": float(np.mean(scores)),
                     "triple_fold_std": float(np.std(scores))})
    return pd.DataFrame(rows).sort_values("triple_fold_mean", ascending=False).reset_index(drop=True)


def plot_weight_evolution(history: Sequence[Mapping[str, Any]], output_directory: str) -> Dict[str, Path]:
    directory = Path(output_directory); directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(list(history))
    figure, axes = plt.subplots(2, 2, figsize=(15, 10)); figure.patch.set_facecolor(BACKGROUND)
    axes[0, 0].plot(frame["generation"], frame["best"], color="#facc15", label="best")
    axes[0, 0].plot(frame["generation"], frame["mean"], color="#38bdf8", label="mean")
    axes[0, 0].legend()
    axes[0, 1].plot(frame["generation"], frame["sigma"], color="#22c55e", label="sigma")
    axes[0, 1].plot(frame["generation"], frame["diversity"], color="#f472b6", label="diversity")
    axes[0, 1].legend()
    for column in ("acc_scale", "rot_scale", "thm_scale", "tof_scale"):
        axes[1, 0].plot(frame["generation"], frame[column], label=column)
    axes[1, 0].legend()
    for column in ("rotation_angle", "feature_noise", "temperature"):
        axes[1, 1].plot(frame["generation"], frame[column], label=column)
    axes[1, 1].legend()
    titles = ["Best and mean", "Adaptive sigma and diversity", "Input group genes", "Rotation noise temperature genes"]
    for axis, title in zip(axes.flat, titles):
        axis.set_facecolor(BACKGROUND); axis.set_title(title, color=TEXT)
        axis.set_xlabel("Generation", color=TEXT); axis.tick_params(colors=TEXT)
        for spine in axis.spines.values():
            spine.set_color(TEXT)
        axis.grid(alpha=0.25)
    figure.tight_layout()
    paths: Dict[str, Path] = {}
    for suffix in ("png", "pdf"):
        path = directory / f"weight_evolution_history.{suffix}"
        figure.savefig(path, facecolor=BACKGROUND); paths[suffix] = path
    plt.close(figure)
    if go is not None:
        plotly_figure = go.Figure()
        plotly_figure.add_trace(go.Scatter(x=frame["generation"], y=frame["best"], name="best"))
        plotly_figure.add_trace(go.Scatter(x=frame["generation"], y=frame["mean"], name="mean"))
        plotly_figure.update_layout(title="Weight evolution", template="plotly_dark")
        html_path = directory / "weight_evolution_interactive.html"
        plotly_figure.write_html(str(html_path)); paths["html"] = html_path
    return paths
