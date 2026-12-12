"""Person 3 — Structured Hyperparameter & Multi-Seed Experiment Manager (Part C3)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from person3.models.feedforward import FeedforwardNN
from person3.src.data_preparation import MNISTDataBundle, create_dataloaders
from person3.src.training import TrainingResult, get_device, set_seed, train_model


BASELINE_CONFIG: Dict[str, Any] = {
    "optimizer": "SGD",
    "learning_rate": 0.01,
    "batch_size": 64,
    "num_hidden_layers": 2,
    "neurons_per_layer": 128,
    "init_method": "kaiming",
    "epochs": 15,
    "seed": 42,
}

DEFAULT_SEEDS: List[int] = [42, 123, 456, 789, 2026]
LEARNING_RATES: List[float] = [0.001, 0.01, 0.1, 1.0]
BATCH_SIZES: List[int] = [16, 32, 64, 128]
HIDDEN_LAYER_COUNTS: List[int] = [2, 3, 4, 5]
NEURONS_PER_LAYER_LIST: List[int] = [64, 128, 256, 512]


@dataclass
class ExperimentRecord:
    """Complete structured record for one experiment run."""

    experiment_name: str
    group: str
    learning_rate: float
    batch_size: int
    num_hidden_layers: int
    neurons_per_layer: int
    epochs: int
    seed: int
    optimizer: str
    init_method: str
    num_parameters: int
    train_accuracy: float
    val_accuracy: float
    best_val_accuracy: float
    train_loss: float
    val_loss: float
    best_val_loss: float
    best_epoch: int
    training_time_sec: float
    status: str
    failure_reason: Optional[str]
    history: Dict[str, List[float]]


def run_single_fnn_experiment(
    bundle: MNISTDataBundle,
    experiment_name: str,
    group: str,
    learning_rate: float = BASELINE_CONFIG["learning_rate"],
    batch_size: int = BASELINE_CONFIG["batch_size"],
    num_hidden_layers: int = BASELINE_CONFIG["num_hidden_layers"],
    neurons_per_layer: int = BASELINE_CONFIG["neurons_per_layer"],
    epochs: int = BASELINE_CONFIG["epochs"],
    seed: int = BASELINE_CONFIG["seed"],
    init_method: str = BASELINE_CONFIG["init_method"],
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> tuple[ExperimentRecord, TrainingResult]:
    """Execute one controlled FeedforwardNN experiment and return structured metrics."""
    set_seed(seed)
    train_loader, val_loader, _ = create_dataloaders(
        bundle=bundle,
        batch_size=batch_size,
        mode="flat",
        seed=seed,
    )
    model = FeedforwardNN.from_uniform_width(
        num_hidden_layers=num_hidden_layers,
        neurons_per_layer=neurons_per_layer,
        init_method=init_method,
    )

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        epochs=epochs,
        device=device,
        verbose=verbose,
        model_name=experiment_name,
    )

    record = ExperimentRecord(
        experiment_name=experiment_name,
        group=group,
        learning_rate=float(learning_rate),
        batch_size=int(batch_size),
        num_hidden_layers=int(num_hidden_layers),
        neurons_per_layer=int(neurons_per_layer),
        epochs=int(epochs),
        seed=int(seed),
        optimizer="SGD",
        init_method=init_method,
        num_parameters=int(result.num_parameters),
        train_accuracy=float(result.final_train_acc),
        val_accuracy=float(result.final_val_acc),
        best_val_accuracy=float(result.best_val_acc),
        train_loss=float(result.final_train_loss),
        val_loss=float(result.final_val_loss),
        best_val_loss=float(result.best_val_loss),
        best_epoch=int(result.best_epoch),
        training_time_sec=float(result.total_time),
        status="diverged" if result.diverged else "completed",
        failure_reason=result.failure_reason,
        history=result.history,
    )
    return record, result


def run_multi_seed_baseline(
    bundle: MNISTDataBundle,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = BASELINE_CONFIG["epochs"],
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run baseline FNN across multiple random seeds to compute mean ± std learning curves."""
    records: List[ExperimentRecord] = []
    for seed in seeds:
        rec, _ = run_single_fnn_experiment(
            bundle=bundle,
            experiment_name=f"baseline_seed_{seed}",
            group="seed_stability",
            epochs=epochs,
            seed=int(seed),
            device=device,
            verbose=verbose,
        )
        records.append(rec)

    metric_keys = ["train_loss", "val_loss", "train_acc", "val_acc"]
    aggregated: Dict[str, Dict[str, List[float]]] = {}
    epochs_axis = records[0].history["epoch"]

    for key in metric_keys:
        matrix = np.array([rec.history[key] for rec in records], dtype=np.float64)
        aggregated[key] = {
            "mean": np.mean(matrix, axis=0).tolist(),
            "std": np.std(matrix, axis=0, ddof=1 if len(records) > 1 else 0).tolist(),
        }

    return {
        "seeds": [int(s) for s in seeds],
        "epochs": epochs_axis,
        "records": records,
        "aggregated_curves": aggregated,
    }


def run_all_hyperparameter_experiments(
    bundle: MNISTDataBundle,
    epochs: int = BASELINE_CONFIG["epochs"],
    seed: int = BASELINE_CONFIG["seed"],
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> List[ExperimentRecord]:
    """Run controlled one-factor-at-a-time hyperparameter sweeps on Part C FNN."""
    target_device = device if device is not None else get_device()
    records: List[ExperimentRecord] = []

    # 1. Learning Rate sweep
    for lr in LEARNING_RATES:
        print(f"Running LR experiment: lr={lr}")
        rec, _ = run_single_fnn_experiment(
            bundle=bundle,
            experiment_name=f"lr_{lr}",
            group="learning_rate",
            learning_rate=lr,
            epochs=epochs,
            seed=seed,
            device=target_device,
            verbose=verbose,
        )
        records.append(rec)

    # 2. Batch Size sweep
    for bs in BATCH_SIZES:
        print(f"Running Batch Size experiment: batch_size={bs}")
        rec, _ = run_single_fnn_experiment(
            bundle=bundle,
            experiment_name=f"batch_size_{bs}",
            group="batch_size",
            batch_size=bs,
            epochs=epochs,
            seed=seed,
            device=target_device,
            verbose=verbose,
        )
        records.append(rec)

    # 3. Number of Hidden Layers sweep
    for n_layers in HIDDEN_LAYER_COUNTS:
        print(f"Running Depth experiment: num_hidden_layers={n_layers}")
        rec, _ = run_single_fnn_experiment(
            bundle=bundle,
            experiment_name=f"layers_{n_layers}",
            group="num_hidden_layers",
            num_hidden_layers=n_layers,
            epochs=epochs,
            seed=seed,
            device=target_device,
            verbose=verbose,
        )
        records.append(rec)

    # 4. Neurons per Layer sweep
    for width in NEURONS_PER_LAYER_LIST:
        print(f"Running Width experiment: neurons_per_layer={width}")
        rec, _ = run_single_fnn_experiment(
            bundle=bundle,
            experiment_name=f"neurons_{width}",
            group="neurons_per_layer",
            neurons_per_layer=width,
            epochs=epochs,
            seed=seed,
            device=target_device,
            verbose=verbose,
        )
        records.append(rec)

    return records


def records_to_dataframe(records: Sequence[ExperimentRecord]) -> pd.DataFrame:
    """Convert experiment records into a clean tabular DataFrame without epoch history lists."""
    rows = []
    for rec in records:
        rows.append(
            {
                "experiment_name": rec.experiment_name,
                "group": rec.group,
                "learning_rate": rec.learning_rate,
                "batch_size": rec.batch_size,
                "num_hidden_layers": rec.num_hidden_layers,
                "neurons_per_layer": rec.neurons_per_layer,
                "epochs": rec.epochs,
                "seed": rec.seed,
                "num_parameters": rec.num_parameters,
                "train_accuracy": rec.train_accuracy,
                "val_accuracy": rec.val_accuracy,
                "best_val_accuracy": rec.best_val_accuracy,
                "train_loss": rec.train_loss,
                "val_loss": rec.val_loss,
                "best_val_loss": rec.best_val_loss,
                "best_epoch": rec.best_epoch,
                "training_time_sec": rec.training_time_sec,
                "status": rec.status,
                "failure_reason": rec.failure_reason or "",
            }
        )
    return pd.DataFrame(rows)


def select_best_experiment(records: Sequence[ExperimentRecord]) -> ExperimentRecord:
    """Select best configuration strictly by Validation performance (never test accuracy)."""
    valid_records = [
        rec
        for rec in records
        if rec.status == "completed" and math.isfinite(rec.best_val_accuracy)
    ]
    if not valid_records:
        raise RuntimeError("No valid completed experiments available for selection.")

    return max(
        valid_records,
        key=lambda rec: (rec.best_val_accuracy, -rec.best_val_loss),
    )


def save_experiments(
    records: Sequence[ExperimentRecord],
    multi_seed_bundle: Dict[str, Any],
    metrics_dir: str | Path,
) -> None:
    """Persist structured experiment summary CSV and detailed JSON to disk."""
    out_dir = Path(metrics_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = records_to_dataframe(records)
    df.to_csv(out_dir / "fnn_hyperparameter_experiments.csv", index=False)

    seed_df = records_to_dataframe(multi_seed_bundle["records"])
    seed_df.to_csv(out_dir / "fnn_multi_seed_runs.csv", index=False)

    payload = {
        "baseline_config": BASELINE_CONFIG,
        "hyperparameter_experiments": [asdict(r) for r in records],
        "multi_seed": {
            "seeds": multi_seed_bundle["seeds"],
            "epochs": multi_seed_bundle["epochs"],
            "aggregated_curves": multi_seed_bundle["aggregated_curves"],
            "records": [asdict(r) for r in multi_seed_bundle["records"]],
        },
    }
    (out_dir / "fnn_experiments_full.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
