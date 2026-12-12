"""Person 3 — Custom PyTorch Training Loop (Part C2 & Part E1)."""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from person3.models.feedforward import count_trainable_parameters


@dataclass
class TrainingResult:
    """Structured record of a model's training and validation run."""

    history: Dict[str, List[float]]
    total_time: float
    best_epoch: int
    best_val_acc: float
    best_val_loss: float
    final_train_acc: float
    final_val_acc: float
    final_train_loss: float
    final_val_loss: float
    num_parameters: int
    device: str
    diverged: bool = False
    failure_reason: Optional[str] = None
    best_state_dict: Optional[Dict[str, torch.Tensor]] = field(default=None, repr=False)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Automatically select CUDA GPU when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_dataloader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate average loss and accuracy without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)
    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    learning_rate: float = 0.01,
    epochs: int = 15,
    device: Optional[torch.device] = None,
    verbose: bool = True,
    checkpoint_path: Optional[str | Path] = None,
    model_name: str = "Model",
) -> TrainingResult:
    """Train a PyTorch model using a custom SGD + CrossEntropy training loop."""
    target_device = device if device is not None else get_device()
    model = model.to(target_device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "epoch_time": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    diverged = False
    failure_reason: Optional[str] = None

    num_params = count_trainable_parameters(model)
    overall_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(target_device)
            targets = targets.to(target_device)

            # 1. Clear gradients before forward/backward pass
            optimizer.zero_grad()

            # 2. Forward pass (raw logits)
            logits = model(inputs)

            # 3. Cross-entropy loss calculation
            loss = criterion(logits, targets)
            loss_val = float(loss.item())

            if not math.isfinite(loss_val):
                diverged = True
                failure_reason = f"Non-finite training loss ({loss_val}) encountered at epoch {epoch}"
                break

            # 4. Backpropagation & gradient calculation via Autograd
            loss.backward()

            # 5. Optimizer parameter update
            optimizer.step()

            batch_size = targets.size(0)
            running_loss += loss_val * batch_size
            preds = logits.argmax(dim=1)
            running_correct += int((preds == targets).sum().item())
            running_samples += batch_size

        if diverged:
            if verbose:
                print(f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} -> DIVERGED: {failure_reason}")
            break

        train_loss = running_loss / max(running_samples, 1)
        train_acc = running_correct / max(running_samples, 1)

        # --- Validation Phase ---
        val_loss, val_acc = evaluate_dataloader(model, val_loader, criterion, target_device)
        epoch_time = time.perf_counter() - epoch_start

        if not math.isfinite(val_loss):
            diverged = True
            failure_reason = f"Non-finite validation loss ({val_loss}) encountered at epoch {epoch}"
            if verbose:
                print(f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} -> DIVERGED: {failure_reason}")
            break

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(epoch_time)

        if val_acc > best_val_acc or (math.isclose(val_acc, best_val_acc) and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        if verbose:
            print(
                f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}% | "
                f"Time: {epoch_time:.2f}s"
            )

    total_time = time.perf_counter() - overall_start

    if checkpoint_path is not None and best_state_dict is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state_dict, ckpt)

    if len(history["epoch"]) > 0:
        final_train_acc = history["train_acc"][-1]
        final_val_acc = history["val_acc"][-1]
        final_train_loss = history["train_loss"][-1]
        final_val_loss = history["val_loss"][-1]
    else:
        final_train_acc = float("nan")
        final_val_acc = float("nan")
        final_train_loss = float("nan")
        final_val_loss = float("nan")

    return TrainingResult(
        history=history,
        total_time=total_time,
        best_epoch=best_epoch,
        best_val_acc=best_val_acc if best_epoch > 0 else float("nan"),
        best_val_loss=best_val_loss if best_epoch > 0 else float("nan"),
        final_train_acc=final_train_acc,
        final_val_acc=final_val_acc,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        num_parameters=num_params,
        device=str(target_device),
        diverged=diverged,
        failure_reason=failure_reason,
        best_state_dict=best_state_dict,
    )
