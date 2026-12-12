"""Person 3 — Model evaluation, confusion matrix, per-class accuracy, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from person3.src.training import get_device


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
    max_misclassified: int = 25,
) -> Dict[str, Any]:
    """Evaluate a trained model on the held-out test DataLoader."""
    target_device = device if device is not None else get_device()
    model = model.to(target_device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0

    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    misclassified_records: List[Dict[str, Any]] = []

    sample_offset = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs_dev = inputs.to(target_device)
            targets_dev = targets.to(target_device)

            logits = model(inputs_dev)
            loss = criterion(logits, targets_dev)

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            batch_size = targets_dev.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds_np = preds.cpu().numpy()
            targets_np = targets_dev.cpu().numpy()
            probs_np = probs.cpu().numpy()
            inputs_np = inputs.cpu().numpy()

            all_preds.append(preds_np)
            all_targets.append(targets_np)
            all_probs.append(probs_np)

            # Collect misclassified sample details for error analysis
            mismatch_indices = np.where(preds_np != targets_np)[0]
            for local_idx in mismatch_indices:
                img_arr = inputs_np[local_idx]
                if img_arr.ndim == 1:
                    img_2d = img_arr.reshape(28, 28)
                elif img_arr.ndim == 3:
                    img_2d = img_arr[0]
                else:
                    img_2d = img_arr

                true_cls = int(targets_np[local_idx])
                pred_cls = int(preds_np[local_idx])
                misclassified_records.append(
                    {
                        "test_index": int(sample_offset + local_idx),
                        "true_label": true_cls,
                        "pred_label": pred_cls,
                        "pred_confidence": float(probs_np[local_idx, pred_cls]),
                        "true_prob": float(probs_np[local_idx, true_cls]),
                        "image": img_2d,
                    }
                )

            sample_offset += batch_size

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)

    test_loss = total_loss / max(total_samples, 1)
    test_acc = float(np.mean(y_true == y_pred))

    labels = list(range(10))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_accuracy: Dict[int, float] = {}
    for cls in labels:
        cls_mask = y_true == cls
        per_class_accuracy[cls] = float(np.mean(y_pred[cls_mask] == cls)) if np.any(cls_mask) else 0.0

    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    # Sort misclassified examples by highest confidence in the wrong prediction for clear visualization
    misclassified_sorted = sorted(
        misclassified_records,
        key=lambda r: r["pred_confidence"],
        reverse=True,
    )

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "num_test_samples": int(total_samples),
        "num_misclassified": int(len(misclassified_records)),
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": per_class_accuracy,
        "classification_report": report,
        "misclassified_examples": misclassified_sorted[:max_misclassified],
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
    }


def save_evaluation_json(eval_result: Dict[str, Any], output_path: str | Path) -> None:
    """Persist JSON-serializable evaluation summary (without large raw arrays)."""
    serializable = {
        "test_loss": eval_result["test_loss"],
        "test_accuracy": eval_result["test_accuracy"],
        "num_test_samples": eval_result["num_test_samples"],
        "num_misclassified": eval_result["num_misclassified"],
        "confusion_matrix": eval_result["confusion_matrix"],
        "per_class_accuracy": {str(k): v for k, v in eval_result["per_class_accuracy"].items()},
        "classification_report": eval_result["classification_report"],
        "sample_misclassified_metadata": [
            {
                "test_index": rec["test_index"],
                "true_label": rec["true_label"],
                "pred_label": rec["pred_label"],
                "pred_confidence": rec["pred_confidence"],
                "true_prob": rec["true_prob"],
            }
            for rec in eval_result["misclassified_examples"]
        ],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
