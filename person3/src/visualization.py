"""Person 3 — Matplotlib Visualization Utilities for Part C and Part E1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

from person3.src.data_preparation import MNISTDataBundle
from person3.src.experiments import ExperimentRecord


def _prepare_plot_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def plot_sample_mnist_images(
    bundle: MNISTDataBundle,
    output_path: str | Path,
    samples_per_digit: int = 2,
) -> Path:
    """Plot a grid of sample MNIST training images with digit labels."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    X_train = bundle.X_train_img.numpy()
    y_train = bundle.y_train.numpy()

    fig, axes = plt.subplots(samples_per_digit, 10, figsize=(13, 3.2))
    for digit in range(10):
        indices = np.where(y_train == digit)[0][:samples_per_digit]
        for row_idx, sample_idx in enumerate(indices):
            ax = axes[row_idx, digit] if samples_per_digit > 1 else axes[digit]
            ax.imshow(X_train[sample_idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(f"Label: {digit}", fontsize=9)
            ax.axis("off")

    fig.suptitle("Sample MNIST Handwritten Digits (Normalized to [0, 1])", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_class_distribution(bundle: MNISTDataBundle, output_path: str | Path) -> Path:
    """Plot total class counts and stratified split proportions for digits 0-9."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)
    summary = bundle.summary
    digits = list(range(10))

    total_counts = [summary["total_class_distribution"][d] for d in digits]
    train_counts = [summary["split_class_distributions"]["train"][d] for d in digits]
    val_counts = [summary["split_class_distributions"]["val"][d] for d in digits]
    test_counts = [summary["split_class_distributions"]["test"][d] for d in digits]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    bars = ax1.bar(digits, total_counts, color="#2b6cb0", edgecolor="#1a365d")
    ax1.set_title("Combined MNIST Class Distribution (N = 70,000)", fontweight="bold")
    ax1.set_xlabel("Digit Class")
    ax1.set_ylabel("Sample Count")
    ax1.set_xticks(digits)
    for bar, count in zip(bars, total_counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, count + 80, str(count), ha="center", va="bottom", fontsize=8)

    width = 0.26
    x = np.arange(len(digits))
    train_pct = [100.0 * c / summary["split_sizes"]["train"] for c in train_counts]
    val_pct = [100.0 * c / summary["split_sizes"]["val"] for c in val_counts]
    test_pct = [100.0 * c / summary["split_sizes"]["test"] for c in test_counts]

    ax2.bar(x - width, train_pct, width=width, label="Train (70%)", color="#2f855a")
    ax2.bar(x, val_pct, width=width, label="Validation (15%)", color="#d69e2e")
    ax2.bar(x + width, test_pct, width=width, label="Test (15%)", color="#c53030")
    ax2.set_title("Stratified Split Class Proportions (%)", fontweight="bold")
    ax2.set_xlabel("Digit Class")
    ax2.set_ylabel("Percentage within Split (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(digits)
    ax2.set_ylim(0, max(train_pct + val_pct + test_pct) * 1.24)
    ax2.legend(ncol=3, loc="upper center")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pixel_stats_and_mean_digits(bundle: MNISTDataBundle, output_path: str | Path) -> Path:
    """Plot pixel intensity distribution and mean image per digit (0-9)."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    X_train = bundle.X_train_img.numpy()[:, 0]
    y_train = bundle.y_train.numpy()

    fig = plt.figure(figsize=(13, 4.8))
    gs = fig.add_gridspec(2, 6, width_ratios=[2.2, 1, 1, 1, 1, 1])

    ax_hist = fig.add_subplot(gs[:, 0])
    nonzero_pixels = X_train[X_train > 0.0]
    ax_hist.hist(nonzero_pixels, bins=30, color="#4c51bf", alpha=0.85, edgecolor="white")
    ax_hist.set_title("Non-Zero Pixel Intensity Distribution", fontweight="bold")
    ax_hist.set_xlabel("Normalized Pixel Value [0, 1]")
    ax_hist.set_ylabel("Frequency")
    ax_hist.text(
        0.95,
        0.95,
        f"Zero pixels: {bundle.summary['zero_pixel_fraction'] * 100:.1f}%\n"
        f"Mean: {bundle.summary['pixel_mean']:.3f}\n"
        f"Std: {bundle.summary['pixel_std']:.3f}",
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )

    for digit in range(10):
        r = digit // 5
        c = (digit % 5) + 1
        ax = fig.add_subplot(gs[r, c])
        mean_img = X_train[y_train == digit].mean(axis=0)
        ax.imshow(mean_img, cmap="inferno", vmin=0.0, vmax=1.0)
        ax.set_title(f"Mean '{digit}'", fontsize=9)
        ax.axis("off")

    fig.suptitle("MNIST Exploratory Statistics & Mean Digit Prototypes", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_train_val_loss_and_accuracy(
    history: Dict[str, List[float]],
    loss_path: str | Path,
    acc_path: str | Path,
    title_prefix: str = "Baseline FNN (SGD, LR=0.01, BS=64)",
) -> tuple[Path, Path]:
    """Generate separate Training vs Validation Loss and Accuracy plots."""
    _apply_clean_style()
    epochs = history["epoch"]

    p_loss = _prepare_plot_path(loss_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Training Loss", color="#2b6cb0")
    ax.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Validation Loss", color="#dd6b20")
    ax.set_title(f"{title_prefix} — Training vs Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p_loss, dpi=150, bbox_inches="tight")
    plt.close(fig)

    p_acc = _prepare_plot_path(acc_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(
        epochs,
        [a * 100 for a in history["train_acc"]],
        marker="o",
        linewidth=2,
        label="Training Accuracy",
        color="#2f855a",
    )
    ax.plot(
        epochs,
        [a * 100 for a in history["val_acc"]],
        marker="s",
        linewidth=2,
        label="Validation Accuracy",
        color="#c53030",
    )
    ax.set_title(f"{title_prefix} — Training vs Validation Accuracy", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p_acc, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return p_loss, p_acc


def plot_learning_curves_with_error_bars(
    multi_seed_bundle: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot Mean ± Standard Deviation learning curves across multiple random seeds."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    epochs = np.array(multi_seed_bundle["epochs"])
    agg = multi_seed_bundle["aggregated_curves"]
    seeds = multi_seed_bundle["seeds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    for key, label, color in [
        ("train_loss", "Train Loss (Mean ± Std)", "#2b6cb0"),
        ("val_loss", "Val Loss (Mean ± Std)", "#dd6b20"),
    ]:
        mean = np.array(agg[key]["mean"])
        std = np.array(agg[key]["std"])
        ax1.errorbar(epochs, mean, yerr=std, marker="o", capsize=3, linewidth=2, label=label, color=color)
        ax1.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

    ax1.set_title(f"Loss Curves Across {len(seeds)} Seeds {seeds}", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xticks(epochs)
    ax1.legend()

    for key, label, color in [
        ("train_acc", "Train Accuracy (Mean ± Std)", "#2f855a"),
        ("val_acc", "Val Accuracy (Mean ± Std)", "#c53030"),
    ]:
        mean = np.array(agg[key]["mean"]) * 100.0
        std = np.array(agg[key]["std"]) * 100.0
        ax2.errorbar(epochs, mean, yerr=std, marker="o", capsize=3, linewidth=2, label=label, color=color)
        ax2.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

    ax2.set_title(f"Accuracy Curves Across {len(seeds)} Seeds {seeds}", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(epochs)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_convergence_analysis(
    multi_seed_bundle: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Plot epoch-over-epoch loss reduction and generalization gap to analyze convergence."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    epochs = np.array(multi_seed_bundle["epochs"])
    agg = multi_seed_bundle["aggregated_curves"]

    train_loss = np.array(agg["train_loss"]["mean"])
    val_loss = np.array(agg["val_loss"]["mean"])
    train_acc = np.array(agg["train_acc"]["mean"]) * 100.0
    val_acc = np.array(agg["val_acc"]["mean"]) * 100.0

    val_loss_delta = np.diff(val_loss, prepend=val_loss[0])
    acc_gap = train_acc - val_acc

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.bar(epochs[1:], -val_loss_delta[1:], color="#3182ce", alpha=0.85, label="Val Loss Reduction (-Δ Loss)")
    ax1.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_title("Convergence Rate: Epoch-to-Epoch Val Loss Drop", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss Improvement")
    ax1.set_xticks(epochs[1:])
    ax1.legend()

    ax2.plot(epochs, acc_gap, marker="o", color="#805ad5", linewidth=2, label="Train Acc − Val Acc (%)")
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_title("Generalization Gap Over Training", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy Gap (percentage points)")
    ax2.set_xticks(epochs)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hyperparameter_group(
    records: Sequence[ExperimentRecord],
    group_name: str,
    param_attr: str,
    title_label: str,
    output_path: str | Path,
) -> Path:
    """Plot validation learning curves and final train/val accuracy for one hyperparameter sweep."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    subset = [r for r in records if r.group == group_name]
    colors = ["#2b6cb0", "#2f855a", "#dd6b20", "#9b2c2c", "#6b46c1"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    x_labels: List[str] = []
    train_accs: List[float] = []
    val_accs: List[float] = []
    times: List[float] = []

    for idx, rec in enumerate(subset):
        val = getattr(rec, param_attr)
        label = f"{val}"
        x_labels.append(label)
        color = colors[idx % len(colors)]

        if len(rec.history["epoch"]) > 0:
            ax1.plot(
                rec.history["epoch"],
                rec.history["val_loss"],
                marker="o",
                linewidth=1.8,
                label=f"{param_attr}={label}" + (" (diverged)" if rec.status == "diverged" else ""),
                color=color,
            )
            ax2.plot(
                rec.history["epoch"],
                [a * 100 for a in rec.history["val_acc"]],
                marker="o",
                linewidth=1.8,
                label=f"{param_attr}={label}",
                color=color,
            )

        train_accs.append(rec.train_accuracy * 100.0 if np.isfinite(rec.train_accuracy) else 0.0)
        val_accs.append(rec.best_val_accuracy * 100.0 if np.isfinite(rec.best_val_accuracy) else 0.0)
        times.append(rec.training_time_sec)

    ax1.set_title(f"{title_label}: Validation Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss")
    ax1.legend(fontsize=8)

    ax2.set_title(f"{title_label}: Validation Accuracy", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.legend(fontsize=8)

    x = np.arange(len(x_labels))
    width = 0.36
    ax3.bar(x - width / 2, train_accs, width=width, label="Final Train Acc", color="#4299e1")
    ax3.bar(x + width / 2, val_accs, width=width, label="Best Val Acc", color="#48bb78")
    ax3.set_title(f"{title_label}: Final Performance", fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels)
    ax3.set_xlabel(title_label)
    ax3.set_ylabel("Accuracy (%)")
    valid_vals = [v for v in train_accs + val_accs if v > 0]
    y_min = max(0.0, min(valid_vals) - 4.0) if valid_vals else 0.0
    ax3.set_ylim(y_min, 102.5)
    for idx, (va, rec) in enumerate(zip(val_accs, subset)):
        txt = "DIVERGED" if rec.status == "diverged" else f"{va:.2f}%"
        ax3.text(x[idx] + width / 2 + 0.04, va + 0.35, txt, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax3.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix_heatmap(
    cm: np.ndarray | List[List[int]],
    output_path: str | Path,
    title: str = "Confusion Matrix on Held-Out Test Set",
) -> Path:
    """Plot a 10x10 MNIST confusion matrix with cell counts."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)
    cm_arr = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = list(range(10))
    ax.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted Digit",
        ylabel="True Digit",
        title=title,
    )
    ax.grid(False)

    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_per_class_accuracy(
    per_class_acc: Dict[int, float],
    output_path: str | Path,
    title: str = "Per-Class Test Accuracy (Digits 0–9)",
) -> Path:
    """Plot per-digit test accuracy bar chart."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    digits = list(range(10))
    accs = [per_class_acc[d] * 100.0 for d in digits]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.bar(digits, accs, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(digits)
    ax.set_ylim(max(0.0, min(accs) - 5.0), 101.0)

    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_misclassified_examples(
    misclassified_examples: Sequence[Dict[str, Any]],
    output_path: str | Path,
    title: str = "Misclassified Test Examples (True vs Predicted)",
    max_items: int = 16,
) -> Path:
    """Visualize a grid of misclassified MNIST digits with true/predicted labels and confidence."""
    _apply_clean_style()
    path = _prepare_plot_path(output_path)

    items = list(misclassified_examples)[:max_items]
    n_items = len(items)
    if n_items == 0:
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.text(0.5, 0.5, "No misclassified examples.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    cols = 4
    rows = int(np.ceil(n_items / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10.5, 2.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < n_items:
            rec = items[idx]
            ax.imshow(rec["image"], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(
                f"True: {rec['true_label']} | Pred: {rec['pred_label']}\n"
                f"Conf: {rec['pred_confidence'] * 100:.1f}%",
                fontsize=9,
                color="#9b2c2c",
            )
        ax.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
