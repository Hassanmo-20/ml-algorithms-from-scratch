"""Person 3 — Dataset preparation and stratified splitting for MNIST."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


DEFAULT_SEED = 42
PERSON3_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PERSON3_ROOT / "data"


@dataclass
class MNISTDataBundle:
    """Container holding identical stratified splits in both flat and spatial formats."""

    X_train_flat: torch.Tensor
    X_val_flat: torch.Tensor
    X_test_flat: torch.Tensor
    X_train_img: torch.Tensor
    X_val_img: torch.Tensor
    X_test_img: torch.Tensor
    y_train: torch.Tensor
    y_val: torch.Tensor
    y_test: torch.Tensor
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    summary: Dict[str, object]


def load_combined_mnist(data_dir: str | Path | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Download MNIST and combine standard train (60k) and test (10k) sets before splitting."""
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    root.mkdir(parents=True, exist_ok=True)

    train_raw = datasets.MNIST(root=str(root), train=True, download=True)
    test_raw = datasets.MNIST(root=str(root), train=False, download=True)

    # Combine raw uint8 images and integer targets into a unified 70,000-sample pool
    train_images = train_raw.data.numpy()
    test_images = test_raw.data.numpy()
    train_targets = train_raw.targets.numpy()
    test_targets = test_raw.targets.numpy()

    images = np.concatenate([train_images, test_images], axis=0)
    targets = np.concatenate([train_targets, test_targets], axis=0).astype(np.int64)
    return images, targets


def compute_dataset_summary(
    images_norm: np.ndarray,
    targets: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, object]:
    """Compute exploratory statistics for the combined MNIST dataset and its splits."""
    num_samples, height, width = images_norm.shape
    classes, total_counts = np.unique(targets, return_counts=True)

    def _dist(arr: np.ndarray) -> Dict[int, int]:
        u, c = np.unique(arr, return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}

    return {
        "total_samples": int(num_samples),
        "image_shape": (1, int(height), int(width)),
        "raw_image_dimensions": (int(height), int(width)),
        "num_features_flat": int(height * width),
        "num_classes": int(len(classes)),
        "classes": [int(c) for c in classes],
        "pixel_min": float(images_norm.min()),
        "pixel_max": float(images_norm.max()),
        "pixel_mean": float(images_norm.mean()),
        "pixel_std": float(images_norm.std()),
        "zero_pixel_fraction": float(np.mean(images_norm == 0.0)),
        "total_class_distribution": {int(k): int(v) for k, v in zip(classes, total_counts)},
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "split_class_distributions": {
            "train": _dist(y_train),
            "val": _dist(y_val),
            "test": _dist(y_test),
        },
    }


def prepare_mnist_splits(
    data_dir: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> MNISTDataBundle:
    """Load, normalize to [0, 1], and stratified-split MNIST into 70/15/15 train/val/test."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    images_raw, targets = load_combined_mnist(data_dir=data_dir)

    # Normalize uint8 pixel values [0, 255] into float32 [0.0, 1.0]
    images_norm = images_raw.astype(np.float32) / 255.0

    # Split sample indices once using stratification so FNN and CNN share exact splits
    indices = np.arange(len(targets))
    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        stratify=targets,
        random_state=seed,
    )
    relative_test_ratio = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        stratify=targets[temp_idx],
        random_state=seed,
    )

    # Create both flattened (N, 784) and spatial (N, 1, 28, 28) views from identical indices
    images_flat = images_norm.reshape(len(images_norm), -1)
    images_spatial = images_norm[:, np.newaxis, :, :]

    X_train_flat = torch.from_numpy(images_flat[train_idx].copy())
    X_val_flat = torch.from_numpy(images_flat[val_idx].copy())
    X_test_flat = torch.from_numpy(images_flat[test_idx].copy())

    X_train_img = torch.from_numpy(images_spatial[train_idx].copy())
    X_val_img = torch.from_numpy(images_spatial[val_idx].copy())
    X_test_img = torch.from_numpy(images_spatial[test_idx].copy())

    y_train = torch.from_numpy(targets[train_idx].copy())
    y_val = torch.from_numpy(targets[val_idx].copy())
    y_test = torch.from_numpy(targets[test_idx].copy())

    summary = compute_dataset_summary(
        images_norm=images_norm,
        targets=targets,
        y_train=targets[train_idx],
        y_val=targets[val_idx],
        y_test=targets[test_idx],
    )

    return MNISTDataBundle(
        X_train_flat=X_train_flat,
        X_val_flat=X_val_flat,
        X_test_flat=X_test_flat,
        X_train_img=X_train_img,
        X_val_img=X_val_img,
        X_test_img=X_test_img,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        summary=summary,
    )


def create_dataloaders(
    bundle: MNISTDataBundle,
    batch_size: int = 64,
    mode: str = "flat",
    seed: int = DEFAULT_SEED,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train (shuffled), val (unshuffled), and test (unshuffled) DataLoaders."""
    if mode == "flat":
        train_x, val_x, test_x = bundle.X_train_flat, bundle.X_val_flat, bundle.X_test_flat
    elif mode == "image":
        train_x, val_x, test_x = bundle.X_train_img, bundle.X_val_img, bundle.X_test_img
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'flat' or 'image'.")

    train_ds = TensorDataset(train_x, bundle.y_train)
    val_ds = TensorDataset(val_x, bundle.y_val)
    test_ds = TensorDataset(test_x, bundle.y_test)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader
