"""Unit and integration tests for Person 3 (Part C and Part E1)."""

from __future__ import annotations

import numpy as np
import torch

from person3.models.cnn import MNISTCNN
from person3.models.feedforward import FeedforwardNN, count_trainable_parameters
from person3.src.data_preparation import create_dataloaders, prepare_mnist_splits
from person3.src.evaluation import evaluate_on_test
from person3.src.training import set_seed, train_model


def test_combined_mnist_stratified_splits_and_formats() -> None:
    bundle = prepare_mnist_splits(seed=42)
    assert bundle.summary["total_samples"] == 70000
    assert bundle.summary["num_classes"] == 10
    assert bundle.summary["num_features_flat"] == 784
    assert bundle.summary["split_sizes"] == {"train": 49000, "val": 10500, "test": 10500}

    # Exact split index identity between flat and image representations
    assert bundle.X_train_flat.shape == (49000, 784)
    assert bundle.X_train_img.shape == (49000, 1, 28, 28)
    assert torch.allclose(bundle.X_train_flat[0], bundle.X_train_img[0].view(-1))
    assert torch.allclose(bundle.X_val_flat[0], bundle.X_val_img[0].view(-1))
    assert torch.allclose(bundle.X_test_flat[0], bundle.X_test_img[0].view(-1))

    # No overlap across splits
    train_set = set(bundle.train_idx.tolist())
    val_set = set(bundle.val_idx.tolist())
    test_set = set(bundle.test_idx.tolist())
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    # Normalized range [0, 1]
    assert float(bundle.X_train_flat.min()) >= 0.0
    assert float(bundle.X_train_flat.max()) <= 1.0

    # Stratified proportions close to overall dataset proportions
    total_dist = np.array([bundle.summary["total_class_distribution"][d] for d in range(10)], dtype=float)
    total_props = total_dist / total_dist.sum()
    for split_name in ("train", "val", "test"):
        split_dist = np.array(
            [bundle.summary["split_class_distributions"][split_name][d] for d in range(10)],
            dtype=float,
        )
        split_props = split_dist / split_dist.sum()
        assert np.allclose(split_props, total_props, atol=1e-3)


def test_feedforward_nn_configurability_and_param_count() -> None:
    model_kaiming = FeedforwardNN.from_uniform_width(num_hidden_layers=2, neurons_per_layer=128, init_method="kaiming")
    model_xavier = FeedforwardNN(input_dim=784, hidden_layers=[256, 128, 64], output_dim=10, init_method="xavier")

    expected_params = (784 * 128 + 128) + (128 * 128 + 128) + (128 * 10 + 10)
    assert model_kaiming.num_parameters() == expected_params
    assert count_trainable_parameters(model_kaiming) == expected_params

    x = torch.randn(8, 784)
    out = model_kaiming(x)
    assert out.shape == (8, 10)

    out_deep = model_xavier(x)
    assert out_deep.shape == (8, 10)


def test_cnn_architecture_and_param_count() -> None:
    cnn = MNISTCNN(num_classes=10, conv1_channels=32, conv2_channels=64, fc_hidden=128)
    expected_conv1 = (1 * 3 * 3 * 32) + 32
    expected_conv2 = (32 * 3 * 3 * 64) + 64
    expected_fc1 = (64 * 7 * 7 * 128) + 128
    expected_fc2 = (128 * 10) + 10
    assert cnn.num_parameters() == expected_conv1 + expected_conv2 + expected_fc1 + expected_fc2

    x = torch.randn(4, 1, 28, 28)
    logits = cnn(x)
    assert logits.shape == (4, 10)


def test_custom_training_loop_and_evaluation_smoke() -> None:
    bundle = prepare_mnist_splits(seed=42)
    set_seed(42)
    train_loader, val_loader, test_loader = create_dataloaders(bundle, batch_size=256, mode="flat", seed=42)
    model = FeedforwardNN.from_uniform_width(num_hidden_layers=2, neurons_per_layer=64)
    res = train_model(model, train_loader, val_loader, learning_rate=0.05, epochs=1, verbose=False)
    assert not res.diverged
    assert len(res.history["epoch"]) == 1
    assert 0.0 <= res.final_val_acc <= 1.0

    eval_res = evaluate_on_test(model, test_loader)
    assert eval_res["num_test_samples"] == 10500
    assert len(eval_res["per_class_accuracy"]) == 10
    assert np.asarray(eval_res["confusion_matrix"]).shape == (10, 10)
