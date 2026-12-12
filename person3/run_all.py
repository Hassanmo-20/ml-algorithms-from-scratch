"""Person 3 — End-to-End Runner for Part C (Neural Networks) and Part E1 (CNN)."""

from __future__ import annotations

import json
from pathlib import Path

from person3.models.cnn import MNISTCNN
from person3.models.feedforward import FeedforwardNN
from person3.src.data_preparation import DEFAULT_SEED, create_dataloaders, prepare_mnist_splits
from person3.src.evaluation import evaluate_on_test, save_evaluation_json
from person3.src.experiments import (
    BASELINE_CONFIG,
    DEFAULT_SEEDS,
    records_to_dataframe,
    run_all_hyperparameter_experiments,
    run_multi_seed_baseline,
    select_best_experiment,
    save_experiments,
)
from person3.src.training import get_device, set_seed, train_model
from person3.src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix_heatmap,
    plot_convergence_analysis,
    plot_hyperparameter_group,
    plot_learning_curves_with_error_bars,
    plot_misclassified_examples,
    plot_per_class_accuracy,
    plot_pixel_stats_and_mean_digits,
    plot_sample_mnist_images,
    plot_train_val_loss_and_accuracy,
)


PERSON3_ROOT = Path(__file__).resolve().parent
DATA_DIR = PERSON3_ROOT / "data"
PLOTS_DIR = PERSON3_ROOT / "outputs" / "plots"
METRICS_DIR = PERSON3_ROOT / "outputs" / "metrics"
CHECKPOINTS_DIR = PERSON3_ROOT / "outputs" / "checkpoints"


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # PART C1: Dataset Preparation & Exploration
    # ------------------------------------------------------------------
    print("\n=== Part C1: Preparing Combined Stratified MNIST Dataset ===")
    bundle = prepare_mnist_splits(data_dir=DATA_DIR, seed=DEFAULT_SEED)
    (METRICS_DIR / "mnist_dataset_summary.json").write_text(
        json.dumps(bundle.summary, indent=2),
        encoding="utf-8",
    )
    print(
        f"Total samples: {bundle.summary['total_samples']}, "
        f"Shape: {bundle.summary['image_shape']}, "
        f"Flat features: {bundle.summary['num_features_flat']}, "
        f"Splits: {bundle.summary['split_sizes']}"
    )

    plot_sample_mnist_images(bundle, PLOTS_DIR / "mnist_sample_images.png")
    plot_class_distribution(bundle, PLOTS_DIR / "mnist_class_distribution.png")
    plot_pixel_stats_and_mean_digits(bundle, PLOTS_DIR / "mnist_pixel_intensity_and_mean_digits.png")

    # ------------------------------------------------------------------
    # PART C2 & C3.A: Baseline Multi-Seed Runs & Convergence Plots
    # ------------------------------------------------------------------
    print("\n=== Part C2/C3.A: Running Baseline FNN Across Multiple Seeds ===")
    multi_seed_bundle = run_multi_seed_baseline(
        bundle=bundle,
        seeds=DEFAULT_SEEDS,
        epochs=BASELINE_CONFIG["epochs"],
        device=device,
        verbose=False,
    )
    baseline_seed42 = multi_seed_bundle["records"][0]
    print(
        f"Baseline (seed=42) -> Params: {baseline_seed42.num_parameters}, "
        f"Final Train Acc: {baseline_seed42.train_accuracy * 100:.2f}%, "
        f"Best Val Acc: {baseline_seed42.best_val_accuracy * 100:.2f}%"
    )

    plot_train_val_loss_and_accuracy(
        history=baseline_seed42.history,
        loss_path=PLOTS_DIR / "fnn_baseline_loss_curves.png",
        acc_path=PLOTS_DIR / "fnn_baseline_accuracy_curves.png",
        title_prefix="Baseline FNN (2x128, SGD, LR=0.01, BS=64)",
    )
    plot_learning_curves_with_error_bars(
        multi_seed_bundle=multi_seed_bundle,
        output_path=PLOTS_DIR / "fnn_learning_curves_error_bars.png",
    )
    plot_convergence_analysis(
        multi_seed_bundle=multi_seed_bundle,
        output_path=PLOTS_DIR / "fnn_convergence_analysis.png",
    )

    # ------------------------------------------------------------------
    # PART C3.B: Hyperparameter Sweeps (One Factor at a Time)
    # ------------------------------------------------------------------
    print("\n=== Part C3.B: Running One-at-a-Time Hyperparameter Experiments ===")
    hp_records = run_all_hyperparameter_experiments(
        bundle=bundle,
        epochs=BASELINE_CONFIG["epochs"],
        seed=DEFAULT_SEED,
        device=device,
        verbose=False,
    )
    save_experiments(hp_records, multi_seed_bundle, METRICS_DIR)

    df_hp = records_to_dataframe(hp_records)
    print("\nHyperparameter Comparison Summary:")
    print(
        df_hp[
            [
                "experiment_name",
                "group",
                "num_parameters",
                "train_accuracy",
                "best_val_accuracy",
                "val_loss",
                "training_time_sec",
                "status",
            ]
        ].to_string(index=False)
    )

    plot_hyperparameter_group(
        hp_records,
        group_name="learning_rate",
        param_attr="learning_rate",
        title_label="Learning Rate",
        output_path=PLOTS_DIR / "hp_learning_rate_comparison.png",
    )
    plot_hyperparameter_group(
        hp_records,
        group_name="batch_size",
        param_attr="batch_size",
        title_label="Batch Size",
        output_path=PLOTS_DIR / "hp_batch_size_comparison.png",
    )
    plot_hyperparameter_group(
        hp_records,
        group_name="num_hidden_layers",
        param_attr="num_hidden_layers",
        title_label="Number of Hidden Layers",
        output_path=PLOTS_DIR / "hp_num_layers_comparison.png",
    )
    plot_hyperparameter_group(
        hp_records,
        group_name="neurons_per_layer",
        param_attr="neurons_per_layer",
        title_label="Neurons Per Layer",
        output_path=PLOTS_DIR / "hp_neurons_per_layer_comparison.png",
    )

    # ------------------------------------------------------------------
    # PART C3.C: Best FNN Selection (Validation) & Final Test Evaluation
    # ------------------------------------------------------------------
    best_exp = select_best_experiment(hp_records)
    print(
        f"\n=== Part C3.C: Best Model Selected via Validation Set: {best_exp.experiment_name} "
        f"(Best Val Acc = {best_exp.best_val_accuracy * 100:.2f}%) ==="
    )

    set_seed(DEFAULT_SEED)
    train_loader_best, val_loader_best, test_loader_best = create_dataloaders(
        bundle=bundle,
        batch_size=best_exp.batch_size,
        mode="flat",
        seed=DEFAULT_SEED,
    )
    best_fnn = FeedforwardNN.from_uniform_width(
        num_hidden_layers=best_exp.num_hidden_layers,
        neurons_per_layer=best_exp.neurons_per_layer,
        init_method=best_exp.init_method,
    )
    best_fnn_result = train_model(
        model=best_fnn,
        train_loader=train_loader_best,
        val_loader=val_loader_best,
        learning_rate=best_exp.learning_rate,
        epochs=best_exp.epochs,
        device=device,
        verbose=True,
        checkpoint_path=CHECKPOINTS_DIR / "best_fnn_checkpoint.pt",
        model_name=f"BestFNN({best_exp.experiment_name})",
    )
    if best_fnn_result.best_state_dict is not None:
        best_fnn.load_state_dict(best_fnn_result.best_state_dict)

    fnn_test_eval = evaluate_on_test(best_fnn, test_loader_best, device=device)
    fnn_test_eval_payload = {
        "selected_experiment": best_exp.experiment_name,
        "hyperparameters": {
            "learning_rate": best_exp.learning_rate,
            "batch_size": best_exp.batch_size,
            "num_hidden_layers": best_exp.num_hidden_layers,
            "neurons_per_layer": best_exp.neurons_per_layer,
            "epochs": best_exp.epochs,
            "init_method": best_exp.init_method,
            "optimizer": best_exp.optimizer,
            "seed": best_exp.seed,
        },
        "num_parameters": best_fnn_result.num_parameters,
        "best_val_epoch": best_fnn_result.best_epoch,
        "best_val_accuracy": best_fnn_result.best_val_acc,
        "training_time_sec": best_fnn_result.total_time,
    }
    (METRICS_DIR / "best_fnn_selection.json").write_text(
        json.dumps(fnn_test_eval_payload, indent=2),
        encoding="utf-8",
    )
    save_evaluation_json(fnn_test_eval, METRICS_DIR / "best_fnn_test_evaluation.json")
    print(f"Best FNN Final Test Accuracy: {fnn_test_eval['test_accuracy'] * 100:.2f}%")

    plot_confusion_matrix_heatmap(
        fnn_test_eval["confusion_matrix"],
        PLOTS_DIR / "fnn_best_confusion_matrix.png",
        title=f"Best FNN ({best_exp.experiment_name}) — Test Confusion Matrix",
    )
    plot_per_class_accuracy(
        fnn_test_eval["per_class_accuracy"],
        PLOTS_DIR / "fnn_best_per_class_accuracy.png",
        title=f"Best FNN ({best_exp.experiment_name}) — Per-Class Test Accuracy",
    )
    plot_misclassified_examples(
        fnn_test_eval["misclassified_examples"],
        PLOTS_DIR / "fnn_best_misclassified_examples.png",
        title=f"Best FNN ({best_exp.experiment_name}) — Misclassified Test Examples",
    )

    # ------------------------------------------------------------------
    # PART E1: Standalone CNN Implementation & Evaluation
    # ------------------------------------------------------------------
    print("\n=== Part E1: Training Standalone CNN on Identical MNIST Splits ===")
    cnn_epochs = 10
    set_seed(DEFAULT_SEED)
    cnn_train_loader, cnn_val_loader, cnn_test_loader = create_dataloaders(
        bundle=bundle,
        batch_size=BASELINE_CONFIG["batch_size"],
        mode="image",
        seed=DEFAULT_SEED,
    )
    cnn_model = MNISTCNN(
        num_classes=10,
        conv1_channels=32,
        conv2_channels=64,
        fc_hidden=128,
        init_method="kaiming",
    )
    print(f"CNN Trainable Parameters: {cnn_model.num_parameters():,}")
    cnn_result = train_model(
        model=cnn_model,
        train_loader=cnn_train_loader,
        val_loader=cnn_val_loader,
        learning_rate=BASELINE_CONFIG["learning_rate"],
        epochs=cnn_epochs,
        device=device,
        verbose=True,
        checkpoint_path=CHECKPOINTS_DIR / "cnn_checkpoint.pt",
        model_name="PartE1-CNN",
    )
    if cnn_result.best_state_dict is not None:
        cnn_model.load_state_dict(cnn_result.best_state_dict)

    cnn_test_eval = evaluate_on_test(cnn_model, cnn_test_loader, device=device)
    save_evaluation_json(cnn_test_eval, METRICS_DIR / "cnn_test_evaluation.json")

    cnn_summary = {
        "architecture": {
            "input_shape": [1, 28, 28],
            "conv1": "Conv2d(1->32, k=3, pad=1) + ReLU + MaxPool2d(2)",
            "conv2": "Conv2d(32->64, k=3, pad=1) + ReLU + MaxPool2d(2)",
            "classifier": "Flatten(3136) -> Linear(3136->128) + ReLU -> Linear(128->10)",
            "init_method": "kaiming",
        },
        "training_config": {
            "optimizer": "SGD",
            "learning_rate": BASELINE_CONFIG["learning_rate"],
            "batch_size": BASELINE_CONFIG["batch_size"],
            "epochs": cnn_epochs,
            "seed": DEFAULT_SEED,
            "loss_function": "CrossEntropyLoss",
        },
        "num_parameters": cnn_result.num_parameters,
        "total_training_time_sec": cnn_result.total_time,
        "best_epoch": cnn_result.best_epoch,
        "best_val_accuracy": cnn_result.best_val_acc,
        "best_val_loss": cnn_result.best_val_loss,
        "final_train_accuracy": cnn_result.final_train_acc,
        "final_val_accuracy": cnn_result.final_val_acc,
        "test_accuracy": cnn_test_eval["test_accuracy"],
        "test_loss": cnn_test_eval["test_loss"],
        "history": cnn_result.history,
    }
    (METRICS_DIR / "cnn_training_results.json").write_text(
        json.dumps(cnn_summary, indent=2),
        encoding="utf-8",
    )
    print(f"CNN Standalone Final Test Accuracy: {cnn_test_eval['test_accuracy'] * 100:.2f}%")

    plot_train_val_loss_and_accuracy(
        history=cnn_result.history,
        loss_path=PLOTS_DIR / "cnn_loss_curves.png",
        acc_path=PLOTS_DIR / "cnn_accuracy_curves.png",
        title_prefix="Part E1 CNN (SGD, LR=0.01, BS=64)",
    )
    plot_confusion_matrix_heatmap(
        cnn_test_eval["confusion_matrix"],
        PLOTS_DIR / "cnn_confusion_matrix.png",
        title="Part E1 CNN — Standalone Test Confusion Matrix",
    )
    plot_per_class_accuracy(
        cnn_test_eval["per_class_accuracy"],
        PLOTS_DIR / "cnn_per_class_accuracy.png",
        title="Part E1 CNN — Per-Class Test Accuracy",
    )
    plot_misclassified_examples(
        cnn_test_eval["misclassified_examples"],
        PLOTS_DIR / "cnn_misclassified_examples.png",
        title="Part E1 CNN — Misclassified Test Examples",
    )
    print("\nAll Person 3 experiments, evaluations, and plots completed successfully!")


if __name__ == "__main__":
    main()
