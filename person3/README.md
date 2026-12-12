# Person 3 — Part C (Neural Networks) & Part E1 (CNN Implementation)

This directory contains **Person 3's isolated implementation** for Assignment 3:
- **Part C — Neural Networks (35 Marks)**: MNIST dataset preparation & exploration (`C1`), configurable PyTorch Feedforward Neural Network & custom training loop (`C2`), and multi-seed convergence analysis, one-at-a-time hyperparameter experiments, validation-based model selection, and held-out test evaluation (`C3`).
- **Part E1 — CNN Implementation (5 Marks)**: Standalone Convolutional Neural Network (`MNISTCNN`) trained on the exact same MNIST splits and baseline SGD configuration.

> **Scope Boundary**: Part E2 (CNN vs. Fully Connected comparative analysis and shifted-image experiments) is Person 2's responsibility and is intentionally excluded from `person3/`.

---

## Directory Structure

```text
person3/
├── data/                         # Downloaded MNIST raw/processed files (auto-fetched)
├── models/
│   ├── feedforward.py            # Configurable FeedforwardNN + Kaiming/Xavier init + param counter
│   └── cnn.py                    # Standalone MNISTCNN (2x Conv2d + ReLU + MaxPool2d + FC classifier)
├── src/
│   ├── data_preparation.py       # Combined 70k MNIST loader, [0,1] normalization, 70/15/15 stratified splits
│   ├── training.py               # Custom PyTorch SGD + CrossEntropyLoss training & validation loop
│   ├── experiments.py            # Multi-seed baseline & 1-factor-at-a-time hyperparameter runner
│   ├── evaluation.py             # Test set evaluation, confusion matrix, per-class acc, misclassifications
│   └── visualization.py          # All Matplotlib plots for C1, C3, and E1
├── notebooks/
│   ├── dataset_exploration.ipynb         # Part C1 notebook
│   ├── neural_network_experiments.ipynb  # Part C2 & C3 notebook
│   └── cnn_implementation.ipynb          # Part E1 notebook
├── outputs/
│   ├── checkpoints/              # Saved best validation checkpoints (.pt)
│   ├── metrics/                  # JSON & CSV summaries of all runs and test evaluations
│   └── plots/                    # Generated PNG figures (150 dpi)
├── tests/
│   └── test_person3.py           # Unit & integration tests
├── run_all.py                    # End-to-end CLI pipeline runner
├── requirements.txt              # Person 3 Python dependencies
└── README.md                     # This documentation file
```

---

## 1. Part C Overview (Neural Networks)

### Dataset Preparation and Splitting (`src/data_preparation.py`)
1. Downloads MNIST using `torchvision.datasets.MNIST` into `person3/data/`.
2. **Combines** the standard training (`60,000`) and testing (`10,000`) sets into a single pool of **`70,000` images** before splitting.
3. Normalizes pixel intensities from `[0, 255]` uint8 to `[0.0, 1.0]` float32 (`mean = 0.1309`, `std = 0.3084`, `80.86%` zero pixels).
4. Applies a fixed-seed (`seed = 42`) two-stage **stratified split** (`sklearn.model_selection.train_test_split`):
   - **Training**: `49,000` samples (70%)
   - **Validation**: `10,500` samples (15%)
   - **Testing**: `10,500` samples (15%)
5. Produces **both representations from identical split indices** so Part C and Part E1 use the exact same samples:
   - **Feedforward NN**: flattened `(N, 784)` vectors.
   - **CNN**: spatial `(N, 1, 28, 28)` tensors.
6. Builds PyTorch `DataLoader`s with `shuffle=True` (seeded `torch.Generator`) for training and `shuffle=False` for validation and testing.

### Feedforward Neural Network Architecture (`models/feedforward.py`)
- Implemented as `FeedforwardNN(nn.Module)`.
- Baseline structure: `Input (784) → Linear(784, 128) → ReLU → Linear(128, 128) → ReLU → Output Linear(128, 10)`.
- Configurable number of hidden layers (`num_hidden_layers` / `hidden_layers`), hidden widths (`neurons_per_layer`), and weight initialization (`"kaiming"`/`"he"` for ReLU hidden layers + Xavier for linear output logits, or `"xavier"`).
- Outputs **raw logits** directly into `nn.CrossEntropyLoss()` (no Softmax before loss).
- Baseline parameter count: **`118,282`** trainable parameters.

### Custom Training Loop (`src/training.py`)
Implements training from scratch in pure PyTorch (no high-level trainers):
1. `model.train()` during training epochs; `model.eval()` and `with torch.no_grad():` during validation.
2. Explicit `optimizer.zero_grad()`, forward pass `logits = model(inputs)`, `loss = criterion(logits, targets)`, `loss.backward()`, and `optimizer.step()`.
3. Tracks epoch-level training/validation loss, training/validation accuracy, and epoch duration.
4. Automatically selects CUDA GPU when available and falls back cleanly to CPU (`cpu` used in verified runs).
5. Handles non-finite loss gracefully (`diverged=True` with failure reason) without silently skipping configurations.

### Baseline Configuration
| Parameter | Value |
|---|---|
| Optimizer | `SGD` |
| Learning Rate | `0.01` |
| Loss Function | `CrossEntropyLoss` |
| Batch Size | `64` |
| Hidden Architecture | `2` hidden layers × `128` neurons (`ReLU`) |
| Weight Initialization | Kaiming/He normal (zero bias) |
| Epochs | `15` (FNN) / `10` (CNN) |
| Random Seed | `42` (plus `[42, 123, 456, 789, 2026]` for error-bar curves) |

---

## 2. Part E1 Overview (CNN Implementation)

### CNN Architecture (`models/cnn.py`)
- Implemented as `MNISTCNN(nn.Module)` accepting `1 × 28 × 28` images:
  - `Conv2d(1 → 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` (`28×28 → 14×14`)
  - `Conv2d(32 → 64, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2, 2)` (`14×14 → 7×7`)
  - `Flatten` (`3,136` features) → `Linear(3136 → 128)` → `ReLU` → `Linear(128 → 10)` raw logits.
- Uses Kaiming/He initialization on convolutional and hidden linear layers.
- Total trainable parameters: **`421,642`**.
- Trained with the identical custom training loop, identical `70/15/15` MNIST splits (`seed=42`), and baseline `SGD (lr=0.01, batch_size=64)` configuration.

---

## 3. Installation & Execution

### Install Dependencies
From the repository root (without modifying global project files):
```powershell
py -m pip install -r person3/requirements.txt
```

### Run Full Pipeline (CLI)
```powershell
py -m person3.run_all
```
This runs data preparation, multi-seed baseline runs, all 1-at-a-time hyperparameter sweeps, best FNN test evaluation, Part E1 CNN training/evaluation, and regenerates all plots and metrics.

### Run Notebooks
Launch Jupyter from the repository root or `person3/notebooks/` and execute in order:
1. `person3/notebooks/dataset_exploration.ipynb`
2. `person3/notebooks/neural_network_experiments.ipynb`
3. `person3/notebooks/cnn_implementation.ipynb`

Or execute headlessly:
```powershell
py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 person3/notebooks/dataset_exploration.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 person3/notebooks/neural_network_experiments.ipynb
py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 person3/notebooks/cnn_implementation.ipynb
```

### Run Tests
```powershell
py -m pytest person3/tests/test_person3.py -v
```

---

## 4. Where to Find Generated Outputs

- **Plots (`person3/outputs/plots/`)**:
  - Dataset Exploration (C1): `mnist_sample_images.png`, `mnist_class_distribution.png`, `mnist_pixel_intensity_and_mean_digits.png`
  - Baseline & Convergence (C3.A): `fnn_baseline_loss_curves.png`, `fnn_baseline_accuracy_curves.png`, `fnn_learning_curves_error_bars.png`, `fnn_convergence_analysis.png`
  - Hyperparameter Sweeps (C3.B): `hp_learning_rate_comparison.png`, `hp_batch_size_comparison.png`, `hp_num_layers_comparison.png`, `hp_neurons_per_layer_comparison.png`
  - Best FNN Evaluation (C3.C): `fnn_best_confusion_matrix.png`, `fnn_best_per_class_accuracy.png`, `fnn_best_misclassified_examples.png`
  - CNN Standalone (E1): `cnn_loss_curves.png`, `cnn_accuracy_curves.png`, `cnn_confusion_matrix.png`, `cnn_per_class_accuracy.png`, `cnn_misclassified_examples.png`
- **Metrics (`person3/outputs/metrics/`)**:
  - `mnist_dataset_summary.json`
  - `fnn_multi_seed_runs.csv`, `fnn_hyperparameter_experiments.csv`, `fnn_experiments_full.json`
  - `best_fnn_selection.json`, `best_fnn_test_evaluation.json`
  - `cnn_training_results.json`, `cnn_test_evaluation.json`
- **Checkpoints (`person3/outputs/checkpoints/`)**:
  - `best_fnn_checkpoint.pt`, `cnn_checkpoint.pt`

---

## 5. Final Experiment Results

### Multi-Seed Baseline Stability (5 Seeds: `[42, 123, 456, 789, 2026]`, 15 Epochs)
- **Final Training Accuracy (Mean ± Std)**: `96.08% ± 0.12%`
- **Best Validation Accuracy (Mean ± Std)**: `95.40% ± 0.10%`
- **Final Validation Loss (Mean ± Std)**: `0.1613 ± 0.0034`

### Hyperparameter Comparison Table (15 Epochs, Seed = 42)
| Experiment | Group | LR | Batch Size | Layers | Width | Params | Train Acc | Best Val Acc | Val Loss | Time (s) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `lr_0.001` | learning_rate | 0.001 | 64 | 2 | 128 | 118,282 | 89.92% | 89.30% | 0.3754 | 17.61 | completed |
| `lr_0.01` | learning_rate | 0.01 | 64 | 2 | 128 | 118,282 | 96.27% | 95.51% | 0.1554 | 17.33 | completed |
| **`lr_0.1`** | **learning_rate** | **0.1** | **64** | **2** | **128** | **118,282** | **99.72%** | **97.68%** | **0.0870** | **17.48** | **completed (Best)** |
| `lr_1.0` | learning_rate | 1.0 | 64 | 2 | 128 | 118,282 | 97.49% | 95.76% | 0.2043 | 17.14 | completed |
| `batch_size_16` | batch_size | 0.01 | 16 | 2 | 128 | 118,282 | 98.82% | 97.40% | 0.0928 | 42.15 | completed |
| `batch_size_32` | batch_size | 0.01 | 32 | 2 | 128 | 118,282 | 97.63% | 96.80% | 0.1143 | 25.14 | completed |
| `batch_size_64` | batch_size | 0.01 | 64 | 2 | 128 | 118,282 | 96.27% | 95.51% | 0.1554 | 17.65 | completed |
| `batch_size_128` | batch_size | 0.01 | 128 | 2 | 128 | 118,282 | 94.46% | 93.93% | 0.2130 | 13.70 | completed |
| `layers_2` | num_hidden_layers | 0.01 | 64 | 2 | 128 | 118,282 | 96.27% | 95.51% | 0.1554 | 17.33 | completed |
| `layers_3` | num_hidden_layers | 0.01 | 64 | 3 | 128 | 134,794 | 97.20% | 96.09% | 0.1285 | 19.03 | completed |
| `layers_4` | num_hidden_layers | 0.01 | 64 | 4 | 128 | 151,306 | 97.87% | 96.70% | 0.1141 | 20.19 | completed |
| `layers_5` | num_hidden_layers | 0.01 | 64 | 5 | 128 | 167,818 | 98.39% | 96.98% | 0.1067 | 22.10 | completed |
| `neurons_64` | neurons_per_layer | 0.01 | 64 | 2 | 64 | 55,050 | 95.78% | 95.10% | 0.1700 | 15.78 | completed |
| `neurons_128` | neurons_per_layer | 0.01 | 64 | 2 | 128 | 118,282 | 96.27% | 95.51% | 0.1554 | 16.91 | completed |
| `neurons_256` | neurons_per_layer | 0.01 | 64 | 2 | 256 | 269,322 | 96.61% | 95.70% | 0.1456 | 20.32 | completed |
| `neurons_512` | neurons_per_layer | 0.01 | 64 | 2 | 512 | 669,706 | 96.76% | 95.94% | 0.1407 | 26.70 | completed |

### Best FNN Test Evaluation (Selected via Validation Set: `lr_0.1`, Best Val Epoch 13)
- **Best Validation Accuracy**: `97.68%`
- **Final Held-Out Test Accuracy**: **`97.59%`** (`253` misclassified out of `10,500`, test loss `0.0806`)
- **Per-Class Test Accuracy**:
  - Digit `0`: `98.45%` | Digit `1`: `99.15%` | Digit `2`: `97.14%` | Digit `3`: `97.20%` | Digit `4`: `96.48%`
  - Digit `5`: `97.78%` | Digit `6`: `97.77%` | Digit `7`: `98.35%` | Digit `8`: `97.46%` | Digit `9`: `95.88%`

### Part E1 Standalone CNN Test Evaluation (`MNISTCNN`, 10 Epochs, Baseline SGD)
- **Trainable Parameters**: `421,642`
- **Total Training Time**: `127.97s` (~`12.8s/epoch` on CPU)
- **Best Validation Accuracy**: `98.28%` (epoch 10, val loss `0.0561`)
- **Final Held-Out Test Accuracy**: **`98.35%`** (`173` misclassified out of `10,500`, test loss `0.0515`)
- **Per-Class Test Accuracy**:
  - Digit `0`: `99.71%` | Digit `1`: `99.66%` | Digit `2`: `96.76%` | Digit `3`: `98.97%` | Digit `4`: `98.44%`
  - Digit `5`: `98.52%` | Digit `6`: `98.45%` | Digit `7`: `96.80%` | Digit `8`: `97.66%` | Digit `9`: `98.47%`

---

## 6. Key Observations & Model Limitations

1. **Learning Rate Sensitivity**: `0.001` underfits within 15 epochs (`89.30%` val acc), `0.01` converges smoothly (`95.51%`), `0.1` achieves the best FNN accuracy (`97.68%` val / `97.59%` test), while `1.0` causes step-size overshooting and oscillating validation loss (`0.2033` best val loss).
2. **Batch Size & Gradient Noise**: Smaller batches (`16`, `32`) yield substantially higher updates per epoch and regularizing gradient noise, reaching `97.40%` / `96.80%` validation accuracy at `lr=0.01`, at the cost of `2.4×` slower CPU epoch runtime compared to `batch_size=64`.
3. **Depth vs. Width**: Increasing depth (`2 → 5` layers, `+49.5k` params) yielded larger accuracy gains (`+1.47%` val acc) than aggressively widening 2 layers (`128 → 512`, `+551.4k` params, `+0.43%` val acc).
4. **Feedforward NN Limitations**: Flattening images discards 2D spatial topology, making the MLP sensitive to slight translations/rotations and prone to high-confidence errors on visually similar digits (`4 ↔ 9`, `3 ↔ 8`, `7 ↔ 9`). Without weight decay or dropout, `lr=0.1` begins mildly overfitting after epoch ~10 (`99.72%` train vs `97.68%` val).
5. **CNN Benefit**: Preserving `1 × 28 × 28` spatial structure via convolutional filters and pooling achieves `98.35%` test accuracy even under the un-tuned baseline `lr=0.01` in just 10 epochs.
