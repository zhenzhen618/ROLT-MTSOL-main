# ROLT-MTSOL

## Appendix

The appendix of the paper can be accessed through **Appendix**.  
It only contains the proofs of the theorems and propositions used in the paper.

## Overview

**ROLT-MTSOL: Retrieval-augmented Orthogonal Landmark Transformer with Masked Teacher-Student Online Learning**

This project introduces **ROLT-MTSOL**, designed for **online spatio-temporal forecasting** in streaming settings with distribution shifts. In real-world streams, data arrive sequentially and patterns may drift over time. ROLT-MTSOL aims to balance **accuracy**, **stability**, and **efficiency** under bounded computation and memory.

- **ROLT (Backbone)**: a retrieval-augmented efficient backbone that augments the current context with relevant historical segments from a bounded replay memory.
- **LOLA (Attention)**: a numerically stable landmark-based attention mechanism for long key-value contexts. LOLA learns shared and approximately orthogonal landmarks to support efficient aggregation and reliable routing.
- **MTSOL (Online Learning)**: a masked teacher-student online learning scheme that combines masked supervision on recent partially labeled segments, replay on historical samples, and periodic teacher refresh to reduce forgetting and stabilize online updates.

Key highlights:

1. Retrieval augmentation with bounded memory for streaming forecasting.
2. Stable and efficient landmark-based attention with shared approximately orthogonal landmarks.
3. Masked teacher-student online learning to handle partial supervision and distribution shifts.

*(Note: Legacy per-dataset scripts, if any, are optional. We recommend using the unified entry script `scripts/run.py`.)*

## Prerequisites

- Python 3.10+
- PyTorch 2.1+ (CUDA optional)
- numpy
- pandas
- einops
- beartype
- scikit-learn

## Setup Instructions

1. **Install Python 3.10+** (if you haven't already).

2. **Create and activate a new conda environment** (optional but recommended):

   ```bash
   conda create -n rolt_mtsol python=3.10
   conda activate rolt_mtsol
   ```

3. **Install the required libraries**:

   ```bash
   pip install -r requirements.txt
   ```

   If you prefer conda for PyTorch (CUDA version depends on your GPU/driver):

   ```bash
   # Example (adjust cuda version if needed)
   conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
   ```

## Usage

1. Place your dataset under the `dataset/` folder (or use an absolute path via `--data_path`).

2. Run the unified script:

   ```bash
   python scripts/run.py
   ```

Example (ETTh2, pred_len=96):

```bash
python scripts/run.py \
  --dataset ETTh2 \
  --data_path "D:\PyCharm\Py_Projects\ROPT-MTSOL-main\dataset\ETTh2.csv" \
  --pred_len 96 \
  --lookback_len 96 \
  --dim 192 \
  --dim_head 32 \
  --heads 6 \
  --patch_len 24 \
  --patch_stride 12 \
  --num_landmarks 18 \
  --mem_topk 1 \
  --s_frac 0.05
```

## Hyperparameters

The hyperparameters are set via command-line arguments or a config file (e.g., `hyperparameter.txt`).

### Parameters

- `--dataset`: Dataset name (e.g., `ETTh2`, `PEMS04`, `Weather`, `Solar`, `CSI300`, `NASDAQ100`)
- `--data_path`: Path to the dataset file
- `--lookback_len`: Input sequence length (e.g., `96`)
- `--pred_len`: Forecast horizon (e.g., `96`)
- `--batch_size`: Batch size (e.g., `16`)
- `--train_epochs`: Number of epochs (e.g., `25`)
- `--dim`: Model dimension (e.g., `192`)
- `--dim_head`: Head dimension (e.g., `32`)
- `--heads`: Number of attention heads (e.g., `6`)
- `--patch_len`: Patch length (e.g., `24`)
- `--patch_stride`: Patch stride (e.g., `12`)
- `--num_landmarks`: Number of landmarks (e.g., `18`)
- `--mem_topk`: Top-k retrieval (e.g., `1`)
- `--s_frac`: Fraction of offsets sampled for masked supervision (e.g., `0.05`)
