# DVB-S2 Deep Learning Channel Estimation

CNN and Residual CNN models for pilot-based channel estimation on
ITU-R-modeled DVB-S2 synthetic data, built on top of `preprocess.py`.

## Project structure

```
project/
├── preprocess.py              # (yours) loads/pads/normalizes the 8 MODCOD CSVs
├── config.py                  # shared hyperparameters (fairness requirement)
├── inference.py                # estimate_channel() for BER-simulation integration
├── models/
│   ├── layers.py               # MaskedGlobalAveragePooling1D (shared by both models)
│   ├── cnn.py                  # baseline CNN (~20K params)
│   └── residual_cnn.py         # Residual CNN (~257K params)
├── training/
│   ├── train_utils.py          # shared training loop, checkpointing, resume, plots
│   ├── train_cnn.py
│   └── train_rescnn.py
├── evaluation/
│   └── evaluate.py             # test-set metrics + comparison table
├── weights/                    # {model}_best_weights.h5, {model}_final.keras, ...
├── plots/                      # {model}_training_curves.png
├── logs/                       # training_history.csv, tensorboard/, model_comparison.csv
└── checkpoints/                # {model}/latest.keras, {model}/best.keras
```

## Setup

```bash
pip install tensorflow scikit-learn pandas numpy joblib matplotlib
```

## Usage

```bash
# 1. Preprocess the 8 MODCOD CSVs (your existing script)
python preprocess.py --data_dir /path/to/csvs --out_dir ./data_processed

# 2. Train both models (identical hyperparameters, different architecture)
python -m training.train_cnn
python -m training.train_rescnn

# 3. Evaluate and compare
python -m evaluation.evaluate
```

Training is resumable: if interrupted, re-running the same command picks up
from `checkpoints/{model}/latest.keras`, which stores the full model
**and** optimizer state (Adam's moment estimates included), plus the epoch
counter recovered from `training_history.csv`.

## Model architectures

Both models share:
- Same inputs: `pilots [MAX_NP, 3]` (re, im, mask) and `side [n_side_features_total]`
- Same `MaskedGlobalAveragePooling1D` pooling mechanism (ignores zero-padded
  pilot slots — see `models/layers.py` docstring)
- Same optimizer (Adam), batch size, LR schedule, loss (MSE) — all from `config.py`
- Same output: linear `Dense(2)` for `(h_real, h_imag)` in standardized space

**CNN** (`models/cnn.py`, ~19,922 params): 2 plain conv layers (32→64
filters, kernel 7→5) + masked pooling + a small dense side branch + a small
fusion head.

**Residual CNN** (`models/residual_cnn.py`, ~257,482 params): a stem conv
(3→64 channels) followed by 3 residual blocks (64→64→128→128 channels,
kernel 5→3→3) with skip connections (identity where channels match, a 1×1
projection where they don't), then the same masked pooling, a wider side
branch, and a deeper fusion head with more dropout.

The **only intentional architectural difference** is the residual
connections and added depth — everything else (pooling mechanism, training
config, loss) is identical, per the fairness requirement.

Exact parameter counts depend on `n_side_features_total` in your
`meta.json` (18 raw features + one one-hot column per MODCOD label found in
your CSVs); the counts above assume 8 MODCODs (26 total side features).

## Evaluation metrics

`evaluation/evaluate.py` reports, per model, on the held-out test set:
- **MSE, NMSE, RMSE, MAE** — in standardized target space (primary metrics)
- **Magnitude error, phase error** (MAE and RMSE) — in physical
  (de-standardized) channel space, derived from `h_real`/`h_imag` after
  `target_scaler.inverse_transform`. This is the evaluation-only use of
  magnitude/phase you specified — `htrue_mag`/`htrue_phase_rad` are never
  used as inputs or training targets.
- **Training time, inference time per sample, total parameters**

Results are written to `logs/model_comparison.csv`.

## BER-simulation integration

`inference.py` exposes:
- `prepare_inputs(pilot_re, pilot_im, pilot_mask, side_raw)` — applies the
  same padding/scaling as `preprocess.py` to new raw data
- `estimate_channel(pilots_scaled, side_scaled, model_name="cnn"|"rescnn")`
  — loads the best checkpoint and returns `(h_real, h_imag)` in physical
  units, ready to feed into a DVB-S2 receiver / BER simulation.

## Known assumptions (please confirm against your MATLAB generator)

- `channel_type` is intentionally excluded from model inputs (per your
  instruction).
- `htrue_mag` / `htrue_phase_rad` are used only in `evaluation/evaluate.py`,
  never as inputs or training targets.
- `b_gain`, `b_max`, `phi_rad` are treated as scalar side-info features only
  — their physical meaning wasn't required for preprocessing/model design,
  but flag it if my characterization of them (channel gain / backoff /
  residual phase) was inaccurate, since that could affect how you describe
  them in your thesis text.
