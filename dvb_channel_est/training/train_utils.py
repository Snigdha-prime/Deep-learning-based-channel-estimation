"""
training/train_utils.py
========================
Shared training pipeline for both the CNN and the Residual CNN.
training/train_cnn.py and training/train_rescnn.py both call
`run_training()` from this module with identical hyperparameters (imported
from config.py), so the ONLY thing that differs between the two runs is the
model-building function passed in — i.e. the architecture itself. This is
what keeps the comparison fair, per thesis requirement.

Artifacts produced per model (model_name = "cnn" or "rescnn"):
    checkpoints/{model_name}/latest.keras   - full model + optimizer state,
                                               overwritten every epoch (crash-safe resume)
    checkpoints/{model_name}/best.keras     - full model, best val_loss so far
    weights/{model_name}_best_weights.h5    - weights-only, best val_loss (for BER sim)
    weights/{model_name}_final.keras        - full model at end of training
    weights/{model_name}_final_weights.h5   - weights-only at end of training
    logs/{model_name}/training_history.csv  - per-epoch loss/metrics/lr
    logs/{model_name}/tensorboard/          - TensorBoard event files
    logs/{model_name}/train_time_sec.json   - wall-clock training time
    plots/{model_name}_training_curves.png  - loss / MSE / MAE / LR curves
"""
import os
import sys
import json
import time
import random
from typing import Callable

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.layers import MaskedGlobalAveragePooling1D


def set_seeds(seed: int = config.SEED) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_split(data_dir: str, split: str) -> dict:
    """Load one of train/val/test.npz produced by preprocess.py."""
    path = os.path.join(data_dir, f"{split}.npz")
    d = np.load(path)
    return {"pilots": d["pilots"], "side": d["side"], "targets": d["targets"]}


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "meta.json")) as f:
        return json.load(f)


def _resume_epoch(history_csv_path: str) -> int:
    """
    Determine which epoch to resume from, based on an existing history CSV.
    Keras's `epoch` column in CSVLogger is 0-indexed, so resuming means
    starting at (max recorded epoch + 1).
    """
    if not os.path.exists(history_csv_path):
        return 0
    try:
        df = pd.read_csv(history_csv_path)
        if len(df) == 0:
            return 0
        return int(df["epoch"].max()) + 1
    except Exception:
        return 0


class _LRLogger(keras.callbacks.Callback):
    """Injects the current optimizer learning rate into the logs dict so
    CSVLogger (and therefore training_history.csv) records it every epoch.
    Needed because ReduceLROnPlateau does not add "lr" to logs by itself."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = self.model.optimizer.learning_rate
        if hasattr(lr, "numpy"):
            lr = lr.numpy()
        logs["lr"] = float(lr)


def run_training(model_builder: Callable, model_name: str,
                  data_dir: str = config.DATA_DIR):
    """
    Build (or resume), compile, and train a model using shared hyperparameters
    from config.py.

    Args:
        model_builder: a callable(max_np: int, n_side_features: int, name: str)
                        -> keras.Model, e.g. models.cnn.build_cnn_model or
                        models.residual_cnn.build_residual_cnn_model
        model_name: short identifier used for filenames/dirs, e.g. "cnn" or "rescnn"
        data_dir: directory containing train/val/test.npz + meta.json
                  (the output of preprocess.py)

    Returns:
        (trained_model, history_dataframe)
    """
    set_seeds()

    meta = load_meta(data_dir)
    max_np = meta["max_np"]
    n_side = meta["n_side_features_total"]

    train = load_split(data_dir, "train")
    val = load_split(data_dir, "val")

    ckpt_dir = os.path.join(config.CHECKPOINTS_DIR, model_name)
    log_dir = os.path.join(config.LOGS_DIR, model_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    latest_path = os.path.join(ckpt_dir, "latest.keras")
    best_path = os.path.join(ckpt_dir, "best.keras")
    history_csv = os.path.join(log_dir, "training_history.csv")

    # ---- Resume logic ----
    # If a checkpoint from an interrupted run exists, load it. The .keras
    # format saves the full model graph, weights, AND optimizer state
    # (including its internal step/momentum buffers), so resuming from
    # `latest.keras` continues training exactly as if it had never stopped
    # — no loss of optimizer momentum, no re-warming of Adam's moment
    # estimates. `initial_epoch` is read back from training_history.csv so
    # the LR schedule / EarlyStopping / TensorBoard step counters stay
    # consistent across the interruption.
    initial_epoch = 0
    if os.path.exists(latest_path):
        print(f"[{model_name}] Found existing checkpoint at {latest_path} — resuming.")
        model = keras.models.load_model(
            latest_path,
            custom_objects={"MaskedGlobalAveragePooling1D": MaskedGlobalAveragePooling1D},
        )
        initial_epoch = _resume_epoch(history_csv)
        print(f"[{model_name}] Resuming from epoch {initial_epoch}.")
    else:
        model = model_builder(max_np=max_np, n_side_features=n_side, name=model_name)
        optimizer = keras.optimizers.Adam(learning_rate=config.LEARNING_RATE)
        model.compile(optimizer=optimizer, loss=config.LOSS, metrics=config.METRICS)

    model.summary()

    if initial_epoch >= config.EPOCHS:
        print(f"[{model_name}] Already trained for {initial_epoch} epochs "
              f"(target {config.EPOCHS}). Nothing to do.")
        history_df = pd.read_csv(history_csv) if os.path.exists(history_csv) else pd.DataFrame()
        return model, history_df

    callbacks = [
        # Full model + optimizer state, overwritten every epoch -> crash-safe resume
        keras.callbacks.ModelCheckpoint(
            latest_path, save_best_only=False, save_weights_only=False, verbose=0
        ),
        # Best full model by validation loss
        keras.callbacks.ModelCheckpoint(
            best_path, save_best_only=True, monitor="val_loss", mode="min",
            save_weights_only=False, verbose=1,
        ),
        # Best weights-only .h5, for lightweight reuse in the BER simulation
        keras.callbacks.ModelCheckpoint(
            os.path.join(config.WEIGHTS_DIR, f"{model_name}_best_weights.h5"),
            save_best_only=True, monitor="val_loss", mode="min",
            save_weights_only=True, verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor=config.EARLY_STOP_MONITOR, patience=config.EARLY_STOP_PATIENCE,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.LR_PLATEAU_FACTOR,
            patience=config.LR_PLATEAU_PATIENCE, min_lr=config.LR_MIN, verbose=1,
        ),
        _LRLogger(),
        keras.callbacks.CSVLogger(history_csv, append=os.path.exists(history_csv)),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(log_dir, "tensorboard"), histogram_freq=0
        ),
    ]

    t0 = time.time()
    model.fit(
        x={"pilots": train["pilots"], "side": train["side"]},
        y=train["targets"],
        validation_data=(
            {"pilots": val["pilots"], "side": val["side"]}, val["targets"]
        ),
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=2,
    )
    train_time_sec = time.time() - t0

    # Final exports
    model.save(os.path.join(config.WEIGHTS_DIR, f"{model_name}_final.keras"))
    model.save_weights(os.path.join(config.WEIGHTS_DIR, f"{model_name}_final_weights.h5"))

    # Accumulate training time across resumes rather than overwriting
    time_path = os.path.join(log_dir, "train_time_sec.json")
    prev_time = 0.0
    if os.path.exists(time_path):
        with open(time_path) as f:
            prev_time = json.load(f).get("train_time_sec", 0.0)
    with open(time_path, "w") as f:
        json.dump({"train_time_sec": prev_time + train_time_sec}, f, indent=2)

    history_df = pd.read_csv(history_csv)
    _plot_training_curves(history_df, model_name)

    return model, history_df


def _plot_training_curves(history_df: pd.DataFrame, model_name: str) -> None:
    """Save loss / MSE / MAE / learning-rate curves as a single PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"Training curves — {model_name}")

    def _plot(ax, col_train, col_val, title, ylabel):
        if col_train in history_df.columns:
            ax.plot(history_df["epoch"], history_df[col_train], label="train")
        if col_val in history_df.columns:
            ax.plot(history_df["epoch"], history_df[col_val], label="val")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    _plot(axes[0, 0], "loss", "val_loss", "Loss (MSE)", "loss")
    _plot(axes[0, 1], "mse", "val_mse", "MSE", "mse")
    _plot(axes[1, 0], "mae", "val_mae", "MAE", "mae")

    ax = axes[1, 1]
    if "lr" in history_df.columns:
        ax.plot(history_df["epoch"], history_df["lr"])
        ax.set_yscale("log")
    ax.set_title("Learning rate")
    ax.set_xlabel("epoch")
    ax.set_ylabel("lr")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(config.PLOTS_DIR, f"{model_name}_training_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[{model_name}] Saved training curves to {out_path}")
