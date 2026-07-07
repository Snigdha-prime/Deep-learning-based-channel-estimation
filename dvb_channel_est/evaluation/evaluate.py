"""
evaluation/evaluate.py
=======================
Evaluate the trained CNN and Residual CNN on the held-out test set and
produce a side-by-side comparison table.

Metrics reported:
    MSE, NMSE, RMSE, MAE            - in standardized target space (the
                                       space the models were trained in;
                                       matches the thesis's required metrics)
    MagnitudeError, PhaseError      - in PHYSICAL (de-standardized) channel
                                       space, derived from htrue_real/imag
                                       via target_scaler.pkl's inverse_transform
                                       (per the requirement to use
                                       htrue_mag/htrue_phase_rad only for
                                       evaluation, not training)
    Training Time, Inference Time, Total Parameters

Run:
    python -m evaluation.evaluate
"""
import os
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from models.layers import MaskedGlobalAveragePooling1D


def load_test_set(data_dir: str):
    d = np.load(os.path.join(data_dir, "test.npz"))
    return d["pilots"], d["side"], d["targets"]


def _standardized_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MSE, NMSE, RMSE, MAE computed jointly over the (real, imag) pair,
    in the same standardized space the models were trained in."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    power = float(np.mean(y_true ** 2))
    nmse = float(mse / power) if power > 0 else float("nan")
    return {"MSE": mse, "NMSE": nmse, "RMSE": rmse, "MAE": mae}


def _physical_metrics(y_true_phys: np.ndarray, y_pred_phys: np.ndarray) -> dict:
    """
    Magnitude and phase error in physical (de-standardized) channel space.
    y_*_phys: [N, 2] arrays of (real, imag) after target_scaler.inverse_transform.

    This reconstructs htrue_mag / htrue_phase_rad-equivalent quantities
    directly from real/imag rather than reading them from the CSVs, since
    magnitude = sqrt(re^2 + im^2) and phase = atan2(im, re) are exactly how
    dataset_gen.m would have derived htrue_mag/htrue_phase_rad in the first
    place — these are evaluation-only derived quantities, never used as
    model inputs or training targets.
    """
    true_complex = y_true_phys[:, 0] + 1j * y_true_phys[:, 1]
    pred_complex = y_pred_phys[:, 0] + 1j * y_pred_phys[:, 1]

    mag_err = np.abs(np.abs(true_complex) - np.abs(pred_complex))
    # angle(true * conj(pred)) gives the wrapped phase difference in (-pi, pi]
    phase_err = np.angle(true_complex * np.conj(pred_complex))

    return {
        "MagnitudeError_MAE": float(np.mean(mag_err)),
        "MagnitudeError_RMSE": float(np.sqrt(np.mean(mag_err ** 2))),
        "PhaseError_MAE_rad": float(np.mean(np.abs(phase_err))),
        "PhaseError_RMSE_rad": float(np.sqrt(np.mean(phase_err ** 2))),
    }


def evaluate_model(model_path: str, model_name: str, pilots, side, targets, target_scaler) -> dict:
    model = keras.models.load_model(
        model_path,
        custom_objects={"MaskedGlobalAveragePooling1D": MaskedGlobalAveragePooling1D},
    )

    n_params = model.count_params()

    t0 = time.time()
    preds = model.predict({"pilots": pilots, "side": side}, batch_size=256, verbose=0)
    infer_time_sec = time.time() - t0
    infer_time_per_sample_ms = (infer_time_sec / len(pilots)) * 1000.0

    std_metrics = _standardized_metrics(targets, preds)

    targets_phys = target_scaler.inverse_transform(targets)
    preds_phys = target_scaler.inverse_transform(preds)
    phys_metrics = _physical_metrics(targets_phys, preds_phys)

    return {
        "Model": model_name,
        "Total Parameters": n_params,
        "Inference Time (ms/sample)": infer_time_per_sample_ms,
        **std_metrics,
        **phys_metrics,
    }


def main():
    data_dir = config.DATA_DIR
    pilots, side, targets = load_test_set(data_dir)
    target_scaler = joblib.load(os.path.join(data_dir, "target_scaler.pkl"))

    results = []
    train_time = {}
    for name in ["cnn", "rescnn"]:
        t_path = os.path.join(config.LOGS_DIR, name, "train_time_sec.json")
        if os.path.exists(t_path):
            with open(t_path) as f:
                train_time[name] = json.load(f)["train_time_sec"]

    model_specs = [
        ("cnn", "CNN", os.path.join(config.CHECKPOINTS_DIR, "cnn", "best.keras")),
        ("rescnn", "Residual CNN", os.path.join(config.CHECKPOINTS_DIR, "rescnn", "best.keras")),
    ]

    for key, display_name, best_path in model_specs:
        if os.path.exists(best_path):
            row = evaluate_model(best_path, display_name, pilots, side, targets, target_scaler)
            row["Training Time (s)"] = train_time.get(key, float("nan"))
            results.append(row)
        else:
            print(f"[warn] No checkpoint found for {display_name} at {best_path} — skipping.")

    if not results:
        raise FileNotFoundError(
            "No trained model checkpoints found. Run `python -m training.train_cnn` "
            "and `python -m training.train_rescnn` first."
        )

    df = pd.DataFrame(results)
    cols = [
        "Model", "MSE", "NMSE", "RMSE", "MAE",
        "MagnitudeError_MAE", "MagnitudeError_RMSE",
        "PhaseError_MAE_rad", "PhaseError_RMSE_rad",
        "Training Time (s)", "Inference Time (ms/sample)", "Total Parameters",
    ]
    df = df[cols]

    out_csv = os.path.join(config.LOGS_DIR, "model_comparison.csv")
    df.to_csv(out_csv, index=False)

    print("\n=== Model comparison (test set) ===")
    print(df.to_string(index=False))
    print(f"\nSaved comparison table to {out_csv}")


if __name__ == "__main__":
    main()
