"""
inference.py
============
Simple inference wrapper for integrating a trained model into the DVB-S2
receiver / BER simulation pipeline (Phase 4 objective — modular so trained
weights can easily be loaded elsewhere).

Usage:
    from inference import estimate_channel, prepare_inputs

    pilots_scaled, side_scaled = prepare_inputs(raw_pilot_re, raw_pilot_im,
                                                  raw_pilot_mask, raw_side_features)
    h_est = estimate_channel(pilots_scaled, side_scaled, model_name="rescnn")
    # h_est: [N, 2] array of (h_real, h_imag) in PHYSICAL units
"""
import os
import json

import joblib
import numpy as np
from tensorflow import keras

import config
from models.layers import MaskedGlobalAveragePooling1D

_MODEL_CACHE = {}
_SCALER_CACHE = {}
_META_CACHE = None


def _load_model(model_name: str) -> keras.Model:
    if model_name not in _MODEL_CACHE:
        path = os.path.join(config.CHECKPOINTS_DIR, model_name, "best.keras")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No trained checkpoint found for '{model_name}' at {path}. "
                f"Train it first with training/train_{model_name}.py."
            )
        _MODEL_CACHE[model_name] = keras.models.load_model(
            path, custom_objects={"MaskedGlobalAveragePooling1D": MaskedGlobalAveragePooling1D}
        )
    return _MODEL_CACHE[model_name]


def _load_scaler(name: str):
    if name not in _SCALER_CACHE:
        _SCALER_CACHE[name] = joblib.load(os.path.join(config.DATA_DIR, f"{name}.pkl"))
    return _SCALER_CACHE[name]


def _load_meta() -> dict:
    global _META_CACHE
    if _META_CACHE is None:
        with open(os.path.join(config.DATA_DIR, "meta.json")) as f:
            _META_CACHE = json.load(f)
    return _META_CACHE


def prepare_inputs(pilot_re: np.ndarray, pilot_im: np.ndarray, pilot_mask: np.ndarray,
                    side_raw: np.ndarray):
    """
    Apply the SAME scaling/padding preprocess.py used at training time to
    new raw pilot/side data, so it can be fed directly to estimate_channel().

    Args:
        pilot_re, pilot_im, pilot_mask: [N, Np] raw arrays for a single
            MODCOD's native pilot length (Np may be < MAX_NP; this function
            zero-pads to MAX_NP the same way preprocess.py does).
        side_raw: [N, n_side_features_total] array, already assembled in
            the SAME column order as preprocess.py's SIDE_FEATURES +
            one-hot label columns (including the sin/cos phi and log1p
            transforms applied BEFORE calling this function — this
            function only standardizes, it does not re-derive those
            engineered features).

    Returns:
        (pilots_scaled [N, MAX_NP, 3], side_scaled [N, n_side_features_total])
    """
    meta = _load_meta()
    max_np = meta["max_np"]

    n, np_cur = pilot_re.shape
    if np_cur < max_np:
        pad = np.zeros((n, max_np - np_cur), dtype=pilot_re.dtype)
        pilot_re = np.concatenate([pilot_re, pad], axis=1)
        pilot_im = np.concatenate([pilot_im, pad], axis=1)
        pilot_mask = np.concatenate([pilot_mask, pad], axis=1)

    pilot_scaler_re = _load_scaler("pilot_scaler_re")
    pilot_scaler_im = _load_scaler("pilot_scaler_im")
    side_scaler = _load_scaler("side_scaler")

    re_s = pilot_scaler_re.transform(pilot_re.reshape(-1, 1)).reshape(pilot_re.shape)
    im_s = pilot_scaler_im.transform(pilot_im.reshape(-1, 1)).reshape(pilot_im.shape)
    re_s = re_s * pilot_mask
    im_s = im_s * pilot_mask

    pilots_scaled = np.stack([re_s, im_s, pilot_mask], axis=-1).astype(np.float32)
    side_scaled = side_scaler.transform(side_raw).astype(np.float32)

    return pilots_scaled, side_scaled


def estimate_channel(pilots_scaled: np.ndarray, side_scaled: np.ndarray,
                      model_name: str = "rescnn") -> np.ndarray:
    """
    Estimate the complex channel coefficient from already-scaled pilot and
    side-info inputs (use prepare_inputs() first if starting from raw data).

    Args:
        pilots_scaled: [N, MAX_NP, 3] array, scaled exactly as train/val/test.npz
        side_scaled: [N, n_side_features_total] array, scaled exactly as
                     train/val/test.npz
        model_name: "cnn" or "rescnn"

    Returns:
        [N, 2] array of estimated (h_real, h_imag) in PHYSICAL
        (de-standardized) units — the target scaler's inverse_transform is
        applied internally.
    """
    model = _load_model(model_name)
    target_scaler = _load_scaler("target_scaler")

    preds_std = model.predict({"pilots": pilots_scaled, "side": side_scaled}, verbose=0)
    preds_phys = target_scaler.inverse_transform(preds_std)
    return preds_phys
