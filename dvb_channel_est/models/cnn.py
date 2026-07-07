"""
models/cnn.py
=============
Baseline CNN for DVB-S2 pilot-based channel estimation.

Architecture
------------
Pilot branch (operates on the [MAX_NP, 3] = (re, im, mask) pilot sequence):
    Conv1D(32, k=7, same) -> BatchNorm -> ReLU
    Conv1D(64, k=5, same) -> BatchNorm -> ReLU
    MaskedGlobalAveragePooling1D                    -> 64-dim

Side-info branch (operates on the scalar side-info vector, incl. the
one-hot MODCOD label appended by preprocess.py):
    Dense(32, relu) -> Dense(16, relu)               -> 16-dim

Fusion head:
    Concatenate -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu)
    -> Dense(2, linear)                              -> (h_real, h_imag)

Design rationale (see thesis Phase 2 discussion for full detail):
  - Kernel sizes 7 then 5: wide-to-narrow, first layer captures a full
    local pilot-block pattern, second layer refines it.
  - Filters 32 -> 64: standard shallow-CNN capacity progression.
  - BatchNorm after every conv: stabilizes training given pilot amplitude
    varies across MODCODs and SNR operating points.
  - Masked pooling (not plain GlobalAveragePooling1D): removes bias from
    zero-padded pilots (see models/layers.py docstring).
  - Dropout(0.2) only in the fusion head: light regularization appropriate
    for a small, shallow model on a synthetic dataset.
  - Linear output activation: targets are standardized real values, not
    bounded/probabilistic, so no squashing activation is used.

~20K trainable parameters total.
"""
from tensorflow import keras
from tensorflow.keras import layers

from models.layers import MaskedGlobalAveragePooling1D


def build_cnn_model(max_np: int, n_side_features: int, name: str = "cnn") -> keras.Model:
    """
    Build the baseline CNN channel-estimation model.

    Args:
        max_np: padded pilot sequence length (MAX_NP from preprocess.py's meta.json)
        n_side_features: dimensionality of the side-info feature vector
            (meta.json's "n_side_features_total", includes the one-hot
            MODCOD label columns appended in preprocess.py)
        name: model name

    Returns:
        An UNCOMPILED tf.keras.Model with two named inputs, "pilots"
        [max_np, 3] and "side" [n_side_features], and one output "channel"
        [2] = (h_real, h_imag) in standardized target space.
    """
    # ---- Pilot branch ----
    pilot_in = keras.Input(shape=(max_np, 3), name="pilots")
    mask_channel = layers.Lambda(
        lambda t: t[..., 2:3], name="extract_mask"
    )(pilot_in)

    x = layers.Conv1D(32, kernel_size=7, padding="same", name="conv1")(pilot_in)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)

    x = layers.Conv1D(64, kernel_size=5, padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)

    x = layers.Concatenate(name="append_mask")([x, mask_channel])
    pilot_feat = MaskedGlobalAveragePooling1D(name="masked_pool")(x)

    # ---- Side-info branch ----
    side_in = keras.Input(shape=(n_side_features,), name="side")
    s = layers.Dense(32, activation="relu", name="side_dense1")(side_in)
    s = layers.Dense(16, activation="relu", name="side_dense2")(s)

    # ---- Fusion head ----
    merged = layers.Concatenate(name="fusion_concat")([pilot_feat, s])
    h = layers.Dense(64, activation="relu", name="fuse_dense1")(merged)
    h = layers.Dropout(0.2, name="fuse_dropout")(h)
    h = layers.Dense(32, activation="relu", name="fuse_dense2")(h)
    out = layers.Dense(2, activation="linear", name="channel")(h)

    model = keras.Model(inputs=[pilot_in, side_in], outputs=out, name=name)
    return model


if __name__ == "__main__":
    m = build_cnn_model(max_np=64, n_side_features=26)
    m.summary()
    print(f"\nTotal trainable parameters: {m.count_params():,}")
