"""
models/residual_cnn.py
=======================
Residual CNN for DVB-S2 pilot-based channel estimation.

Architecture
------------
Pilot branch:
    Stem:      Conv1D(64,  k=7, same) -> BatchNorm -> ReLU   (channel projection)
    ResBlock1: 64  -> 64,  k=5, identity shortcut
    ResBlock2: 64  -> 128, k=3, 1x1 projection shortcut (channel count changes)
    ResBlock3: 128 -> 128, k=3, identity shortcut
    MaskedGlobalAveragePooling1D                              -> 128-dim

Side-info branch (slightly wider than the baseline CNN's, to match the
pilot branch's larger capacity):
    Dense(48, relu) -> Dense(24, relu)                        -> 24-dim

Fusion head:
    Concatenate -> Dense(128, relu) -> Dropout(0.3)
    -> Dense(64, relu) -> Dropout(0.2) -> Dense(32, relu)
    -> Dense(2, linear)                                       -> (h_real, h_imag)

Design rationale (see thesis Phase 3 discussion for full detail):
  - Stem projects the 3 raw pilot channels (re, im, mask) up to 64 feature
    channels BEFORE the first residual block, because a residual add
    requires the shortcut and main path to have matching channel counts.
  - Each residual block: Conv -> BN -> ReLU -> Conv -> BN, then
    Add(shortcut, main), then a final ReLU. ReLU is deliberately NOT
    applied before the add (standard ResNet convention) so the residual
    path can represent negative corrections cleanly.
  - ResBlock1 (64->64) uses an identity shortcut: no extra parameters,
    since channel counts already match.
  - ResBlock2 (64->128) uses a 1x1 Conv + BN projection shortcut: required
    because the channel count changes, so the raw identity can't be added
    directly — the projection reshapes it to match.
  - ResBlock3 (128->128) is again a plain identity shortcut.
  - Kernel size progression 7 (stem) -> 5 -> 3 -> 3: wide-to-narrow,
    mirroring standard ResNet practice — each layer already sees an
    aggregated representation from prior layers, so later kernels can be
    narrower while still covering an effectively wide receptive field.
  - Masked pooling: identical mechanism to models/cnn.py (see
    models/layers.py), so this is NOT part of the architectural
    comparison between the two models.
  - Dropout(0.3, 0.2) in the fusion head: slightly stronger than the
    baseline CNN's 0.2, since the Residual CNN has ~13x more parameters
    and correspondingly more capacity to overfit the synthetic dataset.

Fairness note
-------------
Batch size, optimizer, learning-rate schedule, and loss function are NOT
set here — they are shared with the CNN via config.py and
training/train_utils.py. The only architectural difference from
models/cnn.py is the addition of residual (skip) connections and extra
depth (2 conv layers vs. 6 conv layers across 3 residual blocks + stem).

~257K trainable parameters total.
"""
from tensorflow import keras
from tensorflow.keras import layers

from models.layers import MaskedGlobalAveragePooling1D


def _residual_block(x, filters: int, kernel_size: int, block_name: str):
    """
    One residual block:
        main path:     Conv1D -> BN -> ReLU -> Conv1D -> BN
        shortcut path: identity, OR (if channel count changes) a
                        1x1 Conv1D -> BN projection
        output:         ReLU(Add(shortcut, main))

    Args:
        x: input tensor [B, T, in_channels]
        filters: number of output channels for this block
        kernel_size: kernel size for both convs in the main path
        block_name: unique name prefix for all layers in this block

    Returns:
        Output tensor [B, T, filters]
    """
    in_channels = x.shape[-1]

    shortcut = x
    if in_channels != filters:
        shortcut = layers.Conv1D(
            filters, kernel_size=1, padding="same", name=f"{block_name}_shortcut_conv"
        )(shortcut)
        shortcut = layers.BatchNormalization(name=f"{block_name}_shortcut_bn")(shortcut)

    h = layers.Conv1D(filters, kernel_size=kernel_size, padding="same",
                       name=f"{block_name}_conv1")(x)
    h = layers.BatchNormalization(name=f"{block_name}_bn1")(h)
    h = layers.ReLU(name=f"{block_name}_relu1")(h)

    h = layers.Conv1D(filters, kernel_size=kernel_size, padding="same",
                       name=f"{block_name}_conv2")(h)
    h = layers.BatchNormalization(name=f"{block_name}_bn2")(h)

    out = layers.Add(name=f"{block_name}_add")([shortcut, h])
    out = layers.ReLU(name=f"{block_name}_relu_out")(out)
    return out


def build_residual_cnn_model(max_np: int, n_side_features: int,
                              name: str = "rescnn") -> keras.Model:
    """
    Build the Residual CNN channel-estimation model.

    Args mirror build_cnn_model (see models/cnn.py) for a like-for-like
    comparison; only the architecture differs.
    """
    # ---- Pilot branch ----
    pilot_in = keras.Input(shape=(max_np, 3), name="pilots")
    mask_channel = layers.Lambda(
        lambda t: t[..., 2:3], name="extract_mask"
    )(pilot_in)

    # Stem: project 3 raw channels -> 64 feature channels
    x = layers.Conv1D(64, kernel_size=7, padding="same", name="stem_conv")(pilot_in)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)

    x = _residual_block(x, filters=64, kernel_size=5, block_name="resblock1")
    x = _residual_block(x, filters=128, kernel_size=3, block_name="resblock2")
    x = _residual_block(x, filters=128, kernel_size=3, block_name="resblock3")

    x = layers.Concatenate(name="append_mask")([x, mask_channel])
    pilot_feat = MaskedGlobalAveragePooling1D(name="masked_pool")(x)

    # ---- Side-info branch ----
    side_in = keras.Input(shape=(n_side_features,), name="side")
    s = layers.Dense(48, activation="relu", name="side_dense1")(side_in)
    s = layers.Dense(24, activation="relu", name="side_dense2")(s)

    # ---- Fusion head ----
    merged = layers.Concatenate(name="fusion_concat")([pilot_feat, s])
    h = layers.Dense(128, activation="relu", name="fuse_dense1")(merged)
    h = layers.Dropout(0.3, name="fuse_dropout1")(h)
    h = layers.Dense(64, activation="relu", name="fuse_dense2")(h)
    h = layers.Dropout(0.2, name="fuse_dropout2")(h)
    h = layers.Dense(32, activation="relu", name="fuse_dense3")(h)
    out = layers.Dense(2, activation="linear", name="channel")(h)

    model = keras.Model(inputs=[pilot_in, side_in], outputs=out, name=name)
    return model


if __name__ == "__main__":
    m = build_residual_cnn_model(max_np=64, n_side_features=26)
    m.summary()
    print(f"\nTotal trainable parameters: {m.count_params():,}")
