"""
models/layers.py
=================
Custom Keras layers shared between the CNN and Residual CNN, so both models
use an IDENTICAL masked-pooling mechanism (fairness requirement — the
pooling logic is not part of the architectural comparison, only the depth
and residual connections are).
"""
import tensorflow as tf
from tensorflow import keras


class MaskedGlobalAveragePooling1D(keras.layers.Layer):
    """
    Global average pooling over the pilot (time) axis that ignores
    zero-padded pilot slots.

    Why this exists
    ----------------
    preprocess.py zero-pads pilot sequences from each MODCOD's native Np up
    to a shared MAX_NP. A plain GlobalAveragePooling1D after the conv stack
    would average the padded zeros in along with real pilot-derived
    features, biasing the pooled vector toward zero in proportion to how
    much padding a given MODCOD received (short-Np MODCODs would be hurt
    more than long-Np ones). This layer instead computes

        pooled = sum(features * mask) / sum(mask)

    over the time axis, so the result is invariant to how much padding was
    added — matching the same masking discipline preprocess.py already
    uses when fitting the pilot scalers only on unmasked entries.

    Input:  [batch, T, C] where the LAST channel (index -1) is the pilot
            mask (1 = real pilot, 0 = padding). Concatenate the raw mask
            channel onto the conv feature maps before calling this layer.
    Output: [batch, C - 1]  (the mask channel itself is consumed, not pooled)
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        features = inputs[..., :-1]                       # [B, T, C-1]
        mask = inputs[..., -1:]                            # [B, T, 1]
        summed = tf.reduce_sum(features * mask, axis=1)    # [B, C-1]
        count = tf.reduce_sum(mask, axis=1)                # [B, 1]
        count = tf.maximum(count, 1e-6)                    # avoid div-by-zero
        return summed / count

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1] - 1)

    def get_config(self):
        return super().get_config()
