"""
LSTM.py

Single-layer LSTM baseline used for the LSTM and LSTM-Fin comparisons
in the thesis. Mirrors Vuletic's `LSTM` class:
    input  : condition window (batch, 1, cond_dim) in return space
    output : predicted next return (batch, 1, output_dim) in return space
The recurrent body has `hidden_dim` units; a Dense head projects to
`output_dim`. Normalisation uses the scalar (mean, std) computed from
the first batch of training windows, matching the original.
"""

import tensorflow as tf
from tensorflow.keras import Model, layers
EPS = 1e-8

class LSTM_Model(Model):

    def __init__(self, cond_dim, hidden_dim, output_dim, mean, std):
        super(LSTM_Model, self).__init__()
        self.mean = tf.constant(mean, dtype=tf.float32)
        self.std = tf.constant(float(std), dtype=tf.float32)
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        initializer = tf.keras.initializers.GlorotNormal()
        self.lstm = layers.LSTM(
            hidden_dim,
            return_sequences=False,
            return_state=False,
            kernel_initializer=initializer,
            recurrent_initializer=initializer,
            unit_forget_bias=False,
        )
        self.linear = layers.Dense(output_dim, kernel_initializer=initializer)

    def call(self, condition, training=False):
        # condition: (batch, 1, cond_dim) in return space
        x = (condition - self.mean) / tf.maximum(self.std, EPS)
        h = self.lstm(x, training=training)        # (batch, hidden_dim)
        out = self.linear(h)                        # (batch, output_dim)
        out = out * self.std + self.mean            # denormalise
        out = tf.expand_dims(out, axis=1)           # (batch, 1, output_dim)
        return out
