"""
generator.py

Generator network: noise + condition → next latent state.
"""

import tensorflow as tf
from tensorflow.keras import Model, layers
from .utils import combine_vectors
EPS = 1e-8


class Generator(Model):
    def __init__(self, noise_dim, hidden_dim, output_dim, mean, std):
        super(Generator, self).__init__()
        self.noise_dim = noise_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.mean = tf.constant(mean, dtype=tf.float32)
        self.std = tf.constant(float(std), dtype=tf.float32)

        initializer = tf.keras.initializers.GlorotNormal()

        self.lstm = layers.LSTM(
            hidden_dim,
            return_sequences=False,
            return_state=False,
            kernel_initializer=initializer,
            recurrent_initializer=initializer,
            unit_forget_bias=False,
        )
        self.linear1 = layers.Dense(
            hidden_dim + noise_dim, kernel_initializer=initializer,
        )
        self.linear2 = layers.Dense(
            output_dim, kernel_initializer=initializer,
        )
        self.activation = layers.Activation("relu")


    def call(self, noise, condition, training=False):
        # condition: (batch, 1, l)  in return space
        condition = (condition - self.mean) / tf.maximum(self.std, EPS)
        h_n = self.lstm(condition, training=training)  # (batch, hidden_dim)
        combined = combine_vectors(tf.cast(noise, tf.float32), tf.cast(h_n, tf.float32), axis=-1)  # (batch, noise+hidden)
        out = self.linear1(combined)
        out = self.activation(out)
        out = self.linear2(out)  # (batch, output_dim)
        out = out * self.std + self.mean  # denormalise
        out = tf.expand_dims(out, axis=1)  # (batch, 1, output_dim)
        return out

