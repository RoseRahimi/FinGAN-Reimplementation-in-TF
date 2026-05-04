"""
discriminator.py

"""

import tensorflow as tf
from tensorflow.keras import Model, layers
EPS = 1e-8

class Discriminator(Model):
    def __init__(self, hidden_dim, mean, std):
        super(Discriminator, self).__init__()
        self.hidden_dim = hidden_dim
        self.mean = tf.constant(mean, dtype=tf.float32)
        self.std = tf.constant(std, dtype=tf.float32)

        initializer = tf.keras.initializers.GlorotNormal()

        self.lstm = layers.LSTM(
            self.hidden_dim,
            return_sequences=False,
            return_state=False,
            kernel_initializer=initializer,
            recurrent_initializer=initializer,
            unit_forget_bias=False
        )
        self.linear = layers.Dense(1, kernel_initializer=initializer)
        self.sigmoid = layers.Activation('sigmoid')

    def call(self, in_chan, training=False):
        x = (in_chan - self.mean) / tf.maximum(self.std, EPS)

        # initial_state defaults to zeros
        out = self.lstm(x, training=training)

        out = self.linear(out)
        out = self.sigmoid(out)
        return out