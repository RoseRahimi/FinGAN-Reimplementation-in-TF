"""
utils.py

Shared utility functions for TimeGAN-FinGAN models.
"""

import tensorflow as tf


def combine_vectors(x, y, axis=-1):
    """
    Concatenate two tensors along a given axis.
    """
    return tf.cast(tf.concat([x, y], axis=axis), tf.float32)