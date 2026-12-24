"""Portable version of the team's Homework 1 inference wrapper."""

from pathlib import Path

import numpy as np
from tensorflow import keras


class Model:
    def __init__(self):
        # The revised notebook saves the checkpoint beside this module.
        path = Path(__file__).with_name("blood_cells.keras")
        self.neural_network = keras.models.load_model(path, compile=False)

    def predict(self, X):
        """Return one integer class ID per 96 × 96 RGB input image."""
        X = np.asarray(X)
        if X.ndim != 4 or X.shape[1:] != (96, 96, 3):
            raise ValueError("Expected an array of shape (N, 96, 96, 3)")
        if not len(X):
            return np.empty(0, dtype=np.int64)
        scores = self.neural_network.predict(X, verbose=0)
        if scores.shape != (len(X), 8) or not np.isfinite(scores).all():
            raise ValueError("Expected eight finite scores per image")
        return scores.argmax(axis=1)
