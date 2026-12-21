"""Exponential smoothing of the decoder's class probabilities."""

from __future__ import annotations

import numpy as np


class Smoother:
    """``s = (1 - beta) * s + beta * p``, starting from ``s = [1 / n_classes] * n_classes``.

    The output is ``argmax(s)``, the lowest index on ties. ``beta = 1`` means no
    smoothing.
    """

    def __init__(self, beta: float, n_classes: int = 4):
        if not 0.0 < float(beta) <= 1.0:
            raise ValueError(f"beta must be in (0, 1], got {beta}.")
        self.beta = float(beta)
        self.n_classes = int(n_classes)
        self.reset()

    def reset(self) -> None:
        self.s = np.full(self.n_classes, 1.0 / self.n_classes)

    @property
    def output(self) -> int:
        return int(np.argmax(self.s))

    def update(self, p) -> int:
        p = np.asarray(p, dtype=np.float64)
        if p.shape != (self.n_classes,):
            raise ValueError(f"Expected {self.n_classes} probabilities, got shape {p.shape}.")
        self.s = (1.0 - self.beta) * self.s + self.beta * p
        return self.output
