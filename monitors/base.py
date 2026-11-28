"""Monitor interface — the common, system-independent contract shared by every runtime collision monitor.

A monitor maps a :class:`~monitors.data.WindowBatch` (the universal input; see ``data.py``) to a per-window
**danger score** (higher = more dangerous). Scores are compared threshold-free (AUROC/AUPRC) and at
FPR-calibrated operating points, so a monitor only has to produce a well-ordered score; it does not pick
its own threshold.

Two families implement this interface:
  * Zero-training surrogates (TTC, RSS): ``fit`` is a no-op; ``score`` is a closed-form function of the
    per-window obstacle geometry carried in the batch.
  * Learned monitors (SelfOracle, the P/P/P/C module-encoder monitor, and its image-augmented variant):
    ``fit`` trains on a training batch (nominal-only for SelfOracle; labelled for the supervised monitors)
    and ``score`` runs inference.

Monitors never import any ADS/log format — an adapter (``monitors/adapters/``) fills the ``WindowBatch``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .data import WindowBatch


class Monitor(ABC):
    """Abstract runtime collision monitor: consumes a WindowBatch, emits a per-window danger score."""

    #: short human-readable name used in result tables / logs (e.g. "TTC", "RSS", "SelfOracle").
    name: str = "monitor"

    def fit(self, train: WindowBatch) -> "Monitor":  # noqa: D401 - optional for zero-training monitors
        """Train on ``train`` and return self. Default: no-op (surrogate metrics need no training)."""
        return self

    @abstractmethod
    def score(self, batch: WindowBatch) -> np.ndarray:
        """Return a float danger score per window (shape ``(len(batch),)``); higher = more dangerous."""
        raise NotImplementedError
