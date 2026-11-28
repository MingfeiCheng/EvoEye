"""FusionMonitor — our learned monitor: an explicit four-branch encoder over the ADS's own P/P/P/C module outputs.

Unlike the surrogate metrics (TTC, RSS), this monitor is trained on labelled windows and learns to predict
P(collision within the risk horizon) from the ADS module outputs themselves. It is model-agnostic — it
reads what the ADS produces, not raw sensors — so it generalises across geometry-specific failure modes
(e.g. lateral cut-ins) where the fixed surrogates collapse.

Four branches, one per ADS module (Perception / Prediction / Planning / Control). Perception and
Prediction are SEPARATE encoders over DISJOINT, native-only feature groups — never mixed — and the monitor
is fed only Apollo's native variables (hand-derived collision quantities such as the kinematic ttc_proxy
are excluded; see ``features.DERIVED_COLS``):
  * Perception : the obstacle set, NATIVE perception fields (position, velocity, heading, speed, size,
                 class, track age) pooled by learned-query attention.
  * Prediction : the obstacle set, NATIVE prediction fields (priority, static flag, trajectory probability,
                 and the predicted trajectory sampled at +1/2/3 s) pooled by its OWN separate attention.
  * Planning   : the planned-trajectory profile -> MLP.
  * Control    : control + module-health scalars -> MLP.
The four per-frame vectors are fused, then a temporal head aggregates the K-frame look-back. The head is
pluggable: ``temporal="concat"`` (flatten + MLP), ``"gru"``, or ``"lstm"``. The network and training loop
live in :mod:`monitors.nn_blocks`, shared with the image-augmented variant so the two cannot drift apart.

``fit`` expects the assembled tensors from ``experiment/encoder.py:assemble`` (one row per window):
    OB : (N, K, MAX_OBS, D_OBS)   MK : (N, K, MAX_OBS)   PL : (N, K, D_PLAN)   AX : (N, K, D_AUX)   y : (N,)
``score`` returns the sigmoid collision probability per window (higher = more dangerous).
"""
from __future__ import annotations

import numpy as np

from . import nn_blocks
from .base import Monitor


class FusionMonitor(Monitor):
    """Supervised P/P/P/C/Ego monitor. Two obstacle-encoder families selected by ``arch``:
      * "frame_pool" (default): pool obstacles per frame -> temporal head (``temporal`` = concat/gru/lstm).
      * "track_gru" / "track_transformer": model each obstacle's K-frame TRACK first, then pool across
        obstacles (preserves per-obstacle motion — better at "this car is drifting into my lane").
    Trains on the SOFT label ``batch.y_soft`` when present (else hard ``batch.y``)."""

    name = "Ours"

    def __init__(self, arch: str = "frame_pool", temporal: str = "concat", epochs: int = 25,
                 lr: float = 1e-3, batch_size: int = 384, seed: int = 0):
        assert arch == "frame_pool" or arch in nn_blocks.TRACK_ARCHS, \
            f"arch must be 'frame_pool' or one of {nn_blocks.TRACK_ARCHS}"
        if arch == "frame_pool":
            assert temporal in nn_blocks.TEMPORAL_KINDS, f"temporal must be one of {nn_blocks.TEMPORAL_KINDS}"
        self.arch = arch
        self.temporal = temporal
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self._model = None
        self._device = None
        self.temperature = 1.0            # temperature scaling (1.0 = off); set via calibrate_temperature()

    def _inputs(self, b):
        """The forward inputs for this architecture (frame-pooled tensors vs per-obstacle tracks)."""
        if self.arch == "frame_pool":
            return (b.obs, b.mask, b.plan, b.aux)
        return (b.obs_tracks, b.track_mask, b.plan, b.aux)

    #: training target. "hard" = the 0/1 pre-collision window (default); "soft" = the exp-decay label
    #: ``batch.y_soft`` (smoother but can be noisy on tiny data).
    label: str = "hard"

    def fit(self, train) -> "FusionMonitor":
        """Train on the batch's tensors. Target is the HARD label ``batch.y`` by default (set
        ``self.label='soft'`` to use ``batch.y_soft``). Class-balanced BCE."""
        import torch

        y = train.y_soft if (self.label == "soft" and train.y_soft is not None) else train.y
        inputs = self._inputs(train)
        assert all(v is not None for v in inputs) and y is not None, \
            f"FusionMonitor(arch={self.arch}) missing required batch tensors"
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        d_plan, d_aux = train.plan.shape[-1], train.aux.shape[-1]
        if self.arch == "frame_pool":
            self._model = nn_blocks.build_network(
                train.obs.shape[-1], d_plan, d_aux, train.obs.shape[1],
                temporal=self.temporal, with_image=False)
        else:
            self._model = nn_blocks.build_track_network(
                train.obs_tracks.shape[-1], d_plan, d_aux, train.obs_tracks.shape[2], arch=self.arch)
        nn_blocks.train_supervised(
            self._model, inputs, y,
            epochs=self.epochs, lr=self.lr, batch_size=self.batch_size,
            seed=self.seed, device=self._device)
        return self

    def score(self, batch) -> np.ndarray:
        """Collision probability per window (temperature-scaled if calibrate_temperature() was called)."""
        assert self._model is not None, "call fit() before score()"
        return nn_blocks.predict(self._model, self._inputs(batch), device=self._device,
                                 temperature=self.temperature)

    def calibrate_temperature(self, val) -> "FusionMonitor":
        """Fit the temperature T on a held-out ``val`` batch (post-hoc calibration). Monotonic → leaves ROC and
        quantile-threshold metrics unchanged; improves ECE/Brier and makes scores usable as probabilities."""
        y = val.y_soft if (self.label == "soft" and val.y_soft is not None) else val.y
        self.temperature = nn_blocks.fit_temperature(self._model, self._inputs(val), y, device=self._device)
        return self

    # ---------------------------------------------------------------- persistence / incremental update
    def save(self, path: str) -> None:
        """Save the trained weights (bare ``state_dict``, matching how RQ1 stored its models)."""
        import torch
        assert self._model is not None, "call fit() before save()"
        torch.save(self._model.state_dict(), path)

    def load(self, path: str, like_batch) -> "FusionMonitor":
        """Rebuild the network with the architecture implied by ``like_batch`` (same obs/plan/aux dims and
        K as training) and load ``path``'s ``state_dict``. ``like_batch`` only supplies tensor shapes — any
        batch from the same feature pipeline works (e.g. one cached scenario). Mirrors ``fit``'s build."""
        import torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.arch == "frame_pool":
            self._model = nn_blocks.build_network(
                like_batch.obs.shape[-1], like_batch.plan.shape[-1], like_batch.aux.shape[-1],
                like_batch.obs.shape[1], temporal=self.temporal, with_image=False)
        else:
            self._model = nn_blocks.build_track_network(
                like_batch.obs_tracks.shape[-1], like_batch.plan.shape[-1], like_batch.aux.shape[-1],
                like_batch.obs_tracks.shape[2], arch=self.arch)
        self._model.load_state_dict(torch.load(path, map_location=self._device))
        self._model.to(self._device)
        return self

    def partial_fit(self, batch, *, epochs: int, lr: float) -> "FusionMonitor":
        """Incremental fine-tune: keep the CURRENT weights and continue training on ``batch`` for a few
        epochs at a small ``lr`` (continual learning — the caller mixes in a replay sample of the original
        training data to curb forgetting). Does NOT rebuild or re-initialise the network."""
        assert self._model is not None, "call fit()/load() before partial_fit()"
        y = batch.y_soft if (self.label == "soft" and batch.y_soft is not None) else batch.y
        inputs = self._inputs(batch)
        assert all(v is not None for v in inputs) and y is not None, "partial_fit missing batch tensors"
        nn_blocks.train_supervised(self._model, inputs, y, epochs=epochs, lr=lr,
                                   batch_size=self.batch_size, seed=self.seed, device=self._device)
        return self
