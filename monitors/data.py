"""WindowBatch — the single, system-independent input every monitor consumes.

The core monitors know nothing about Apollo, cyber records, or CARLA; they only read a ``WindowBatch``.
A system-specific *adapter* (see ``monitors/adapters/``) is responsible for turning a concrete ADS log
(e.g. an Apollo cyber recording + captured camera frames) into this structure. Swapping the ADS/log
format therefore means writing a new adapter, not touching any monitor.

One ``WindowBatch`` holds a sequence of N decision windows. Different monitors read different fields —
populate only what the monitors you intend to run require:

  * surrogate metrics (TTC, RSS)      -> ``obstacles`` (+ ``ego_speed`` for RSS)
  * learned P/P/P/C monitor           -> ``obs``, ``mask``, ``plan``, ``aux`` (+ ``y`` to train)
  * vision monitors (SelfOracle, +Img)-> ``images`` or ``image_paths``
  * evaluation                        -> ``y`` (labels), ``group`` (scenario id), ``sim_t`` (time)

All arrays are indexed consistently: row i of every field refers to the same window i.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class WindowBatch:
    """A batch of N aligned decision windows (the universal monitor input)."""

    # --- surrogate-metric inputs: the anchor (current) frame's obstacle set per window ---
    obstacles: Optional[List[np.ndarray]] = None   # length N; each (n_obstacles, D_OBS) in features.py layout
    ego_speed: Optional[np.ndarray] = None         # (N,) ego speed (m/s)

    # --- learned-monitor inputs: the assembled K-frame look-back tensors ---
    obs: Optional[np.ndarray] = None    # (N, K, MAX_OBS, D_OBS)  frame-pooled obstacle rows (identity not kept)
    mask: Optional[np.ndarray] = None   # (N, K, MAX_OBS)         1 = real obstacle, 0 = pad
    plan: Optional[np.ndarray] = None   # (N, K, D_PLAN)          planned-trajectory profile
    aux: Optional[np.ndarray] = None    # (N, K, D_AUX)           control + planning scalars + ego state
    # per-obstacle TRACKS (same obstacle aligned across frames by id) — for the track-based monitors
    obs_tracks: Optional[np.ndarray] = None   # (N, MAX_OBS, K, D_OBS)  obstacle m's K-frame trajectory
    track_mask: Optional[np.ndarray] = None   # (N, MAX_OBS, K)         1 where that obstacle is present

    # --- vision inputs: the ego camera frame per window ---
    images: Optional[np.ndarray] = None        # (N, 3, H, W) float in [0, 1], preloaded
    image_paths: Optional[List[str]] = None    # N frame paths (lazy load alternative to ``images``)

    # --- labels / grouping / timing ---
    y: Optional[np.ndarray] = None        # (N,) HARD label, 1 = within the risk horizon before a collision (eval)
    y_soft: Optional[np.ndarray] = None   # (N,) SOFT label in [0,1]: risk ramped by collision proximity x impact
                                          #      speed. Training target that reduces false positives; eval uses y.
    group: Optional[np.ndarray] = None    # (N,) scenario id per window (for scenario-level aggregation)
    sim_t: Optional[np.ndarray] = None    # (N,) window simulation time (s)

    def __len__(self) -> int:
        for field in (self.obstacles, self.obs, self.images, self.image_paths, self.y):
            if field is not None:
                return len(field)
        return 0
