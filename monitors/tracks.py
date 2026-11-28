"""Per-obstacle TRACK assembly — align the same obstacle across the K-frame look-back by its id.

The frame-pooled assembler sorts each frame's obstacles by surface gap and takes the top-N, so slot j in
frame k is a DIFFERENT obstacle than slot j in frame k-1 — the per-obstacle trajectory is lost. The
track-based monitors (Track-GRU / Factorized-Transformer) instead need each obstacle's OWN K-frame
trajectory, so they can learn motion dynamics ("this specific car is persistently drifting into my lane").

:func:`assemble_tracks` builds, per decision window, a tensor of obstacle TRACKS aligned by ``OBS_ID``:

    obs_tracks : (N, MAX_OBS, K, D_OBS)   obs_tracks[n, m, k] = obstacle m's state at look-back frame k
    track_mask : (N, MAX_OBS, K)          1 where that obstacle is present in that frame, 0 where padded

Obstacle slots m are chosen at the anchor (current) frame by relevance (smallest surface gap) and the SAME
id is then gathered backward through the K frames (missing frames -> zeros + mask 0). Look-back frames are
sampled at ``dt`` spacing from the anchor, ordered oldest..newest (k = K-1 is the current frame).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from . import features as F


def assemble_tracks(obs_list: List[np.ndarray], sim_t: np.ndarray, *,
                    k_frames: int = 10, dt: float = 0.2, max_obs: int = 12,
                    id_col: int = F.OBS_ID, gap_col: int = F.SURFACE_GAP
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Build (obs_tracks, track_mask) from a scenario's per-frame obstacle arrays.

    ``obs_list``: length-T list of ``(n_obstacles, D_OBS)`` arrays (one per frame, with the OBS_ID column).
    ``sim_t``:    (T,) sim time per frame. One window is produced per frame (anchor = that frame).
    """
    T = len(obs_list)
    D = obs_list[0].shape[1] if T and len(obs_list[0]) else F.D_OBS
    obs_tracks = np.zeros((T, max_obs, k_frames, D), np.float32)
    track_mask = np.zeros((T, max_obs, k_frames), np.float32)

    # index each frame's obstacles by id for O(1) look-back gathering
    by_id = [{int(row[id_col]): row for row in fr} for fr in obs_list]

    for i in range(T):
        anchor = obs_list[i]
        if len(anchor) == 0:
            continue
        # choose the obstacle slots at the anchor frame: the most relevant (smallest surface gap) first
        order = np.argsort(anchor[:, gap_col])[:max_obs]
        ids = [int(anchor[j, id_col]) for j in order]
        # for each look-back frame k (oldest..newest), find the nearest recorded frame and gather by id
        for k in range(k_frames):
            target_t = sim_t[i] - (k_frames - 1 - k) * dt       # k=K-1 -> anchor; k=0 -> oldest
            j = int(np.argmin(np.abs(sim_t - target_t)))        # nearest recorded frame
            frame_by_id = by_id[j]
            for m, oid in enumerate(ids):
                row = frame_by_id.get(oid)
                if row is not None:
                    obs_tracks[i, m, k] = row
                    track_mask[i, m, k] = 1.0
    return obs_tracks, track_mask
