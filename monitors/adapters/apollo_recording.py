"""Adapter: Apollo cyber recording (+ captured camera frames) -> monitors.WindowBatch.

This is the SYSTEM-SPECIFIC layer. It is the only place that knows about Apollo cyber records, the P/P/P/C
feature extraction, and the on-disk camera-frame layout; the core monitors never import it. To support a
different ADS or log format, write a sibling adapter that produces the same :class:`~monitors.data.WindowBatch`.

What it does, per scenario directory ``<dir>`` holding ``apollo_record/`` (and optionally
``agent/internal/camera/``):

  1. Parse the recording into per-window P/P/P/C features via
     ``experiment/struct_extract.build_scenario`` (Perception obstacles incl. matched Prediction output,
     Planning profile, Control/health; window labels from the ground-truth collision + risk horizon).
  2. Produce the two aligned views every monitor family needs, over the SAME window set (all frames):
       * ``obstacles`` + ``ego_speed`` — the anchor-frame obstacle arrays for the surrogate metrics.
       * ``obs/mask/plan/aux``        — the K-frame look-back tensors for the learned monitors
         (via ``experiment/encoder.assemble`` with neg_stride=1 so it keeps every frame).
  3. If camera frames were captured (``agent/internal/camera/frames.jsonl``), align each window to the
     nearest frame by ``sim_t`` and fill ``image_paths`` for the vision monitors.

Note on the Prediction branch input: the Prediction module's output enters through the obstacle rows — the
``PREDICTION_COLS`` columns (e.g. Apollo's per-obstacle prediction priority from ``/apollo/prediction``).
Enriching the prediction features is done here/in the extractor (not in the monitors); the learned monitor
simply reads whichever columns ``features.PREDICTION_COLS`` designates.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..data import WindowBatch


def _lazy_extractors():
    """Import the Apollo-specific extraction modules lazily (heavy deps: cyber_record, pydantic)."""
    import sys
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from data_collection.extract import struct_extract, encoder
    return struct_extract, encoder


def _per_window_obstacles(scenario: dict) -> Tuple[List[np.ndarray], np.ndarray]:
    """Anchor-frame obstacle arrays + ego speed per window, aligned with assemble(neg_stride=1).

    Mirrors experiment/rq1_baselines.per_window_anchor: ego speed is taken from the plan profile's current
    speed column. Returns (obstacles, ego_speed) for one scenario's windows (all frames)."""
    obstacles: List[np.ndarray] = []
    ego_speed: List[float] = []
    for i in range(len(scenario["aux"])):
        obstacles.append(scenario["obs"][i])
        plan_i = scenario["plan"][i]
        ego_speed.append(float(plan_i[0, 3]) if len(plan_i) else 0.0)   # plan col 3 = current speed v
    return obstacles, np.asarray(ego_speed, dtype=float)


def _aligned_frame_paths(scenario_dir: str, sim_t: np.ndarray) -> Optional[List[str]]:
    """For each window ``sim_t``, the captured camera frame whose own sim_t is nearest. None if no camera."""
    cam = os.path.join(scenario_dir, "agent", "internal", "camera")
    manifest = os.path.join(cam, "frames.jsonl")
    if not os.path.exists(manifest):
        return None
    frames = [json.loads(line) for line in open(manifest) if line.strip()]
    if not frames:
        return None
    frame_t = np.array([f["sim_t"] for f in frames], dtype=float)
    order = np.argsort(frame_t)
    frame_t, files = frame_t[order], [frames[i]["file"] for i in order]
    idx = np.clip(np.searchsorted(frame_t, sim_t), 0, len(frame_t) - 1)
    # searchsorted gives the insertion point; pick whichever neighbour is closer in time
    idx_lo = np.clip(idx - 1, 0, len(frame_t) - 1)
    pick = np.where(np.abs(frame_t[idx] - sim_t) <= np.abs(frame_t[idx_lo] - sim_t), idx, idx_lo)
    return [os.path.join(cam, files[i]) for i in pick]


def scenario_to_batch(scenario_dir: str, sid: str, *, k_frames: int = 5,
                      with_images: bool = True) -> Optional[WindowBatch]:
    """Build a WindowBatch for ONE scenario recording, or None if it cannot be parsed.

    All monitor views share the same window set (every frame), so row i is the same window across
    ``obstacles``, the ``obs/mask/plan/aux`` tensors, ``image_paths``, ``y`` and ``sim_t``.
    """
    struct_extract, encoder = _lazy_extractors()
    scenario = struct_extract.build_scenario(scenario_dir, sid, with_images=with_images)
    if scenario is None:
        return None

    obstacles, ego_speed = _per_window_obstacles(scenario)
    encoder.K = k_frames
    OB, MK, PL, AX, y, _ = encoder.assemble([scenario], neg_stride=1)   # keep every frame
    sim_t = np.asarray(scenario["sim_t"], dtype=float)
    assert len(obstacles) == len(OB) == len(sim_t), "window views misaligned"

    # neg_stride=1 keeps every frame in order, so the soft label aligns 1:1 with the assembled windows.
    y_soft = np.asarray(scenario["y_soft"], float)
    assert len(y_soft) == len(OB), "y_soft/window misalignment"

    # per-obstacle tracks (aligned by id) for the track-based monitors
    from ..tracks import assemble_tracks
    obs_tracks, track_mask = assemble_tracks(scenario["obs"], sim_t, k_frames=k_frames, dt=0.2)

    # Camera comes from the cyber record itself (struct_extract with_images) — one frame per window,
    # aligned by sim_t. Fall back to the legacy agent/internal/camera jpgs only if the record had no camera.
    images = scenario.get("images") if with_images else None
    if images is not None:
        images = np.asarray(images, np.float32)
        assert len(images) == len(OB), "recorded-camera/window misalignment"
    image_paths = (_aligned_frame_paths(scenario_dir, sim_t)
                   if (with_images and images is None) else None)
    return WindowBatch(obstacles=obstacles, ego_speed=ego_speed,
                       obs=OB, mask=MK, plan=PL, aux=AX,
                       obs_tracks=obs_tracks, track_mask=track_mask,
                       images=images, image_paths=image_paths, y=y, y_soft=y_soft,
                       group=np.zeros(len(OB), dtype=int), sim_t=sim_t)


def scenarios_to_batch(items: Sequence[Tuple[str, str]], *, k_frames: int = 5,
                       with_images: bool = True) -> WindowBatch:
    """Concatenate many scenarios into one WindowBatch; ``group`` indexes the source scenario per window.

    ``items``: sequence of ``(scenario_dir, sid)``. Scenarios that fail to parse are skipped.
    """
    parts: List[WindowBatch] = []
    for gi, (scenario_dir, sid) in enumerate(items):
        b = scenario_to_batch(scenario_dir, sid, k_frames=k_frames, with_images=with_images)
        if b is None:
            continue
        b.group = np.full(len(b), gi, dtype=int)
        parts.append(b)
    if not parts:
        return WindowBatch()

    def cat(attr, concat=np.concatenate):
        vals = [getattr(p, attr) for p in parts]
        if any(v is None for v in vals):
            return None
        return concat(vals)

    obstacles: List[np.ndarray] = []
    image_paths: List[str] = []
    have_images = all(p.image_paths is not None for p in parts)
    for p in parts:
        obstacles.extend(p.obstacles)
        if have_images:
            image_paths.extend(p.image_paths)
    return WindowBatch(
        obstacles=obstacles,
        ego_speed=cat("ego_speed"),
        obs=cat("obs"), mask=cat("mask"), plan=cat("plan"), aux=cat("aux"),
        image_paths=image_paths if have_images else None,
        y=cat("y"), y_soft=cat("y_soft"), group=cat("group"), sim_t=cat("sim_t"),
    )
