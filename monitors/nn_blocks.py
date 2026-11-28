"""Shared neural building blocks for the FusionMonitor (module-output encoder, with/without vision).

This centralises the network and the supervised training/inference loop for the FusionMonitor
(``fusion_monitor.py``). Torch is imported lazily inside the factory/helpers so that merely importing the
``monitors`` package (e.g. to use the zero-training TTC/RSS surrogates) never requires torch.

Architecture built by :func:`build_network` — an explicit four-branch Perception/Prediction/Planning/
Control (P/P/P/C) encoder with a pluggable temporal aggregator. Perception and Prediction are SEPARATE
encoders over DISJOINT, native-only feature groups (``features.PERCEPTION_COLS`` vs
``features.PREDICTION_COLS``); the two are never mixed, and the hand-derived collision quantities
(``features.DERIVED_COLS``, e.g. the kinematic ttc_proxy) are NOT given to this monitor.

  Per frame (one planning tick):
    * Perception encoder : the obstacle set, native perception fields only -> learned-query attention pool.
    * Prediction encoder : the obstacle set, native prediction fields only (priority + predicted
                           trajectory) -> its OWN, separate attention pool.
    * Planning branch    : native ADCTrajectory outputs — the planned-trajectory PROFILE (the ``plan``
                           tensor) AND the planning SCALARS (ADCTrajectory scalars from the aux tensor,
                           ``features.PLANNING_SCALAR_COLS``) -> two MLPs, concatenated.
    * Control branch     : native ControlCommand scalars (the aux tensor, ``features.CONTROL_COLS``) -> MLP.
    * Ego branch         : native localization Pose state — ego velocity/acceleration/yaw rate (the aux
                           tensor, ``features.EGO_COLS``) -> MLP. The ego's own motion sets how dangerous a
                           given obstacle geometry is, so it is a first-class branch.
    The branch vectors are concatenated into a per-frame embedding.

  Across the K-frame look-back:
    * temporal="concat" : flatten the K embeddings -> MLP (order-aware, fixed K).
    * temporal="gru"    : feed the K embeddings as a sequence into a GRU -> last hidden state.
    * temporal="lstm"   : same with an LSTM.
    -> a single temporal vector -> (optionally concat an image embedding) -> collision logit.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import features as F

TEMPORAL_KINDS = ("concat", "gru", "lstm")


def build_network(d_obs: int, d_plan: int, d_aux: int, k_frames: int, *,
                  temporal: str = "concat", with_image: bool = False, image_only: bool = False,
                  perception_cols: Optional[Sequence[int]] = None,
                  prediction_cols: Optional[Sequence[int]] = None,
                  control_cols: Optional[Sequence[int]] = None,
                  planning_scalar_cols: Optional[Sequence[int]] = None,
                  ego_cols: Optional[Sequence[int]] = None,
                  frame_emb: int = 48, hidden: int = 32, pred_hidden: int = 16,
                  scalar_hidden: int = 16, temporal_dim: int = 64, image_emb: int = 32):
    """Build the four-branch P/P/P/C encoder (optionally + image branch) with the chosen temporal head.

    Returns an ``nn.Module`` whose forward is ``(OB, MK, PL, AX)`` or, when ``with_image``,
    ``(OB, MK, PL, AX, IMG)`` and returns a per-window collision logit of shape ``(B,)``.
    The obstacle tensor OB is split by column group into the Perception and Prediction encoders; the aux
    tensor AX is split into the Control branch (``control_cols``) and the Planning scalar branch
    (``planning_scalar_cols``); PL is the Planning trajectory profile.
    """
    import torch
    import torch.nn as nn

    assert temporal in TEMPORAL_KINDS, f"temporal must be one of {TEMPORAL_KINDS}"
    perception_cols = list(perception_cols if perception_cols is not None else F.PERCEPTION_COLS)
    prediction_cols = list(prediction_cols if prediction_cols is not None else F.PREDICTION_COLS)
    control_cols = list(control_cols if control_cols is not None else F.CONTROL_COLS)
    planning_scalar_cols = list(planning_scalar_cols if planning_scalar_cols is not None else F.PLANNING_SCALAR_COLS)
    ego_cols = list(ego_cols if ego_cols is not None else F.EGO_COLS)

    class AttentionPool(nn.Module):
        """Permutation-invariant pooling of a masked obstacle set via a single learned query."""

        def __init__(self, d_in: int, h: int):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
            self.query = nn.Parameter(torch.randn(h) * 0.1)
            self.key_value = nn.Linear(h, 2 * h)

        def forward(self, x, mask):                       # x:(B,N,d_in)  mask:(B,N) 1=real,0=pad
            e = self.mlp(x)
            key, value = self.key_value(e).chunk(2, dim=-1)
            logits = (key * self.query).sum(-1) / (key.shape[-1] ** 0.5)
            logits = logits.masked_fill(mask < 0.5, -1e9)  # pad obstacles get zero attention weight
            attn = torch.softmax(logits, dim=-1).unsqueeze(-1)
            has_obstacle = (mask.sum(1, keepdim=True) > 0).float()
            return (attn * value).sum(1) * has_obstacle    # zeroed if the frame has no obstacle

    class TemporalHead(nn.Module):
        """Aggregate the K per-frame embeddings into one vector (concat MLP / GRU / LSTM)."""

        def __init__(self, kind: str, emb: int, k: int, out: int):
            super().__init__()
            self.kind = kind
            if kind == "concat":
                self.net = nn.Sequential(nn.Linear(emb * k, out), nn.ReLU())
            elif kind == "gru":
                self.net = nn.GRU(emb, out, batch_first=True)
            else:  # lstm
                self.net = nn.LSTM(emb, out, batch_first=True)

        def forward(self, frames: List["torch.Tensor"]):  # list of (B, emb), length k
            if self.kind == "concat":
                return self.net(torch.cat(frames, dim=-1))
            seq = torch.stack(frames, dim=1)               # (B, k, emb) — oldest..newest
            output, hidden = self.net(seq)
            if self.kind == "lstm":
                hidden = hidden[0]                          # (h_n, c_n) -> take h_n
            return hidden[-1]                               # last layer's final hidden state (B, out)

    class ImageEncoder(nn.Module):
        """Small CNN embedding of the current camera frame."""

        def __init__(self, out: int):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            self.fc = nn.Sequential(nn.Linear(32, out), nn.ReLU())

        def forward(self, img):                            # img:(B,3,H,W)
            return self.fc(self.cnn(img))

    class PPPCEncoder(nn.Module):
        """Four-branch P/P/P/C encoder + temporal head (+ optional image branch) -> collision logit."""

        def __init__(self):
            super().__init__()
            # P (perception): obstacle set, native perception columns -> attention pool
            self.perception = AttentionPool(len(perception_cols), hidden)
            # P (prediction): obstacle set, native prediction columns -> its own attention pool
            self.prediction = AttentionPool(len(prediction_cols), pred_hidden)
            # P (planning): native ADCTrajectory outputs — trajectory PROFILE + planning SCALARS (two MLPs)
            self.planning_traj = nn.Sequential(nn.Linear(d_plan, hidden), nn.ReLU())
            self.planning_scalars = nn.Sequential(nn.Linear(len(planning_scalar_cols), scalar_hidden), nn.ReLU())
            # C (control): native ControlCommand scalars -> MLP
            self.control = nn.Sequential(nn.Linear(len(control_cols), scalar_hidden), nn.ReLU())
            # E (ego): native localization Pose state (ego velocity/acceleration/yaw rate) -> MLP
            self.ego = nn.Sequential(nn.Linear(len(ego_cols), scalar_hidden), nn.ReLU())
            self.frame_fuse = nn.Sequential(
                nn.Linear(hidden + pred_hidden + hidden + scalar_hidden + scalar_hidden + scalar_hidden,
                          frame_emb), nn.ReLU())
            self.temporal = TemporalHead(temporal, frame_emb, k_frames, temporal_dim)
            self.image_only = image_only                  # pure-vision baseline: ignore the P/P/P/C branches
            self.with_image = with_image
            use_img = with_image or image_only
            self.image = ImageEncoder(image_emb) if use_img else None
            self.dropout = nn.Dropout(0.2)
            self.out = nn.Linear((0 if image_only else temporal_dim) + (image_emb if use_img else 0), 1)
            # column selectors kept as plain python lists (torch advanced-indexes the last dim directly).
            self._perc_cols = perception_cols
            self._pred_cols = prediction_cols
            self._control_cols = control_cols
            self._planning_scalar_cols = planning_scalar_cols
            self._ego_cols = ego_cols
            self.k_frames = k_frames

        def encode_frame(self, obs, mask, plan, aux):
            perc_vec = self.perception(obs[..., self._perc_cols], mask)
            pred_vec = self.prediction(obs[..., self._pred_cols], mask)
            # Planning branch = trajectory profile embedding + planning-scalar embedding
            plan_vec = self.planning_traj(plan)
            plan_scalar_vec = self.planning_scalars(aux[..., self._planning_scalar_cols])
            # Control branch = native control scalars
            ctrl_vec = self.control(aux[..., self._control_cols])
            # Ego branch = native localization ego state
            ego_vec = self.ego(aux[..., self._ego_cols])
            return self.frame_fuse(torch.cat(
                [perc_vec, pred_vec, plan_vec, plan_scalar_vec, ctrl_vec, ego_vec], dim=-1))

        def forward(self, OB, MK, PL, AX, IMG=None):
            if self.image_only:                            # pure-vision: skip P/P/P/C entirely
                assert IMG is not None, "image_only=True but no image tensor passed"
                return self.out(self.dropout(self.image(IMG))).squeeze(-1)
            frames = [self.encode_frame(OB[:, k], MK[:, k], PL[:, k], AX[:, k])
                      for k in range(self.k_frames)]
            h = self.temporal(frames)
            if self.with_image:
                assert IMG is not None, "with_image=True but no image tensor passed"
                h = torch.cat([h, self.image(IMG)], dim=-1)
            return self.out(self.dropout(h)).squeeze(-1)

    return PPPCEncoder()


TRACK_ARCHS = ("track_gru", "track_transformer")


def build_track_network(d_obs: int, d_plan: int, d_aux: int, k_frames: int, *,
                        arch: str = "track_gru",
                        perception_cols: Optional[Sequence[int]] = None,
                        prediction_cols: Optional[Sequence[int]] = None,
                        control_cols: Optional[Sequence[int]] = None,
                        planning_scalar_cols: Optional[Sequence[int]] = None,
                        ego_cols: Optional[Sequence[int]] = None,
                        hidden: int = 48, scalar_hidden: int = 16, heads: int = 4):
    """Track-based obstacle encoder: model each obstacle's K-frame trajectory FIRST, then pool across
    obstacles — the inverse of the frame-pooled model, so per-obstacle motion ("this car is drifting into
    my lane") is preserved. ``arch``:
      * "track_gru"         : a shared GRU over each obstacle's K-frame sequence -> attention pool over obstacles.
      * "track_transformer" : factorised spatio-temporal attention — temporal self-attention within each
                              track, then self-attention across obstacles -> pool.
    The ego / planning / control branches read the CURRENT frame's native scalars (last look-back frame).

    Forward signature: ``(OB_tracks, track_mask, PL, AX)`` where OB_tracks is (B, MAX_OBS, K, D_OBS),
    track_mask is (B, MAX_OBS, K), PL is (B, K, D_PLAN) and AX is (B, K, D_AUX); returns a logit (B,).
    """
    import torch
    import torch.nn as nn

    assert arch in TRACK_ARCHS, f"arch must be one of {TRACK_ARCHS}"
    perception_cols = list(perception_cols if perception_cols is not None else F.PERCEPTION_COLS)
    prediction_cols = list(prediction_cols if prediction_cols is not None else F.PREDICTION_COLS)
    control_cols = list(control_cols if control_cols is not None else F.CONTROL_COLS)
    planning_scalar_cols = list(planning_scalar_cols if planning_scalar_cols is not None else F.PLANNING_SCALAR_COLS)
    ego_cols = list(ego_cols if ego_cols is not None else F.EGO_COLS)

    class MaskedAttnPool(nn.Module):
        """Pool a set of per-obstacle vectors with a learned query, masking absent obstacles."""

        def __init__(self, d):
            super().__init__()
            self.query = nn.Parameter(torch.randn(d) * 0.1)
            self.key_value = nn.Linear(d, 2 * d)

        def forward(self, z, present):                    # z:(B,M,d)  present:(B,M) bool/float
            key, value = self.key_value(z).chunk(2, dim=-1)
            logits = (key * self.query).sum(-1) / (key.shape[-1] ** 0.5)
            logits = logits.masked_fill(present < 0.5, -1e9)
            attn = torch.softmax(logits, dim=-1).unsqueeze(-1)
            has = (present.sum(1, keepdim=True) > 0).float()
            return (attn * value).sum(1) * has

    class TrackEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            # per-frame per-obstacle embedding: SEPARATE perception / prediction encoders (kept distinct)
            self.perc = nn.Sequential(nn.Linear(len(perception_cols), hidden), nn.ReLU())
            self.pred = nn.Sequential(nn.Linear(len(prediction_cols), hidden), nn.ReLU())
            self.frame = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU())
            # per-obstacle TEMPORAL encoder over the K-frame track
            if arch == "track_gru":
                self.temporal = nn.GRU(hidden, hidden, batch_first=True)
            else:  # track_transformer: temporal self-attention within each track
                layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden,
                                                   batch_first=True, dropout=0.1)
                self.temporal = nn.TransformerEncoder(layer, num_layers=1)
                self.cross = nn.TransformerEncoder(                       # cross-obstacle self-attention
                    nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden,
                                               batch_first=True, dropout=0.1), num_layers=1)
            self.pool = MaskedAttnPool(hidden)
            # ego / planning / control from the CURRENT frame (last look-back frame)
            self.planning_traj = nn.Sequential(nn.Linear(d_plan, hidden), nn.ReLU())
            self.planning_scalars = nn.Sequential(nn.Linear(len(planning_scalar_cols), scalar_hidden), nn.ReLU())
            self.control = nn.Sequential(nn.Linear(len(control_cols), scalar_hidden), nn.ReLU())
            self.ego = nn.Sequential(nn.Linear(len(ego_cols), scalar_hidden), nn.ReLU())
            self.head_hidden = nn.Sequential(
                nn.Linear(hidden + hidden + scalar_hidden + scalar_hidden + scalar_hidden, 64), nn.ReLU())
            self.dropout = nn.Dropout(0.2)
            self.out = nn.Linear(64, 1)
            self.arch = arch

        def forward(self, OB_tracks, track_mask, PL, AX):
            B, M, K, _ = OB_tracks.shape
            # per-frame per-obstacle embedding (perception + prediction, separate encoders)
            e_perc = self.perc(OB_tracks[..., perception_cols])
            e_pred = self.pred(OB_tracks[..., prediction_cols])
            e = self.frame(torch.cat([e_perc, e_pred], dim=-1))          # (B,M,K,hidden)
            present_frame = track_mask                                   # (B,M,K)
            present_obst = (present_frame.sum(-1) > 0).float()           # (B,M) obstacle present in any frame

            seq = e.reshape(B * M, K, -1)
            if self.arch == "track_gru":
                _, h_n = self.temporal(seq)
                z = h_n[-1].reshape(B, M, -1)                            # per-obstacle track embedding
            else:
                pad = (present_frame.reshape(B * M, K) < 0.5)            # True where padded frame
                pad[pad.all(dim=1)] = False                             # avoid all-masked rows (NaN softmax)
                t_out = self.temporal(seq, src_key_padding_mask=pad)     # temporal self-attn within track
                z = t_out[:, -1].reshape(B, M, -1)                       # take the current frame's token
                cross_pad = (present_obst < 0.5)                         # (B,M) absent obstacles
                cross_pad[cross_pad.all(dim=1)] = False                  # no obstacle in window -> unmask (pool zeros it)
                z = self.cross(z, src_key_padding_mask=cross_pad)        # cross-obstacle self-attn

            scene = self.pool(z, present_obst)                           # pool over obstacles
            cur = -1                                                     # current frame index in PL/AX
            plan_vec = self.planning_traj(PL[:, cur])
            plan_scalar_vec = self.planning_scalars(AX[:, cur][..., planning_scalar_cols])
            ctrl_vec = self.control(AX[:, cur][..., control_cols])
            ego_vec = self.ego(AX[:, cur][..., ego_cols])
            h = self.head_hidden(torch.cat([scene, plan_vec, plan_scalar_vec, ctrl_vec, ego_vec], dim=-1))
            return self.out(self.dropout(h)).squeeze(-1)

    return TrackEncoder()


def train_supervised(model, inputs: Tuple[np.ndarray, ...], y: np.ndarray, *,
                     epochs: int, lr: float, batch_size: int, seed: int, device: str):
    """Train ``model`` with class-balanced BCE. ``inputs`` are the forward args (np arrays); ``y`` labels."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)
    pos_weight = float((len(y) - y.sum()) / max(int(y.sum()), 1))   # up-weight rare positives
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.Adam(model.parameters(), lr, weight_decay=1e-4)

    def t(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    idx = np.arange(len(y))
    for _ in range(epochs):
        model.train()
        np.random.shuffle(idx)
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            opt.zero_grad()
            logit = model(*[t(x[b]) for x in inputs])
            loss_fn(logit, t(y[b])).backward()
            opt.step()
    model.eval()
    return model


def predict(model, inputs: Tuple[np.ndarray, ...], *, device: str, batch_size: int = 1024,
            temperature: float = 1.0) -> np.ndarray:
    """Return the sigmoid collision probability per window for the given forward ``inputs`` (np arrays).
    ``temperature`` (T>0) divides the logits before the sigmoid (temperature scaling) — T=1 is a no-op; T>1
    softens over-confident scores for calibration. NOTE: monotonic, so it leaves ROC / quantile-threshold
    metrics unchanged and only affects calibration (ECE/Brier) and fixed-score-threshold decisions."""
    import torch

    model.eval()                      # inference MUST disable dropout — otherwise every call is random (~0.33/window)

    def t(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    n = len(inputs[0])
    out: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = slice(i, i + batch_size)
            out.append(torch.sigmoid(model(*[t(x[b]) for x in inputs]) / temperature).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit_temperature(model, inputs: Tuple[np.ndarray, ...], y: np.ndarray, *, device: str,
                    batch_size: int = 1024) -> float:
    """Platt/temperature scaling: find T>0 minimising BCE(sigmoid(logit/T), y) on a held-out (val) set.
    Standard single-parameter post-hoc calibration — fit on val SAFE+hazard frames, applied at score time."""
    import torch

    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(inputs[0]), batch_size):
            b = slice(i, i + batch_size)
            logits.append(model(*[torch.as_tensor(x[b], device=device, dtype=torch.float32)
                                  for x in inputs]).detach())
    z = torch.cat(logits).to(device)
    yt = torch.as_tensor(y, device=device, dtype=torch.float32)
    logT = torch.zeros(1, device=device, requires_grad=True)          # optimise log T (keeps T>0)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=60)
    lossf = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = lossf(z / torch.exp(logT), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(logT).item())
