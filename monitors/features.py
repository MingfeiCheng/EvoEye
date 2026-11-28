"""Feature schema — the single source of truth for the per-window tensors the monitors consume.

Every monitor in this package is evaluated on the SAME windows, extracted once by
``scenario_gen.experiment.struct_extract.build_scenario`` from an Apollo cyber recording. A window is
one planning tick plus a short look-back; its contents are four aligned arrays:

  obs  : (n_obstacles, D_OBS)  per-obstacle state in the EGO frame (perception + matched prediction)
  plan : (n_plan_pts, D_PLAN)  the ego planned-trajectory profile
  aux  : (D_AUX,)              ego control + module-health scalars
  y    : {0,1}                 window label — 1 iff within the risk horizon before a ground-truth collision

The surrogate-metric monitors (TTC, RSS) read individual columns of ``obs`` by NAME via the indices
below, so the column layout lives in exactly one place. The indices mirror ``struct_extract.OBS_ATTRS``;
keep the two in sync if that extractor changes.

Geometry convention (ego-centric, Apollo frame):
  * +longitudinal = ahead of the ego, +lateral = to the ego's left.
  * ``range`` is the center-to-center Euclidean distance; ``surface_gap`` subtracts both bounding radii,
    i.e. surface_gap = range - (EGO_RADIUS + obstacle_radius).  surface_gap <= 0 means the two bounding
    circles overlap (a circle-approximation of contact — see the caveat in ttc.py / rss.py).
  * ``closing`` is the range rate projected on the line of sight: > 0 means the gap is shrinking.
"""
from __future__ import annotations

# Column indices into the per-obstacle ``obs`` row (must match struct_extract.OBS_ATTRS).
# Each column is tagged with the ADS module it comes from — Perception (observed state) or Prediction
# (predicted future). Columns are append-only: 0-13 are the original layout; 14-26 complete the feature
# set with the obstacle's bounding size (perception) and its PREDICTED TRAJECTORY (prediction).
#
# --- Perception: the obstacle's observed state (from /apollo/perception/obstacles) ---
LONGITUDINAL = 0   # along-ego distance to obstacle center (m), + = ahead
LATERAL      = 1   # cross-ego distance to obstacle center (m), + = left
RANGE        = 2   # center-to-center Euclidean distance (m)
SURFACE_GAP  = 3   # range - (ego_radius + obstacle_radius) (m); <=0 => bounding circles overlap
CLOSING      = 4   # line-of-sight closing speed (m/s), + = approaching
REL_VX       = 5   # relative velocity, ego-longitudinal component (m/s)
REL_VY       = 6   # relative velocity, ego-lateral component (m/s), + = moving left relative to ego
REL_HEADING  = 7   # obstacle heading relative to ego (rad)
OBS_SPEED    = 8   # obstacle absolute speed (m/s)
TTC_PROXY    = 9   # kinematic time-to-collision proxy (surface_gap / closing) (s); 99 = not approaching
IN_CORRIDOR  = 10  # 1.0 iff |lateral| < LATERAL_CORRIDOR (obstacle shares the ego's path corridor)
TRACKING_TIME = 11 # how long the obstacle has been tracked (s)
TYPE_ID      = 12  # Apollo perception obstacle class id
# --- Prediction: the obstacle's priority (from /apollo/prediction) ---
PRED_PRIORITY = 13 # Apollo prediction priority for this obstacle
# --- Perception: the obstacle's bounding size ---
OBS_LENGTH   = 14  # obstacle bounding-box length (m)
OBS_WIDTH    = 15  # obstacle bounding-box width (m)
OBS_HEIGHT   = 16  # obstacle bounding-box height (m)
# --- Prediction: the obstacle's most-likely PREDICTED TRAJECTORY (sampled at +1/2/3 s) ---
PRED_IS_STATIC = 17  # 1.0 if Prediction marks the obstacle static / gives no trajectory
PRED_TRAJ_PROB = 18  # probability of the most-likely predicted trajectory [0, 1]
PRED_LON_1S  = 19    # predicted position at +1 s, in the CURRENT ego frame: longitudinal (m)
PRED_LAT_1S  = 20    # predicted position at +1 s: lateral (m)
PRED_LON_2S  = 21    # predicted position at +2 s: longitudinal (m)
PRED_LAT_2S  = 22    # predicted position at +2 s: lateral (m)
PRED_LON_3S  = 23    # predicted position at +3 s: longitudinal (m)
PRED_LAT_3S  = 24    # predicted position at +3 s: lateral (m)
PRED_SPEED_2S = 25   # predicted speed at +2 s (m/s)
PRED_REL_HEADING_3S = 26  # predicted heading at +3 s relative to the current ego heading (rad)
# --- Perception: NATIVE proto fields (velocity/acceleration/sub_type), ego frame ---
OBS_VEL_LON  = 27  # native proto velocity, rotated to ego frame: longitudinal (m/s)
OBS_VEL_LAT  = 28  # native proto velocity, rotated to ego frame: lateral (m/s)
OBS_ACC_LON  = 29  # native proto acceleration, rotated to ego frame: longitudinal (m/s^2)
OBS_ACC_LAT  = 30  # native proto acceleration, rotated to ego frame: lateral (m/s^2)
OBS_SUB_TYPE = 31  # native perception sub_type enum
# --- Prediction: remaining native PredictionObstacle fields ---
PRED_INTENT = 32           # native ObstacleIntent.type enum (0=UNKNOWN..4=CHANGE_LANE..); a direct cut-in cue when emitted
PRED_PREDICTED_PERIOD = 33 # native predicted_period: prediction horizon length (s)
PRED_INTERACTIVE_TAG = 34  # native ObstacleInteractiveTag.interactive_tag enum
# --- Bookkeeping (NOT a learned feature): aligns the same obstacle across frames into a track ---
OBS_ID = 35                # native perception obstacle id

D_OBS = 36

# Grouping of the per-obstacle columns by ADS module, so the learned monitor feeds a SEPARATE, dedicated
# encoder per module: a Perception encoder over PERCEPTION_COLS and a Prediction encoder over
# PREDICTION_COLS. The two groups are DISJOINT — perception and prediction are never mixed into one block.
#
# IMPORTANT (native vs derived): the learned monitor is fed ONLY Apollo's NATIVE variables — the raw fields
# the recording actually provides (see modules/perception/proto/perception_obstacle.proto and
# modules/prediction/proto), at most rotated/translated into the ego frame. We do NOT give it any quantity
# we compute ourselves: the hand-derived collision metrics (DERIVED_COLS) — range, surface_gap, closing,
# the kinematic ttc_proxy, the corridor flag — AND the derived kinematics rel_vx/rel_vy (a velocity
# subtraction) and obs_speed (a magnitude), none of which are proto fields. Those stay in the obstacle row
# ONLY so the surrogate monitors (TTC, RSS) can read them. The perception encoder instead reads the native
# proto velocity/acceleration (rotated to the ego frame, cols 27-30) and sub_type.

# --- Perception encoder input: NATIVE PerceptionObstacle proto fields (ego frame only; no self-computed) ---
PERCEPTION_COLS = [LONGITUDINAL, LATERAL,                 # native position (proto position, ego frame)
                   OBS_VEL_LON, OBS_VEL_LAT,              # native velocity (proto velocity, ego frame)
                   OBS_ACC_LON, OBS_ACC_LAT,              # native acceleration (proto acceleration, ego frame)
                   REL_HEADING,                           # native heading (proto theta, relative to ego)
                   OBS_LENGTH, OBS_WIDTH, OBS_HEIGHT,     # native bounding size
                   TYPE_ID, OBS_SUB_TYPE, TRACKING_TIME]  # native class, sub-class, track age

# --- Prediction encoder input: NATIVE Prediction-module output (priority + predicted trajectory + intent/
#     period/tag, ego frame). We include ALL native PredictionObstacle fields the recording can carry; some
#     (intent) are empty in the current data but become informative as soon as the source populates them. ---
PREDICTION_COLS = [PRED_PRIORITY, PRED_IS_STATIC, PRED_TRAJ_PROB,
                   PRED_LON_1S, PRED_LAT_1S, PRED_LON_2S, PRED_LAT_2S, PRED_LON_3S, PRED_LAT_3S,
                   PRED_SPEED_2S, PRED_REL_HEADING_3S,
                   PRED_INTENT, PRED_PREDICTED_PERIOD, PRED_INTERACTIVE_TAG]

# --- Hand-derived quantities (NOT proto fields): used ONLY by the surrogate monitors (TTC, RSS); never
#     fed to the learned monitor. range/surface_gap/closing/ttc_proxy/in_corridor embed our collision
#     model; rel_vx/rel_vy are a velocity subtraction; obs_speed is a magnitude. ---
DERIVED_COLS = [RANGE, SURFACE_GAP, CLOSING, REL_VX, REL_VY, OBS_SPEED, TTC_PROXY, IN_CORRIDOR]


# =====================================================================================================
# Planning and Control feature schemas (the two non-obstacle branches), all NATIVE proto fields.
#
# Planning branch has TWO native inputs: the trajectory PROFILE (the ``plan`` tensor: TrajectoryPoint
# fields sampled along the planned path) and per-frame planning SCALARS (ADCTrajectory scalars, in the
# aux tensor). Control branch reads native ControlCommand scalars (also in the aux tensor). The aux vector
# concatenates control (first) then planning scalars; the two groups are routed to their own branch.
# =====================================================================================================

# --- Planning trajectory profile (the ``plan`` tensor): native common.TrajectoryPoint fields, ego frame ---
PLAN_ATTRS = ["longitudinal", "lateral", "rel_heading", "v", "a", "da", "steer", "kappa"]  # per sampled point

# --- Control branch input: native ControlCommand fields (columns 0-9 of the aux vector) ---
CONTROL_COLS = list(range(0, 10))
# --- Planning branch scalar input: native ADCTrajectory scalars (columns 10-17 of the aux vector) ---
PLANNING_SCALAR_COLS = list(range(10, 18))
# --- Ego branch input: native localization Pose state (columns 18-22 of the aux vector) ---
#     ego velocity/acceleration (ego frame) + yaw rate. The ego's own motion is a first-class branch:
#     the same obstacle geometry is dangerous at high ego speed and benign at low speed.
EGO_COLS = list(range(18, 23))

# Ego bounding radius used by struct_extract when forming ``surface_gap`` (so monitors that reconstruct
# per-axis surface gaps from range/gap stay consistent with the extractor's circle approximation).
# These mirror the constants in scenario_gen.ns_monitor.features.extractor; import them from there if you
# prefer a hard link over these copies.
EGO_RADIUS = 2.6827       # = _EGO_R  (half-diagonal of the ego bounding box)
LATERAL_CORRIDOR = 1.455  # = _LATERAL_CORRIDOR  (ego half-width + 0.4 m margin)
