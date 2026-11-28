"""struct_extract.py — STAGE A (apollo env): structured per-frame extraction for the 4-branch encoder.

Per planning frame keeps:
  • obstacles  : [n × 14] per perception obstacle in EGO frame (perception + matched prediction priority)
  • plan       : [6 × 8]  planned trajectory sampled at +0.5/1/1.5/2/2.5/3s, EGO frame (spatial + dynamics)
  • aux        : [6]      control(brake/throttle/steer) + status(fallback/rss) + ST-margin(model-optional)
  • sim_t      : SIM-time of the frame (NN-mapped from ego-xy to the observation gap_series)
  • y          : 1 if in pre-collision approach band [t_haz - horizon, t_haz), else 0

Dumps results/_eval_cache/struct_<scen>_<sampler>.pkl. Run:
  .venvs/apollo/bin/python -m data_collection.extract.struct_extract cutin
"""
from __future__ import annotations
import bisect, glob, io, math, os, pickle, sys
import numpy as np
from loguru import logger

from data_collection.recording.recordio import iter_ticks, _record_parts
from data_collection.monitor_core.features.extractor import PPPCFeatureExtractor, _EGO_R, _radius, _LATERAL_CORRIDOR
from data_collection.recording import safety
from data_collection.recording.recording import find_record, CAMERA_COMPRESSED_CHANNEL


def _record_camera(rec, img_hw):
    """Read the front camera's compressed image frames straight from the cyber record (no side jpg dump).
    Returns ``(times, frames)`` where ``times`` is the per-frame record time (s) and ``frames`` is
    ``(K, 3, H, W)`` float in [0, 1], resized to ``img_hw``. The camera lives in the record itself, so the
    image monitors (SelfOracle, Ours+Image) need no separate ``agent/internal/camera`` jpgs."""
    from cyber_record.record import Record
    from PIL import Image
    H, W = img_hw
    ts, frames = [], []
    for part in _record_parts(rec):
        try:
            for _topic, msg, t in Record(str(part)).read_messages(topics=[CAMERA_COMPRESSED_CHANNEL]):
                im = Image.open(io.BytesIO(msg.data)).convert("RGB").resize((W, H))
                frames.append((np.asarray(im, np.float32) / 255.0).transpose(2, 0, 1))
                ts.append(t / 1e9)
        except Exception:
            continue    # chunk-tolerant
    return np.array(ts, float), (np.stack(frames) if frames else np.empty((0, 3, H, W), np.float32))

ROOT = "/data/d/mingfeicheng/github/DriveBoundary/Drivora"
CACHE = os.path.join(ROOT, "results", "_eval_cache")
HORIZON = 3.0; GUARD = 0.0
# Re-confirm the collision time from the OBSERVED ego-NPC surface gap (ground truth), independent of the
# simulator's collision flag: a frame counts as contact when the surface gap <= COLLISION_GAP (<= 0.1 m).
# This corrects mislabelled runs (simulator flag wrong / false-positive collision sensor) — the hazard
# time t_v used for the labels is the first frame whose observed gap <= 0.1 m.
COLLISION_GAP = 0.1

# Per-obstacle feature row (ego frame). Grouped by the ADS module that produces each field:
#   PERCEPTION (cols 0-12, 14-16): the obstacle's observed state from /apollo/perception/obstacles —
#     ego-frame position, range, surface gap, relative velocity, heading, speed, a kinematic TTC proxy,
#     whether it shares the ego corridor, how long it has been tracked, its class, AND its bounding size.
#   PREDICTION (col 13, 17-26): the obstacle's predicted future from /apollo/prediction — the Prediction
#     module's per-obstacle priority, whether it is predicted static, the probability of its most-likely
#     predicted trajectory, and that trajectory SAMPLED at +1/2/3 s (future position in the CURRENT ego
#     frame, future speed, future heading) so the monitor sees WHERE the ADS expects the obstacle to go.
# Columns are append-only: 0-13 are the original layout (so TTC/RSS and older caches stay valid); 14+ were
# added to make the feature set complete. Re-extract (rebuild the pkls) to populate the new columns.
OBS_ATTRS = [
    # --- perception: observed kinematic state (cols 0-12) ---
    "longitudinal", "lateral", "range", "surface_gap", "closing", "rel_vx", "rel_vy",
    "rel_heading", "obs_speed", "ttc_proxy", "in_corridor", "tracking_time", "type_id",
    # --- prediction: per-obstacle priority (col 13) ---
    "pred_priority",
    # --- perception: bounding size (cols 14-16) ---
    "obs_length", "obs_width", "obs_height",
    # --- prediction: most-likely predicted trajectory (cols 17-26) ---
    "pred_is_static",        # 1.0 if Prediction marks the obstacle static / gives no trajectory
    "pred_traj_prob",        # probability of the most-likely predicted trajectory
    "pred_lon_1s", "pred_lat_1s",   # predicted position at +1 s, in the CURRENT ego frame (m)
    "pred_lon_2s", "pred_lat_2s",   # predicted position at +2 s
    "pred_lon_3s", "pred_lat_3s",   # predicted position at +3 s
    "pred_speed_2s",         # predicted speed at +2 s (m/s)
    "pred_rel_heading_3s",   # predicted heading at +3 s relative to the current ego heading (rad)
    # --- perception: NATIVE proto fields in the ego frame (cols 27-31) ---
    # These are the raw PerceptionObstacle fields (velocity, acceleration, sub_type), rotated into the ego
    # frame where needed — NOT hand-computed quantities. They replace the derived rel_vx/rel_vy/obs_speed
    # for the learned monitor's perception encoder, which must see only native recording variables.
    "obs_vel_lon", "obs_vel_lat",   # NATIVE velocity (proto velocity), rotated to the ego frame (m/s)
    "obs_acc_lon", "obs_acc_lat",   # NATIVE acceleration (proto acceleration), rotated to the ego frame (m/s^2)
    "obs_sub_type",                 # NATIVE perception sub_type enum
    # --- prediction: remaining NATIVE PredictionObstacle fields (cols 32-34) ---
    # Included for completeness even though our current recordings leave some empty/constant (intent is
    # not emitted -> UNKNOWN=0; predicted_period and interactive_tag are populated). They carry signal
    # as soon as the prediction source populates them (e.g. intent=CHANGE_LANE is a direct cut-in cue).
    "pred_intent",             # NATIVE ObstacleIntent.type enum (0=UNKNOWN,1=STOP,2=STATIONARY,3=MOVING,4=CHANGE_LANE,...)
    "pred_predicted_period",   # NATIVE predicted_period: length of the prediction horizon (s)
    "pred_interactive_tag",    # NATIVE ObstacleInteractiveTag.interactive_tag enum
    # --- bookkeeping (col 35): NOT a learned feature; used to align the SAME obstacle across frames ---
    "obs_id",                  # NATIVE perception obstacle id (for building per-obstacle tracks)
]
D_OBS = len(OBS_ATTRS)                       # 36  (col 35 = obs_id, bookkeeping for track alignment)
_PRED_HORIZONS = (1.0, 2.0, 3.0)             # seconds ahead at which the predicted trajectory is sampled
# Planning trajectory profile — NATIVE common.TrajectoryPoint fields (from planning.proto ADCTrajectory),
# sampled at +0.5..3.0 s and expressed in the ego frame. All native (position/heading rotated to ego).
PLAN_OFFSETS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
PLAN_ATTRS = ["longitudinal", "lateral", "rel_heading", "v", "a", "da", "steer", "kappa"]
D_PLAN = len(PLAN_ATTRS)                     # 8

# Per-frame scalar features, split by module and NATIVE-only:
#   Control  (control_cmd.proto ControlCommand): throttle, brake, steering, speed, acceleration, gear, ...
#   Planning (planning.proto ADCTrajectory scalars): is_replan, trajectory_type, path length/time, estop, ...
# No self-computed quantities (the old abs(steer) / is_fallback bool / ST-margin / perception-health counts
# are dropped). The aux vector concatenates the two groups; the monitor routes each to its own branch.
CONTROL_ATTRS = ["ctl_throttle", "ctl_brake", "ctl_steering_target", "ctl_steering_rate",
                 "ctl_speed", "ctl_acceleration", "ctl_gear_location", "ctl_parking_brake",
                 "ctl_is_in_safe_mode", "ctl_trajectory_fraction"]            # 10, native control_cmd
PLAN_SCALAR_ATTRS = ["plan_is_replan", "plan_trajectory_type", "plan_total_path_length",
                     "plan_total_path_time", "plan_gear", "plan_is_estop",
                     "plan_car_in_dead_end", "plan_rss_is_safe"]              # 8, native ADCTrajectory
# Ego vehicle state — NATIVE localization.proto Pose fields (linear velocity/acceleration in the ego
# frame, yaw rate). The ego's own motion is a first-class input (its speed/accel set how dangerous a
# given obstacle geometry is), so it gets its own branch.
EGO_ATTRS = ["ego_vel_lon", "ego_vel_lat", "ego_acc_lon", "ego_acc_lat", "ego_yaw_rate"]   # 5, native Pose
AUX_ATTRS = CONTROL_ATTRS + PLAN_SCALAR_ATTRS + EGO_ATTRS
D_AUX = len(AUX_ATTRS)                        # 23

# --- scenario labelling: HARD within the horizon, SOFT exponential tail before it ---
# The training target is a plateau of 1 over the HORIZON seconds just before the (re-confirmed) collision,
# then a smooth exponential decay for earlier frames:
#     y_t = 1                           if  0 <= TTE_t <= HORIZON        (hard pre-collision window)
#         = exp(-(TTE_t - HORIZON)/tau) if  TTE_t > HORIZON              (soft decaying tail)
# TTE_t is the time until the collision. The hard label ``y`` (used for evaluation) is the plateau only;
# ``y_soft`` additionally carries the decaying tail so the monitor learns risk rising ahead of the window.
SOFT_LABEL_TAU = 1.0         # time constant (s) of the exp decay in the pre-horizon tail

POOLS_BY_SCEN = {
    "cutin": {
        "v3":       ["results/rep1/cutin_rhbv3", "results/rep2/cutin_rhbv3", "results/rep3/cutin_rhbv3"],
        "uniform":  ["results/rep1/cutin_uniform", "results/rep2/cutin_uniform"],
        "avfuzzer": ["results/rep1/cutin_avfuzzer", "results/rep2/cutin_avfuzzer"],
    },
    "intersection": {
        "v3":       ["results/rep1/intersection_rhbv3", "results/rep2/intersection_rhbv3"],
        "uniform":  ["results/rep1/intersection_uniform"],
        "avfuzzer": ["results/rep1/intersection_avfuzzer"],
    },
}


def _wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def _most_likely_trajectory(pred_obstacle):
    """Return the highest-probability predicted ``Trajectory`` with points, or None (static/empty)."""
    best = None
    for tr in pred_obstacle.trajectory:
        if not tr.trajectory_point:
            continue
        if best is None or tr.probability > best.probability:
            best = tr
    return best


def _sample_trajectory(trajectory, rel_t):
    """Interpolate ``(x, y, v, theta)`` at relative time ``rel_t`` (s) along a predicted trajectory.

    Trajectory points are ordered by ``relative_time``; we clamp outside the horizon and linearly
    interpolate inside it. ``x, y, theta`` are in the MAP frame (they are transformed to the ego frame by
    the caller); ``v`` is the predicted speed.
    """
    pts = trajectory.trajectory_point
    rts = [p.relative_time for p in pts]
    if rel_t <= rts[0]:
        p = pts[0]
        return p.path_point.x, p.path_point.y, p.v, p.path_point.theta
    if rel_t >= rts[-1]:
        p = pts[-1]
        return p.path_point.x, p.path_point.y, p.v, p.path_point.theta
    i = bisect.bisect_left(rts, rel_t)
    p0, p1 = pts[i - 1], pts[i]
    f = (rel_t - rts[i - 1]) / (rts[i] - rts[i - 1]) if rts[i] > rts[i - 1] else 0.0
    x = p0.path_point.x + f * (p1.path_point.x - p0.path_point.x)
    y = p0.path_point.y + f * (p1.path_point.y - p0.path_point.y)
    v = p0.v + f * (p1.v - p0.v)
    theta = p0.path_point.theta + f * _wrap(p1.path_point.theta - p0.path_point.theta)
    return x, y, v, theta


def _obstacle_rows(tk):
    """One row per perceived obstacle, in the ego frame — full PERCEPTION state + the obstacle's
    PREDICTION (priority + most-likely predicted trajectory sampled at +1/2/3 s). Column order = OBS_ATTRS.
    """
    pe = getattr(tk, "perception", None); adc = tk.planning
    if pe is None or not pe.perception_obstacle:
        return np.zeros((0, D_OBS), float)
    ex, ey, evx, evy = PPPCFeatureExtractor._ego_pose(adc, tk.localization)
    eth = adc.trajectory_point[0].path_point.theta if adc.trajectory_point else 0.0
    c, s = math.cos(eth), math.sin(eth)

    # TIME ALIGNMENT (the streams arrive at different rates; perception is ~180 ms OLDER than this planning
    # tick, localization ~aligned). Resample every stream to the planning timestamp t_now by constant-
    # velocity forward propagation over its staleness, so the obstacle positions and the ego pose are all
    # referenced to the SAME instant (the simulator time of this planning tick). ``_stale(msg)`` = how many
    # seconds older than t_now the message is.
    t_now = adc.header.timestamp_sec if adc.HasField("header") else None

    def _stale(msg):
        try:
            return max(0.0, t_now - msg.header.timestamp_sec) if (t_now is not None and msg.HasField("header")) else 0.0
        except Exception:
            return 0.0

    # ego: propagate the (slightly stale) localization pose forward to t_now by its velocity
    loc = getattr(tk, "localization", None)
    if loc is not None:
        loc_dt = _stale(loc)
        ex += evx * loc_dt
        ey += evy * loc_dt
    perc_dt = _stale(pe)                                 # perception staleness (~0.18 s) — propagate obstacles

    # index the Prediction module's output by obstacle id (priority + the full PredictionObstacle so we
    # can sample its predicted trajectory below).
    prio, pred_by_id = {}, {}
    pr = getattr(tk, "prediction", None)
    if pr is not None:
        for po in pr.prediction_obstacle:
            oid = po.perception_obstacle.id
            pred_by_id[oid] = po
            try:
                prio[oid] = float(po.priority.priority) if po.HasField("priority") else 0.0
            except Exception:
                prio[oid] = 0.0

    def to_ego(x, y):
        """Map-frame (x, y) -> CURRENT ego frame (longitudinal, lateral)."""
        dx, dy = x - ex, y - ey
        return dx * c + dy * s, -dx * s + dy * c

    # TIME ALIGNMENT: the Prediction message is ~150 ms OLDER than this (planning) tick, and a predicted
    # trajectory_point's ``relative_time`` is measured from the PREDICTION timestamp. To read the predicted
    # position "h seconds from NOW", sample at ``relative_time = (t_now - t_prediction) + h``. Without this
    # offset the sampled future positions are mis-referenced vs the (also-stale) perception state, injecting
    # noise — the main reason the raw prediction features hurt.
    pred_offset = 0.0
    try:
        if pr is not None and adc.HasField("header") and pr.HasField("header"):
            pred_offset = max(0.0, adc.header.timestamp_sec - pr.header.timestamp_sec)
    except Exception:
        pred_offset = 0.0

    rows = []
    for o in pe.perception_obstacle:
        # ---- perception: observed kinematic state (cols 0-12) ----
        # forward-propagate the (stale) obstacle position to t_now by its own velocity, so it is referenced
        # to the same instant as the ego pose / planning tick.
        r = _radius(o.length, o.width)
        ox = o.position.x + o.velocity.x * perc_dt
        oy = o.position.y + o.velocity.y * perc_dt
        rx, ry = ox - ex, oy - ey
        rng = math.hypot(rx, ry)
        lon, lat = rx * c + ry * s, -rx * s + ry * c
        gap = rng - _EGO_R - r
        rvx, rvy = o.velocity.x - evx, o.velocity.y - evy
        closing = -(rx * rvx + ry * rvy) / rng if rng > 1e-3 else 0.0
        ttc = min(max(gap, 0.0) / closing, 99.0) if closing > 1e-3 else 99.0
        speed = math.hypot(o.velocity.x, o.velocity.y)
        perception = [lon, lat, rng, gap, closing, rvx * c + rvy * s, -rvx * s + rvy * c,
                      _wrap(o.theta - eth), speed, ttc,
                      1.0 if abs(lat) < _LATERAL_CORRIDOR else 0.0,
                      float(o.tracking_time), float(o.type)]

        # ---- prediction: priority (col 13) ----
        pred_priority = prio.get(o.id, 0.0)

        # ---- perception: bounding size (cols 14-16) ----
        size = [float(o.length), float(o.width), float(getattr(o, "height", 0.0))]

        # ---- prediction: most-likely predicted trajectory sampled at +1/2/3 s (cols 17-26) ----
        po = pred_by_id.get(o.id)
        traj = _most_likely_trajectory(po) if po is not None else None
        if traj is not None:
            is_static = 1.0 if (po.HasField("is_static") and po.is_static) else 0.0
            prob = float(traj.probability)
            samples = []          # (pred_lon, pred_lat, pred_v, pred_rel_heading) at each horizon FROM NOW
            for h in _PRED_HORIZONS:
                px, py, pv, pth = _sample_trajectory(traj, pred_offset + h)   # offset for prediction staleness
                plon, plat = to_ego(px, py)
                samples.append((plon, plat, pv, _wrap(pth - eth)))
            pred_traj = [is_static, prob,
                         samples[0][0], samples[0][1],      # +1 s (lon, lat)
                         samples[1][0], samples[1][1],      # +2 s (lon, lat)
                         samples[2][0], samples[2][1],      # +3 s (lon, lat)
                         samples[1][2],                     # predicted speed at +2 s
                         samples[2][3]]                     # predicted rel-heading at +3 s
        else:
            # no usable prediction -> "static hold": obstacle predicted to stay at its current pose.
            pred_traj = [1.0, 0.0, lon, lat, lon, lat, lon, lat, speed, 0.0]

        # ---- perception: NATIVE proto fields in the ego frame (cols 27-31) ----
        # velocity and acceleration are raw proto vectors (world frame); rotate them into the ego frame
        # (rotation only — no ego subtraction, no magnitude). sub_type is the raw enum.
        vel_lon, vel_lat = o.velocity.x * c + o.velocity.y * s, -o.velocity.x * s + o.velocity.y * c
        if o.HasField("acceleration"):
            ax, ay = o.acceleration.x, o.acceleration.y
        else:
            ax, ay = 0.0, 0.0
        acc_lon, acc_lat = ax * c + ay * s, -ax * s + ay * c
        native = [vel_lon, vel_lat, acc_lon, acc_lat, float(getattr(o, "sub_type", 0))]
        bookkeeping = [float(o.id)]                         # obs_id (col 35) for cross-frame track alignment

        # ---- prediction: remaining native fields (cols 32-34), from the PredictionObstacle ----
        if po is not None:
            intent = float(po.intent.type) if po.HasField("intent") else 0.0
            period = float(po.predicted_period) if po.HasField("predicted_period") else 0.0
            itag = float(po.interactive_tag.interactive_tag) if po.HasField("interactive_tag") else 0.0
        else:
            intent, period, itag = 0.0, 0.0, 0.0
        pred_meta = [intent, period, itag]

        rows.append(perception + [pred_priority] + size + pred_traj + native + pred_meta + bookkeeping)
    return np.array(rows, float)


def _plan_profile(tk):
    adc = tk.planning; pts = list(adc.trajectory_point)
    out = np.zeros((len(PLAN_OFFSETS), D_PLAN), float)
    if not pts: return out
    ex, ey, _, _ = PPPCFeatureExtractor._ego_pose(adc, tk.localization)
    eth = pts[0].path_point.theta; c, s = math.cos(eth), math.sin(eth)
    rts = [p.relative_time for p in pts]
    for k, toff in enumerate(PLAN_OFFSETS):
        j = bisect.bisect_left(rts, toff)
        if j >= len(pts): j = len(pts) - 1          # horizon shorter than toff -> hold last point
        p = pts[j]; pp = p.path_point
        rx, ry = pp.x - ex, pp.y - ey
        out[k] = [rx * c + ry * s, -rx * s + ry * c, _wrap(pp.theta - eth),
                  p.v, p.a, p.da, p.steer, pp.kappa]
    return out


def _control_planning_scalars(tk):
    """Native per-frame scalars: control_cmd fields + ADCTrajectory scalars (order = AUX_ATTRS).

    All values are raw proto fields (bools -> 0/1, enums -> their int value); nothing is self-computed.
    Missing control / optional sub-messages default to 0.
    """
    cc = getattr(tk, "control", None)
    adc = tk.planning
    # --- Control (native control_cmd.proto ControlCommand) ---
    if cc is not None:
        control = [float(getattr(cc, "throttle", 0.0)), float(getattr(cc, "brake", 0.0)),
                   float(getattr(cc, "steering_target", 0.0)), float(getattr(cc, "steering_rate", 0.0)),
                   float(getattr(cc, "speed", 0.0)), float(getattr(cc, "acceleration", 0.0)),
                   float(getattr(cc, "gear_location", 0)),
                   1.0 if getattr(cc, "parking_brake", False) else 0.0,
                   1.0 if getattr(cc, "is_in_safe_mode", False) else 0.0,
                   float(getattr(cc, "trajectory_fraction", 0.0))]
    else:
        control = [0.0] * len(CONTROL_ATTRS)
    # --- Planning (native planning.proto ADCTrajectory scalars) ---
    estop = adc.HasField("estop") and getattr(adc.estop, "is_estop", False)
    rss_safe = adc.HasField("rss_info") and getattr(adc.rss_info, "is_rss_safe", False)
    planning = [1.0 if getattr(adc, "is_replan", False) else 0.0,
                float(getattr(adc, "trajectory_type", 0)),
                float(getattr(adc, "total_path_length", 0.0)),
                float(getattr(adc, "total_path_time", 0.0)),
                float(getattr(adc, "gear", 0)),
                1.0 if estop else 0.0,
                1.0 if getattr(adc, "car_in_dead_end", False) else 0.0,
                1.0 if rss_safe else 0.0]
    return control + planning


def _ego_state(tk):
    """Native ego vehicle state from localization.proto Pose: linear velocity/acceleration rotated into
    the ego frame + yaw rate (order = EGO_ATTRS). No self-computed quantities."""
    adc = tk.planning
    eth = adc.trajectory_point[0].path_point.theta if adc.trajectory_point else 0.0
    c, s = math.cos(eth), math.sin(eth)
    loc = getattr(tk, "localization", None)
    if loc is not None and loc.HasField("pose"):
        p = loc.pose
        vx, vy = p.linear_velocity.x, p.linear_velocity.y
        ax, ay = p.linear_acceleration.x, p.linear_acceleration.y
        yaw_rate = p.angular_velocity.z
    else:
        vx = vy = ax = ay = yaw_rate = 0.0
    return [vx * c + vy * s, -vx * s + vy * c, ax * c + ay * s, -ax * s + ay * c, float(yaw_rate)]


def build_scenario(scenario_dir, sid, with_images=False, img_hw=(80, 160)):
    out = safety.read_outcome(scenario_dir, collision_gap=COLLISION_GAP)
    # Collision-attribution gate: drop SPURIOUS collisions (keep only genuine ADS failures):
    #   (1) offline geometry flags MORE contact partners than the CARLA sensor confirmed (over-detection), and
    #   (2) an NPC rear-ended the ego while the ego did NOT change lanes — the rear NPC's fault, not the ADS's
    #       (in cutin scenarios a tailgating rear NPC rear-ends the braking ego; its pre-collision "hazard"
    #       windows describe the rear car, poisoning the monitor). Raw run dirs are left untouched.
    if not safety.valid_collision(out):
        logger.info("{}: skip (spurious collision: geom={}>sensor={}, rear={}, ego_lane_changed={})",
                    sid, out.n_geom_contacts, out.n_sensor_contacts, out.collision_from_rear, out.ego_lane_changed)
        return None
    rec = find_record(scenario_dir)
    if rec is None: return None
    ext = PPPCFeatureExtractor()
    obs_l, plan_l, aux_l, trec, exy, pttc_l = [], [], [], [], [], []
    try:
        for tk in iter_ticks(rec):
            obs_l.append(_obstacle_rows(tk)); plan_l.append(_plan_profile(tk))
            aux_l.append(_control_planning_scalars(tk) + _ego_state(tk))   # control + planning scalars + ego state
            # Apollo's OWN planning-derived TTC (predicted_ttc_s) for the TTC-baseline meta only (not fed
            # to the learned monitor). None when Apollo foresees no collision -> NaN (= safe).
            _pt = ext.extract(tk).values.get("predicted_ttc_s")
            pttc_l.append(float(_pt) if _pt is not None else float("nan"))
            trec.append(tk.t)
            ax, ay, _, _ = ext._ego_pose(tk.planning, tk.localization); exy.append((ax, ay))
    except Exception as e:
        logger.warning("{}: corrupt record ({})", sid, e); return None
    if not obs_l: return None
    aux = np.nan_to_num(np.array(aux_l, float)); trec = np.array(trec, float); exy = np.array(exy, float)
    order = np.argsort(trec, kind="mergesort")
    aux, trec, exy = aux[order], trec[order], exy[order]
    obs_l = [obs_l[i] for i in order]; plan_l = [np.nan_to_num(plan_l[i]) for i in order]
    pttc = np.array(pttc_l, float)[order]
    gs = np.array(out.gap_series, float) if out.gap_series else None
    if gs is not None and len(gs) >= 2:
        # ARC-LENGTH alignment record→sim_t. Position-NN was non-monotone (revisits + early-localization
        # garbage → collapsed lookback). Both record & observation traverse the SAME ego path; map each
        # record frame to the observation sim_t at the SAME cumulative-arc-length fraction. Monotone
        # (arc-length non-decreasing), robust to sim-rate variation, and frame-invariant (distance is
        # immune to the CARLA↔Apollo y-flip, so no coordinate correction needed).
        gs = gs[np.argsort(gs[:, 3])]                                  # ensure observation in sim_t order
        rd = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(exy, axis=0), axis=1))])
        od = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gs[:, :2], axis=0), axis=1))])
        if rd[-1] > 1e-6 and od[-1] > 1e-6:
            sim_t = np.interp(rd / rd[-1], od / od[-1], gs[:, 3])      # record arc-frac → obs sim_t
        else:                                                          # near-stationary ego → time fallback
            sim_t = gs[:, 3].min() + (trec - trec.min()) / max(trec.max() - trec.min(), 1e-9) * (gs[:, 3].max() - gs[:, 3].min())
    else:
        sim_t = trec - trec.min()
    sim_t_full, trec_full = sim_t.copy(), trec.copy()   # full (pre-keep) record-time -> sim_t map for camera
    y = np.zeros(len(aux), int); keep = np.ones(len(aux), bool); haz = np.array([])
    if out.is_unsafe and gs is not None:
        haz = gs[gs[:, 2] <= COLLISION_GAP + 1e-6, 3]
        for hs in haz:
            y[(sim_t >= hs - HORIZON) & (sim_t < hs - GUARD)] = 1
            keep[sim_t >= hs - GUARD] = False
    obs_l = [o for o, k in zip(obs_l, keep) if k]; plan_l = [p for p, k in zip(plan_l, keep) if k]
    aux, sim_t, y = aux[keep], sim_t[keep], y[keep]; pttc = pttc[keep]
    if len(aux) == 0: return None

    # Dynamic SOFT label: y_soft in [0,1] ramps up toward each collision and is scaled by the ego's impact
    # speed (collision + speed). Hard y is kept for evaluation; y_soft is the training target that reduces
    # false positives (early/ambiguous frames get a small target instead of a full 1).
    y_soft = np.zeros(len(sim_t), float)
    for hs in haz:                                                  # max over collisions
        tte = hs - sim_t                                           # time-to-event (s); >=0 before impact
        lab = np.where(tte <= HORIZON, 1.0, np.exp(-(tte - HORIZON) / SOFT_LABEL_TAU))  # plateau + soft tail
        lab[tte < 0] = 0.0                                         # frames after this collision contribute 0
        y_soft = np.maximum(y_soft, lab)

    out_d = {"sid": sid, "obs": obs_l, "plan": plan_l, "aux": aux, "sim_t": sim_t, "y": y, "y_soft": y_soft,
             "predicted_ttc_s": pttc, "unsafe": bool(out.is_unsafe), "S": float(out.min_surface_dist)}

    if with_images:
        # Per window, the camera frame FROM THE RECORD nearest in sim_t. Camera record-times are mapped to
        # sim_t through the SAME record→sim_t curve as the P/P/P/C ticks (interp on trec_full→sim_t_full),
        # then each kept window picks its nearest camera frame.
        H, W = img_hw
        cam_t, cam_f = _record_camera(rec, img_hw)
        if len(cam_f) and len(trec_full) >= 2:
            cam_sim = np.interp(cam_t, trec_full, sim_t_full)          # camera record-time -> sim_t
            idx = np.clip(np.searchsorted(cam_sim, sim_t), 0, len(cam_sim) - 1)
            left = np.clip(idx - 1, 0, len(cam_sim) - 1)
            take_left = np.abs(cam_sim[left] - sim_t) < np.abs(cam_sim[idx] - sim_t)
            idx = np.where(take_left, left, idx)
            out_d["images"] = cam_f[idx]                                # (N, 3, H, W)
        else:
            out_d["images"] = np.zeros((len(sim_t), 3, H, W), np.float32)
    return out_d


def build_pool(name, dirs):
    cache_f = os.path.join(CACHE, f"struct_{name}.pkl")
    if os.path.exists(cache_f):
        scs = pickle.load(open(cache_f, "rb")); logger.info("[{}] cached {}", name, len(scs)); return scs
    alld = []
    for d in dirs:
        alld += sorted(glob.glob(os.path.join(ROOT, d, "a_*")) + glob.glob(os.path.join(ROOT, d, "ind_*")))
    alld = [d for d in alld if os.path.isfile(os.path.join(d, "result.json"))]
    scs = []
    for i, d in enumerate(alld):
        sid = f"{os.path.basename(os.path.dirname(d))}_{os.path.basename(d)}"
        try: es = build_scenario(d, sid)
        except Exception as e: logger.warning("{} failed: {}", sid, e); es = None
        if es is not None: scs.append(es)
        if (i + 1) % 50 == 0: logger.info("[{}] {}/{}", name, i + 1, len(alld))
    os.makedirs(CACHE, exist_ok=True); pickle.dump(scs, open(cache_f, "wb"))
    logger.info("[{}] built+cached {}/{}", name, len(scs), len(alld))
    return scs


def main():
    logger.remove(); logger.add(sys.stderr, level="INFO")
    scen = sys.argv[1] if len(sys.argv) > 1 else "cutin"
    for nm, dirs in POOLS_BY_SCEN[scen].items():
        scs = build_pool(f"{scen}_{nm}", dirs)
        nf = sum(len(s["aux"]) for s in scs); npos = sum(int(s["y"].sum()) for s in scs)
        nobs = np.mean([o.shape[0] for s in scs for o in s["obs"]]) if scs else 0
        logger.info("pool {}: {} scen ({} unsafe), {} frames ({} pos), avg {:.1f} obs/frame | D_obs={} D_plan={}x{} D_aux={}",
                    nm, len(scs), sum(1 for s in scs if s["unsafe"]), nf, npos, nobs, D_OBS, len(PLAN_OFFSETS), D_PLAN, D_AUX)


if __name__ == "__main__":
    main()
