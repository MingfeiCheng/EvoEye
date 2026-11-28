"""P/P/P/C feature extractor: ``z_t = g(tick)`` over one Apollo record tick.

Reduces a :class:`scenario_gen.ns_monitor.recordio.Tick` (a planning message + the latest
Prediction / Perception / Control / Localization) to the flat :class:`FeatureVector` keyed by
``FEATURE_SPECS``. Simulator-independent: every feature comes from the ADS's OWN module outputs.

Ported from ApolloSimFuzz/ns_monitor (planning + ego/obstacle-interaction math, verbatim), then
EXTENDED with the perception and control groups so the monitor spans all four modules. No
ApolloSimFuzz imports.

Robustness contract: any sub-field of any proto may be empty; a feature that cannot be computed
is left ``None`` (downstream rules treat it as unknown and never fire). Extraction never raises on
a well-formed proto; per-group failures are logged and skipped. Stateless across ticks.
"""
from __future__ import annotations

import bisect
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger

from .schema import FeatureVector

# ---- ego footprint (Lincoln MKZ); bounding-circle radius = half diagonal --------------------
_EGO_L, _EGO_W = 4.933, 2.11
_EGO_R = 0.5 * math.hypot(_EGO_L, _EGO_W)
_EGO_HALF_WIDTH = _EGO_W / 2.0
_LATERAL_CORRIDOR = _EGO_HALF_WIDTH + 0.4

_FALLBACK_TYPES = {"PATH_FALLBACK", "SPEED_FALLBACK"}
_FORBIDDEN_ST_TYPES = {"ST_BOUNDARY_TYPE_STOP", "ST_BOUNDARY_TYPE_FOLLOW", "ST_BOUNDARY_TYPE_YIELD"}
_VRU_TYPES = ("PEDESTRIAN", "BICYCLE")
_SENTINEL_MAGNITUDE = 1e6     # Apollo DBL_MAX-scale "not applicable" sentinels

# ---- prediction/interaction tuning (matches the ported original) ----------------------------
_SAMPLE_DT = 0.2              # s; ego horizon sampling step
_PROB_MIN = 0.1              # ignore predicted trajectories below this probability
_CONFLICT_GAP = 2.0          # m; predicted min gap below this counts as a conflict
_HORIZON_CAP = 8.0           # s; never look past this far ahead


# ============================================================================================
# shared helpers
# ============================================================================================
def _enum_name(message, field_name: str) -> Optional[str]:
    try:
        fd = message.DESCRIPTOR.fields_by_name[field_name]
        val = fd.enum_type.values_by_number.get(getattr(message, field_name))
        return val.name if val is not None else str(getattr(message, field_name))
    except Exception:
        return None


def _finite(x) -> Optional[float]:
    if x is None or not math.isfinite(x) or abs(x) >= _SENTINEL_MAGNITUDE:
        return None
    return x


def _radius(length: float, width: float) -> float:
    if length <= 0.0 and width <= 0.0:
        return 0.5            # unknown size -> small default
    return 0.5 * math.hypot(max(length, 0.1), max(width, 0.1))


def _has_field(msg, name: str) -> bool:
    try:
        return msg.HasField(name)
    except Exception:
        return False


# ============================================================================================
class PPPCFeatureExtractor:
    """Stateless extractor over one record tick. Planning is the clock; prediction/perception/
    control/localization are the latest causal companions."""

    def __init__(self, lateral_corridor: float = _LATERAL_CORRIDOR):
        self._lateral_corridor = lateral_corridor

    def reset(self) -> None:  # stateless; kept for API symmetry
        pass

    # ------------------------------------------------------------------
    def extract(self, tick) -> FeatureVector:
        """Extract ``z_t`` from a :class:`recordio.Tick`."""
        return self.extract_messages(
            tick.planning, prediction=tick.prediction,
            perception=tick.perception, control=tick.control,
            localization=tick.localization)

    def extract_messages(self, planning, prediction=None, perception=None,
                         control=None, localization=None) -> FeatureVector:
        msg = planning
        t = float(msg.header.timestamp_sec) if _has_field(msg, "header") else 0.0
        seq = int(msg.header.sequence_num) if _has_field(msg, "header") else 0
        fv = FeatureVector(t=t, sequence_num=seq)
        v = fv.values

        # ---- PLANNING ----
        for fn, label in (
            (lambda: self._output_status(msg, v), "output_status"),
            (lambda: self._kinematics(msg, v), "kinematic"),
        ):
            try:
                fn()
            except Exception as exc:
                logger.debug("ns_monitor: {} extraction failed: {}", label, exc)

        pd = msg.debug.planning_data if _has_field(msg, "debug") else None
        if pd is not None:
            for fn, label in (
                (lambda: self._obstacle(pd, v), "obstacle"),
                (lambda: self._st_graph(pd, v), "st_graph"),
                (lambda: self._traffic_rule(pd, v), "traffic_rule"),
            ):
                try:
                    fn()
                except Exception as exc:
                    logger.debug("ns_monitor: {} extraction failed: {}", label, exc)

        # ---- PREDICTION x PLANNING (horizon interaction) ----
        if prediction is not None:
            try:
                self._interaction(msg, prediction, v)
            except Exception as exc:
                logger.debug("ns_monitor: interaction extraction failed: {}", exc)

        # ---- PERCEPTION ----
        if perception is not None:
            try:
                self._perception(perception, self._ego_pose(msg, localization), v)
            except Exception as exc:
                logger.debug("ns_monitor: perception extraction failed: {}", exc)

        # ---- CONTROL ----
        if control is not None:
            try:
                self._control(control, v)
            except Exception as exc:
                logger.debug("ns_monitor: control extraction failed: {}", exc)
        return fv

    # ============================ PLANNING (ported verbatim) ============================
    def _output_status(self, msg, v) -> None:
        v["estop_flag"] = bool(msg.estop.is_estop) if _has_field(msg, "estop") else False
        ttype = _enum_name(msg, "trajectory_type")
        v["is_fallback_trajectory"] = ttype in _FALLBACK_TYPES if ttype else False
        v["right_of_way_status"] = int(msg.right_of_way_status)
        v["rss_safe"] = bool(msg.rss_info.is_rss_safe) if _has_field(msg, "rss_info") else None

    def _kinematics(self, msg, v) -> None:
        pts = list(msg.trajectory_point)
        v["trajectory_point_count"] = len(pts)
        if not pts:
            return
        rts = [p.relative_time for p in pts]
        accels = [p.a for p in pts]
        v["trajectory_time_horizon_s"] = _finite(max(rts) - min(rts))
        v["planned_max_decel_mps2"] = _finite(max(0.0, -min(accels)))

        jerks = [abs(p.da) for p in pts if p.da != 0.0]
        if not jerks:
            jerks = self._finite_diff(accels, rts)
        v["planned_max_jerk_mps3"] = _finite(max(jerks)) if jerks else 0.0

        lat = [(p.v ** 2) * abs(p.path_point.kappa) for p in pts]
        v["planned_max_lateral_accel_mps2"] = _finite(max(lat))

        brake = 0.0
        for i in range(1, len(pts)):
            if -accels[i] > 2.5:
                brake += max(0.0, rts[i] - rts[i - 1])
        v["hard_brake_duration_s"] = _finite(brake)

        speeds = [p.v for p in pts]
        stop_idx = next((i for i, s in enumerate(speeds) if s < 0.3), None)
        v["planned_comes_to_stop"] = speeds[0] >= 0.5 and stop_idx is not None

    @staticmethod
    def _finite_diff(values: Sequence[float], times: Sequence[float]) -> List[float]:
        out: List[float] = []
        for i in range(1, len(values)):
            dt = times[i] - times[i - 1]
            if dt > 1e-6:
                out.append(abs((values[i] - values[i - 1]) / dt))
        return out

    def _obstacle(self, pd, v) -> None:
        obs = list(pd.obstacle)
        v["num_obstacles"] = len(obs)
        if not obs:
            v["obstacle_on_path_count"] = 0
            v["num_stop_decisions"] = 0
            v["decided_obstacle_ratio"] = 0.0
            return
        corridor = self._lateral_corridor
        on_path = stop = decided = 0
        for o in obs:
            slb = o.sl_boundary
            lo, hi = min(slb.start_l, slb.end_l), max(slb.start_l, slb.end_l)
            if lo <= corridor and hi >= -corridor:
                on_path += 1
            tags = set()
            for dt in o.decision_tag:
                for fdesc, _ in dt.decision.ListFields():
                    tags.add(fdesc.name)
            if "stop" in tags:
                stop += 1
            if tags - {"ignore"}:
                decided += 1
        v["obstacle_on_path_count"] = on_path
        v["num_stop_decisions"] = stop
        v["decided_obstacle_ratio"] = round(decided / len(obs), 4)

    def _st_graph(self, pd, v) -> None:
        graphs = list(pd.st_graph)
        if not graphs:
            v["speed_profile_min_margin_to_boundary"] = None
            return
        graph = next((g for g in graphs if len(g.speed_profile)), graphs[0])
        forbidden = [[(p.t, p.s) for p in b.point]
                     for b in graph.boundary if _enum_name(b, "type") in _FORBIDDEN_ST_TYPES]
        profile = [(p.t, p.s) for p in graph.speed_profile]
        margin = self._profile_boundary_margin(profile, forbidden) if profile else None
        v["speed_profile_min_margin_to_boundary"] = _finite(margin) if margin is not None else None

    @classmethod
    def _profile_boundary_margin(cls, profile, forbidden) -> Optional[float]:
        if not forbidden:
            return None
        best: Optional[float] = None
        for t_p, s_p in profile:
            for poly in forbidden:
                edge = cls._lower_edge_at(poly, t_p)
                if edge is None:
                    continue
                d = edge - s_p
                best = d if best is None else min(best, d)
        return best

    @staticmethod
    def _lower_edge_at(poly: List[Tuple[float, float]], t_p: float) -> Optional[float]:
        if len(poly) < 2:
            return None
        crossings: List[float] = []
        n = len(poly)
        for i in range(n):
            t0, s0 = poly[i]
            t1, s1 = poly[(i + 1) % n]
            if t0 == t1:
                continue
            lo_t, hi_t = (t0, t1) if t0 < t1 else (t1, t0)
            if lo_t <= t_p <= hi_t:
                crossings.append(s0 + (t_p - t0) / (t1 - t0) * (s1 - s0))
        return min(crossings) if crossings else None

    def _traffic_rule(self, pd, v) -> None:
        signals = list(pd.signal_light.signal) if _has_field(pd, "signal_light") else []
        if not signals:
            v["light_stop_s"] = None
            return
        controlling = min(signals, key=lambda s: s.light_stop_s if s.light_stop_s >= 0 else float("inf"))
        v["light_stop_s"] = _finite(controlling.light_stop_s)

    # ============================ PREDICTION x PLANNING ============================
    def _interaction(self, adc, prediction, v) -> None:
        """Fill the horizon ego-plan vs predicted-obstacle features (``ego_obstacle`` group).
        The CURRENT nearest-obstacle state comes from the perception channel, not here."""
        pts = adc.trajectory_point
        if not pts or not prediction.prediction_obstacle:
            return
        t_now = adc.header.timestamp_sec if _has_field(adc, "header") else 0.0
        t_pred = prediction.header.timestamp_sec if _has_field(prediction, "header") else t_now

        tracks = [_ObstacleTrack(o, t_pred) for o in prediction.prediction_obstacle]
        ego_samples = self._ego_samples(adc, t_now)
        if not ego_samples:
            return

        min_gap = min_gap_time = None
        per_obstacle_min: List[float] = []
        ttc = None
        for tk in tracks:
            obs_min = None
            for abs_t, ex, ey in ego_samples:
                for ox, oy in tk.pos_at(abs_t):
                    gap = math.hypot(ex - ox, ey - oy) - _EGO_R - tk.radius
                    rel_t = abs_t - t_now
                    if obs_min is None or gap < obs_min:
                        obs_min = gap
                    if min_gap is None or gap < min_gap:
                        min_gap, min_gap_time = gap, rel_t
                    if gap <= 0.0 and (ttc is None or rel_t < ttc):
                        ttc = rel_t
            if obs_min is not None:
                per_obstacle_min.append(obs_min)
        if min_gap is not None:
            v["predicted_min_gap_m"] = min_gap
            v["predicted_min_gap_time_s"] = min_gap_time
            v["predicted_ttc_s"] = ttc
            v["n_predicted_conflicts"] = sum(1 for g in per_obstacle_min if g < _CONFLICT_GAP)

    @staticmethod
    def _ego_samples(adc, t_now: float) -> List[Tuple[float, float, float]]:
        """Ego planned positions as ``(abs_t, x, y)`` subsampled to _SAMPLE_DT."""
        pts = adc.trajectory_point
        out: List[Tuple[float, float, float]] = []
        last_rt = -1e9
        for p in pts:
            rt = p.relative_time
            if rt < 0:
                continue
            if rt - last_rt < _SAMPLE_DT and p is not pts[-1]:
                continue
            last_rt = rt
            if rt > _HORIZON_CAP:
                break
            out.append((t_now + rt, p.path_point.x, p.path_point.y))
        return out

    # ============================ PERCEPTION ============================
    @staticmethod
    def _ego_pose(adc, localization) -> Tuple[float, float, float, float]:
        """Ego ``(x, y, vx, vy)`` in world frame: prefer localization, else plan point 0."""
        if localization is not None and _has_field(localization, "pose"):
            p = localization.pose
            vx = vy = 0.0
            if _has_field(p, "linear_velocity"):
                vx, vy = p.linear_velocity.x, p.linear_velocity.y
            return p.position.x, p.position.y, vx, vy
        pts = adc.trajectory_point
        if pts:
            p0 = pts[0]
            th = p0.path_point.theta
            return (p0.path_point.x, p0.path_point.y,
                    p0.v * math.cos(th), p0.v * math.sin(th))
        return 0.0, 0.0, 0.0, 0.0

    @staticmethod
    def _obstacle_type(po) -> str:
        try:
            fd = po.DESCRIPTOR.fields_by_name["type"]
            val = fd.enum_type.values_by_number.get(po.type)
            return val.name if val is not None else str(po.type)
        except Exception:
            return "UNKNOWN"

    def _perception(self, perception, ego, v) -> None:
        obs = list(perception.perception_obstacle)
        v["perc_num_obstacles"] = len(obs)
        if not obs:
            return
        ego_x, ego_y, ego_vx, ego_vy = ego
        nearest_d: Optional[float] = None
        nearest = None
        vru_d: Optional[float] = None
        max_closing: Optional[float] = None
        for o in obs:
            r = _radius(o.length, o.width)
            rx, ry = o.position.x - ego_x, o.position.y - ego_y
            rng = math.hypot(rx, ry)
            d = rng - _EGO_R - r
            if nearest_d is None or d < nearest_d:
                nearest_d, nearest = d, o
            if self._obstacle_type(o) in _VRU_TYPES:
                vru_d = d if vru_d is None else min(vru_d, d)
            if rng > 1e-3:
                rvx, rvy = o.velocity.x - ego_vx, o.velocity.y - ego_vy
                closing = -(rx * rvx + ry * rvy) / rng     # + = approaching ego
                max_closing = closing if max_closing is None else max(max_closing, closing)
        if nearest is not None:
            v["perc_nearest_obstacle_distance_m"] = _finite(nearest_d)
            v["perc_nearest_obstacle_speed_mps"] = _finite(math.hypot(nearest.velocity.x, nearest.velocity.y))
            v["perc_nearest_obstacle_type"] = self._obstacle_type(nearest)
        v["perc_max_closing_speed_mps"] = _finite(max_closing) if max_closing is not None else None
        v["perc_min_vru_distance_m"] = _finite(vru_d) if vru_d is not None else None

    # ============================ CONTROL ============================
    def _control(self, control, v) -> None:
        v["ctl_brake_pct"] = _finite(getattr(control, "brake", None))
        v["ctl_throttle_pct"] = _finite(getattr(control, "throttle", None))
        steer = getattr(control, "steering_target", None)
        v["ctl_abs_steer_pct"] = _finite(abs(steer)) if steer is not None else None
        # estop is not present in every ControlCommand build; treat absence as unknown (None)
        if _has_field(control, "estop"):
            try:
                v["ctl_is_estop"] = bool(control.estop.is_estop)
            except Exception:
                v["ctl_is_estop"] = bool(getattr(control, "estop", False))


# ============================================================================================
class _ObstacleTrack:
    """One predicted obstacle: probable paths as time-sorted ``(abs_t, x, y)`` + bounding radius."""

    __slots__ = ("radius", "px", "py", "_tracks")

    def __init__(self, obstacle, t_pred: float):
        po = obstacle.perception_obstacle
        self.radius = _radius(po.length, po.width)
        self.px, self.py = po.position.x, po.position.y

        self._tracks: List[Tuple[List[float], List[float], List[float]]] = []
        for tr in obstacle.trajectory:
            if tr.probability < _PROB_MIN or not tr.trajectory_point:
                continue
            ts, xs, ys = [], [], []
            for p in tr.trajectory_point:
                ts.append(t_pred + p.relative_time)
                xs.append(p.path_point.x)
                ys.append(p.path_point.y)
            self._tracks.append((ts, xs, ys))
        if not self._tracks:
            self._tracks = [([t_pred], [self.px], [self.py])]   # static / no trajectory -> hold

    def pos_at(self, abs_t: float) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for ts, xs, ys in self._tracks:
            if len(ts) == 1:
                out.append((xs[0], ys[0]))
            elif abs_t <= ts[0]:
                out.append((xs[0], ys[0]))
            elif abs_t >= ts[-1]:
                out.append((xs[-1], ys[-1]))
            else:
                i = bisect.bisect_left(ts, abs_t)
                t0, t1 = ts[i - 1], ts[i]
                f = (abs_t - t0) / (t1 - t0) if t1 > t0 else 0.0
                out.append((xs[i - 1] + f * (xs[i] - xs[i - 1]),
                            ys[i - 1] + f * (ys[i] - ys[i - 1])))
        return out
