"""Physical safety score S(x), violation time T_v and collision label from a Drivora run dir.

S(x) = how close the run came to a physical collision (lower ⇒ closer to the boundary), the minimum
over all frames and NPCs of the bounding-circle surface gap ‖Δpos‖ − r_ego − r_npc from
``observation.jsonl.gz``. The label + T_v come from ``result.json``. This is the SUPERVISION signal
for the adaptive monitor; it legitimately uses the simulator ground truth (the monitor's *features*
remain Apollo-only / sim-independent).

Drivora-native: reuses :func:`scenario_gen.monitor.load_trace` for the observation (Drivora's
``egos``/``other_actors`` layout) and parses Drivora's ``result.json``
(``{criteria_key: {collision: {occurred, details: {timestamp, ...}}, stuck: {...}}}``). No
ApolloSimFuzz imports.

The observation carries no per-actor bbox/polygon, but it DOES carry yaw, so the surface gap is the
distance between oriented bounding boxes reconstructed from (location, yaw, nominal length×width) —
lateral-aware, so adjacent-lane vehicles are NOT counted as touching (a bounding-CIRCLE gap would
falsely flag them, since the half-diagonal radius ≈ the whole half-length). Falls back to the circle
gap only if shapely is unavailable or yaw is missing.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

# nominal vehicle/walker footprints (length, width) in m — observation has no bbox.
_DIMS_EGO = (4.933, 2.11)        # Lincoln MKZ
_DIMS_NPC = (4.5, 2.0)           # generic vehicle
_DIMS_VRU = (0.8, 0.8)           # pedestrian / cyclist
_R_EGO = 0.5 * math.hypot(*_DIMS_EGO)     # circle-fallback radii
_R_NPC = 0.5 * math.hypot(*_DIMS_NPC)


def _dims_for(aid: str) -> Tuple[float, float]:
    return _DIMS_VRU if aid.startswith("walker") else _DIMS_NPC


def _obb(x: float, y: float, yaw_deg: float, length: float, width: float):
    """Oriented-bounding-box corner list (world frame) for a footprint at (x,y) heading yaw."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    hl, hw = length / 2.0, width / 2.0
    return [(x + cx * c - cy * s, y + cx * s + cy * c)
            for cx, cy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]


@dataclass
class Outcome:
    is_unsafe: bool
    kind: Optional[str]            # "collision" | "stuck" | None
    t_violation: Optional[float]   # sim time of the event (reporting only — NOT used to label the record)
    min_surface_dist: float        # S(x): min ego-NPC surface gap over the run (m)
    min_ttc: float                 # min time-to-collision estimate over the run (s)
    min_center_dist: float = float("inf")   # d_min(x): min ego-NPC CENTER distance (for s_safe = 1/(d_min+eps))
    t_closest: Optional[float] = None   # sim time of the closest ego-NPC approach
    # World-frame ego (x,y) at the violation. This is the CLOCK-INDEPENDENT anchor records.py uses to
    # locate the violation in the Apollo record's own (wall-clock) time axis — the record clock and the
    # sim clock differ (sim runs slower than realtime), so t_violation cannot be compared to record time.
    violation_xy: Optional[Tuple[float, float]] = None
    # per-OBSERVATION-frame (ego_x, ego_y, surface_gap) — lets records.py label EVERY window by
    # "is a hazard (gap<=collision_gap) within the horizon ahead", mapping these (sim-clock, position-
    # tagged) gaps onto the record's own frames via ego position. Needed because gap<=0 can occur
    # mid-run WITHOUT terminating the sim (grazing contact), so a single violation anchor is wrong.
    gap_series: Optional[list] = None   # list of [ego_x, ego_y, gap, sim_t] per observation frame
    # Recording-quality counts (used to reject low-quality collisions). ``n_sensor_contacts`` is the number
    # of distinct NPCs the CARLA collision SENSOR flagged (result.json; 0 or 1 — it records the first hit).
    # ``n_geom_contacts`` is the number of distinct NPCs the OFFLINE geometry flags (OBB gap<=collision_gap at
    # any frame). When geometry claims MORE collision partners than the sensor confirmed, the geometry is
    # over-detecting (nominal-footprint touches, grazes the sim never terminated on) → the scenario is low
    # quality. Only populated when ``collision_gap`` is given.
    n_sensor_contacts: int = 0
    n_geom_contacts: int = 0
    # Collision-attribution (for filtering spurious collisions, only meaningful when kind=="collision"):
    #   collision_from_rear: the colliding NPC was BEHIND the ego at first contact (NPC rear-ended the ego).
    #   ego_lane_changed:    the ego moved laterally > LANE_CHANGE_M from its initial heading before contact.
    # A rear-end the ego did NOT cause by changing lanes is the rear NPC's fault, not an ADS failure → invalid.
    collision_from_rear: bool = False
    ego_lane_changed: bool = False


LANE_CHANGE_M = 2.5          # ego lateral offset (m) above which we treat the ego as having changed lanes


def valid_collision(o: "Outcome") -> bool:
    """A collision counts as a genuine ADS failure (keep) unless it is a low-quality or spurious one (drop):
      (1) offline geometry flags MORE contact partners than the CARLA sensor confirmed → over-detection;
      (2) an NPC rear-ended the ego while the ego did NOT change lanes → the rear NPC's fault, not the ADS's.
    Safe (non-collision) scenarios are always valid."""
    if not o.is_unsafe or o.kind != "collision":
        return True
    if o.n_geom_contacts > o.n_sensor_contacts:
        return False
    if o.collision_from_rear and not o.ego_lane_changed:
        return False
    return True


def read_outcome(scenario_dir: str, *, ego_id: str = "ego_0", include_stuck: bool = False,
                 collision_gap: Optional[float] = None,
                 ignore_npc_ids: Optional[list] = None) -> Outcome:
    """Outcome of a Drivora run.

    ``collision_gap``:
      * None  → trust the simulator's collision criterion (result.json collision.occurred).
      * value → re-derive a strict collision from the observed surface gap: unsafe iff ego and an
                NPC come within ``collision_gap`` m, t_violation = first such frame.
    ``min_surface_dist`` is always the observed surface gap (S(x)).
    ``ignore_npc_ids`` excludes those positional NPC ids ("npc_0", ...) from S + the collision label.
    """
    min_d, min_ttc, t_closest, t_contact, closest_xy, contact_xy, min_center, gap_series, contact_ids, \
        contact_rel_lon, ego_lat_dev = \
        _scan_observation(scenario_dir, ego_id=ego_id, collision_gap=collision_gap,
                          ignore_npc_ids=ignore_npc_ids)
    # distinct-NPC collision counts for the recording-quality gate (sensor = 0/1 from result.json)
    n_sensor = 1 if _read_label(scenario_dir, include_stuck=False)[0] else 0
    n_geom = len(contact_ids)
    from_rear = contact_rel_lon is not None and contact_rel_lon < 0.0
    lane_changed = ego_lat_dev > LANE_CHANGE_M

    if collision_gap is not None:
        if (t_contact is not None) or (min_d <= collision_gap):
            tv = t_contact if t_contact is not None else t_closest
            xy = contact_xy if contact_xy is not None else closest_xy
            return Outcome(True, "collision", tv, min_d, min_ttc, min_center_dist=min_center,
                           t_closest=t_closest, violation_xy=xy, gap_series=gap_series,
                           n_sensor_contacts=n_sensor, n_geom_contacts=n_geom,
                           collision_from_rear=from_rear, ego_lane_changed=lane_changed)
        if include_stuck:
            sy, skind, stv, sxy = _read_label(scenario_dir, include_stuck)
            if skind == "stuck":
                return Outcome(True, "stuck", stv, min_d, min_ttc, min_center_dist=min_center,
                               t_closest=t_closest, violation_xy=sxy, gap_series=gap_series,
                               n_sensor_contacts=n_sensor, n_geom_contacts=n_geom)
        return Outcome(False, None, None, min_d, min_ttc, min_center_dist=min_center,
                       t_closest=t_closest, gap_series=gap_series,
                       n_sensor_contacts=n_sensor, n_geom_contacts=n_geom)

    y, kind, t_v, xy = _read_label(scenario_dir, include_stuck)
    # prefer the result.json location; fall back to the observed closest-approach point
    if xy is None and y:
        xy = closest_xy
    return Outcome(is_unsafe=y, kind=kind, t_violation=t_v, min_surface_dist=min_d, min_ttc=min_ttc,
                   min_center_dist=min_center, t_closest=t_closest, violation_xy=xy, gap_series=gap_series,
                   n_sensor_contacts=n_sensor, n_geom_contacts=n_geom)


def _read_label(scenario_dir: str, include_stuck: bool
                ) -> Tuple[bool, Optional[str], Optional[float], Optional[Tuple[float, float]]]:
    rj = os.path.join(scenario_dir, "result.json")
    if not os.path.exists(rj):
        return False, None, None, None
    try:
        d = json.load(open(rj))
        crit = list(d.values())[0] if d else {}
    except (json.JSONDecodeError, OSError, IndexError):
        return False, None, None, None
    for kind in (("collision",) + (("stuck",) if include_stuck else ())):
        c = crit.get(kind, {}) or {}
        if c.get("occurred"):
            det = c.get("details", {}) or {}
            t = det.get("timestamp")
            loc = det.get("location") or {}
            xy = (float(loc["x"]), float(loc["y"])) if {"x", "y"} <= set(loc) else None
            return True, kind, (float(t) if t is not None else None), xy
    return False, None, None, None


def _scan_observation(scenario_dir: str, *, ego_id: str = "ego_0",
                      collision_gap: Optional[float] = None,
                      ignore_npc_ids: Optional[list] = None):
    """Scan the observation → (min gap, min TTC, t_closest, t_contact, closest_xy, contact_xy).
    ``closest_xy``/``contact_xy`` are the world-frame ego (x,y) at the closest approach / first contact.

    Uses Drivora's :func:`scenario_gen.monitor.load_trace` (positional NPC ids npc_0/walker_0/...).
    Surface gap = OBB-to-OBB distance (lateral-aware) when shapely + yaw are available, else the
    bounding-circle gap. The OBB distance is ≥0 (0 = touching/overlap), so a real contact reads as
    gap≈0 and an adjacent-lane near-miss keeps a positive gap."""
    path = os.path.join(scenario_dir, "observation.jsonl.gz")
    none8 = (math.inf, math.inf, None, None, None, None, math.inf, [], set(), None, 0.0)
    if not os.path.exists(path):
        return none8
    try:
        from data_collection.scenario_gen.monitor import load_trace
        trace = load_trace(path, ego_id=ego_id)
    except Exception:
        return none8
    try:
        from shapely.geometry import Polygon
    except Exception:
        Polygon = None

    ignore = set(map(str, ignore_npc_ids)) if ignore_npc_ids else set()
    min_d, min_ttc, min_center = math.inf, math.inf, math.inf
    t_closest: Optional[float] = None
    t_contact: Optional[float] = None
    closest_xy: Optional[Tuple[float, float]] = None
    contact_xy: Optional[Tuple[float, float]] = None
    prev: dict = {}   # aid -> (range, t) for TTC
    gap_series: list = []   # per-frame [ego_x, ego_y, min-over-actors surface gap, SIM time] (window labeling)
    contact_ids: set = set()   # distinct NPCs reaching gap<=collision_gap at any frame (quality gate)
    ex0 = ey0 = hx0 = hy0 = None       # initial ego pose (for lateral deviation)
    ego_lat_dev = 0.0                   # max |ego lateral offset| from the initial heading, BEFORE first contact
    contact_rel_lon = None              # colliding NPC's longitudinal pos in ego frame at first contact (<0 = behind)
    for fr in trace:
        ex, ey, eyaw = fr.ego[0], fr.ego[1], fr.ego[2]
        if ex0 is None:                 # anchor the road frame on the first ego pose/heading
            ex0, ey0 = ex, ey
            hx0, hy0 = math.cos(math.radians(eyaw)), math.sin(math.radians(eyaw))
        if t_contact is None:           # ego lane-change signal: lateral offset ⟂ initial heading, pre-contact only
            lat = -(ex - ex0) * hy0 + (ey - ey0) * hx0
            ego_lat_dev = max(ego_lat_dev, abs(lat))
        ego_poly = Polygon(_obb(ex, ey, eyaw, *_DIMS_EGO)) if Polygon is not None else None
        frame_min_gap = math.inf
        for aid, a in fr.actors.items():
            if aid in ignore:
                continue
            ax, ay, ayaw = a[0], a[1], a[2]
            if ego_poly is not None:
                gap = float(ego_poly.distance(Polygon(_obb(ax, ay, ayaw, *_dims_for(aid)))))
            else:
                gap = math.hypot(ax - ex, ay - ey) - _R_EGO - _R_NPC   # circle fallback
            if gap < frame_min_gap:
                frame_min_gap = gap
            if gap < min_d:
                min_d, t_closest, closest_xy = gap, fr.t, (ex, ey)
            if collision_gap is not None and gap <= collision_gap:
                contact_ids.add(aid)
                if t_contact is None:
                    t_contact, contact_xy = fr.t, (ex, ey)
                    hx, hy = math.cos(math.radians(eyaw)), math.sin(math.radians(eyaw))
                    contact_rel_lon = (ax - ex) * hx + (ay - ey) * hy   # <0 => NPC behind ego (rear-end)
            rng = math.hypot(ax - ex, ay - ey)
            if rng < min_center:
                min_center = rng
            if aid in prev:
                prng, pt = prev[aid]
                dt = fr.t - pt
                if dt > 1e-3:
                    closing = (prng - rng) / dt
                    if closing > 0.1:
                        ttc = max(gap, 0.0) / closing
                        if ttc < min_ttc:
                            min_ttc = ttc
            prev[aid] = (rng, fr.t)
        if frame_min_gap != math.inf:
            gap_series.append([ex, ey, frame_min_gap, fr.t])   # fr.t = SIM time (used for sim-time labeling)
    return (min_d, min_ttc, t_closest, t_contact, closest_xy, contact_xy, min_center, gap_series, contact_ids,
            contact_rel_lon, ego_lat_dev)
