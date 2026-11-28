"""Feature schema for the P/P/P/C safety-margin monitor (Drivora port).

The monitor reduces each Apollo record tick to a flat feature vector keyed by FEATURE_SPECS.
Features are sourced from the ADS's OWN module outputs in the cyber recording — Perception,
Prediction, Planning, Control — so the monitor is independent of the SIMULATOR driving Apollo.

This is the single source of truth: both the extractor and the offline learner key off
:data:`FEATURE_SPECS`. A feature the current run cannot populate is left ``None`` (rules treat it
as unknown and never fire on it), so the union schema is safe even when a channel is absent.

Ported from ApolloSimFuzz/ns_monitor/features/schema.py; the planning + ego-obstacle (prediction)
groups are kept and PERCEPTION + CONTROL groups are added.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class FeatureKind(str, Enum):
    FLOAT = "float"
    INT = "int"
    BOOL = "bool"
    STR = "str"


class Direction(str, Enum):
    LOWER_BAD = "lower_bad"     # smaller == closer to / past the boundary
    UPPER_BAD = "upper_bad"     # larger  == closer to / past the boundary
    NEUTRAL = "neutral"         # flag / categorical / context


class FeatureGroup(str, Enum):
    OUTPUT_STATUS = "output_status"
    KINEMATIC = "trajectory_kinematic"
    OBSTACLE = "obstacle_debug"
    ST_GRAPH = "st_graph"
    TRAFFIC_RULE = "traffic_rule"
    EGO_OBSTACLE = "ego_obstacle"      # planning x prediction interaction
    PERCEPTION = "perception"          # /apollo/perception/obstacles
    CONTROL = "control"                # /apollo/control


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: FeatureGroup
    kind: FeatureKind
    direction: Direction
    description: str
    unit: str = ""
    is_response: bool = False    # planning *response* to danger (lagging), not a leading indicator
    is_guard: bool = False       # rare-but-decisive safety guard, kept regardless of measured AUC


_SPECS: List[FeatureSpec] = [
    # ---- PLANNING: output status -------------------------------------------------
    FeatureSpec("estop_flag", FeatureGroup.OUTPUT_STATUS, FeatureKind.BOOL, Direction.NEUTRAL,
                "ADCTrajectory.estop.is_estop", is_response=True, is_guard=True),
    FeatureSpec("is_fallback_trajectory", FeatureGroup.OUTPUT_STATUS, FeatureKind.BOOL, Direction.NEUTRAL,
                "trajectory_type in {PATH_FALLBACK, SPEED_FALLBACK}", is_response=True),
    FeatureSpec("rss_safe", FeatureGroup.OUTPUT_STATUS, FeatureKind.BOOL, Direction.NEUTRAL,
                "ADCTrajectory.rss_info.is_rss_safe"),
    FeatureSpec("right_of_way_status", FeatureGroup.OUTPUT_STATUS, FeatureKind.INT, Direction.NEUTRAL,
                "0=unprotected,1=protected"),

    # ---- PLANNING: ego planned trajectory (kinematics) ---------------------------
    FeatureSpec("trajectory_point_count", FeatureGroup.KINEMATIC, FeatureKind.INT, Direction.LOWER_BAD,
                "len(trajectory_point); too small => incomplete plan"),
    FeatureSpec("trajectory_time_horizon_s", FeatureGroup.KINEMATIC, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "relative_time span of the plan", unit="s"),
    FeatureSpec("planned_max_decel_mps2", FeatureGroup.KINEMATIC, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "max (-a) over plan; braking demanded", unit="m/s^2", is_response=True),
    FeatureSpec("planned_max_jerk_mps3", FeatureGroup.KINEMATIC, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "max |da/dt| over plan", unit="m/s^3", is_response=True),
    FeatureSpec("planned_max_lateral_accel_mps2", FeatureGroup.KINEMATIC, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "max v^2*|kappa| over plan", unit="m/s^2"),
    FeatureSpec("hard_brake_duration_s", FeatureGroup.KINEMATIC, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "plan time with deceleration > 2.5 m/s^2", unit="s", is_response=True),
    FeatureSpec("planned_comes_to_stop", FeatureGroup.KINEMATIC, FeatureKind.BOOL, Direction.NEUTRAL,
                "plan decelerates from moving to ~0 within the horizon", is_response=True),

    # ---- PLANNING: obstacle interaction density (planning debug) -----------------
    FeatureSpec("num_obstacles", FeatureGroup.OBSTACLE, FeatureKind.INT, Direction.UPPER_BAD,
                "len(debug.planning_data.obstacle)"),
    FeatureSpec("obstacle_on_path_count", FeatureGroup.OBSTACLE, FeatureKind.INT, Direction.UPPER_BAD,
                "obstacles whose sl_boundary straddles the ego corridor"),
    FeatureSpec("decided_obstacle_ratio", FeatureGroup.OBSTACLE, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "fraction of obstacles given a non-ignore decision"),
    FeatureSpec("num_stop_decisions", FeatureGroup.OBSTACLE, FeatureKind.INT, Direction.UPPER_BAD,
                "obstacle decisions with a stop tag"),

    # ---- PLANNING: ST graph ------------------------------------------------------
    FeatureSpec("speed_profile_min_margin_to_boundary", FeatureGroup.ST_GRAPH, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "min s-clearance from speed profile to nearest forbidden ST boundary", unit="m"),

    # ---- PLANNING: traffic rule --------------------------------------------------
    FeatureSpec("light_stop_s", FeatureGroup.TRAFFIC_RULE, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "distance to the nearest signal stop line", unit="m"),

    # ---- PREDICTION x PLANNING: ego-plan vs predicted obstacle motion ------------
    FeatureSpec("predicted_min_gap_m", FeatureGroup.EGO_OBSTACLE, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "min over obstacles & horizon of time-aligned ego-obstacle surface gap", unit="m"),
    FeatureSpec("predicted_min_gap_time_s", FeatureGroup.EGO_OBSTACLE, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "time of the predicted closest approach (urgency)", unit="s"),
    FeatureSpec("predicted_ttc_s", FeatureGroup.EGO_OBSTACLE, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "first horizon time the predicted surface gap reaches 0", unit="s"),
    FeatureSpec("n_predicted_conflicts", FeatureGroup.EGO_OBSTACLE, FeatureKind.INT, Direction.UPPER_BAD,
                "obstacles whose predicted min gap drops below the conflict threshold"),

    # ---- PERCEPTION: current obstacle field (/apollo/perception/obstacles) -------
    FeatureSpec("perc_num_obstacles", FeatureGroup.PERCEPTION, FeatureKind.INT, Direction.UPPER_BAD,
                "len(perception_obstacle)"),
    FeatureSpec("perc_nearest_obstacle_distance_m", FeatureGroup.PERCEPTION, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "surface gap (bounding-circle) to the nearest perceived obstacle", unit="m"),
    FeatureSpec("perc_nearest_obstacle_speed_mps", FeatureGroup.PERCEPTION, FeatureKind.FLOAT, Direction.NEUTRAL,
                "speed of the nearest perceived obstacle", unit="m/s"),
    FeatureSpec("perc_max_closing_speed_mps", FeatureGroup.PERCEPTION, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "max range-rate of any obstacle toward ego, + = approaching", unit="m/s"),
    FeatureSpec("perc_min_vru_distance_m", FeatureGroup.PERCEPTION, FeatureKind.FLOAT, Direction.LOWER_BAD,
                "surface gap to the nearest pedestrian/cyclist", unit="m", is_guard=True),
    FeatureSpec("perc_nearest_obstacle_type", FeatureGroup.PERCEPTION, FeatureKind.STR, Direction.NEUTRAL,
                "type of the nearest perceived obstacle (VEHICLE/PEDESTRIAN/BICYCLE/...)", is_guard=True),

    # ---- CONTROL: actuator command (/apollo/control) ----------------------------
    FeatureSpec("ctl_brake_pct", FeatureGroup.CONTROL, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "ControlCommand.brake (0-100); large => emergency braking", unit="%", is_response=True),
    FeatureSpec("ctl_throttle_pct", FeatureGroup.CONTROL, FeatureKind.FLOAT, Direction.NEUTRAL,
                "ControlCommand.throttle (0-100)", unit="%"),
    FeatureSpec("ctl_abs_steer_pct", FeatureGroup.CONTROL, FeatureKind.FLOAT, Direction.UPPER_BAD,
                "|ControlCommand.steering_target| (0-100); large/erratic => instability", unit="%"),
    FeatureSpec("ctl_is_estop", FeatureGroup.CONTROL, FeatureKind.BOOL, Direction.NEUTRAL,
                "control issued an emergency stop", is_response=True, is_guard=True),
]

FEATURE_SPECS: Dict[str, FeatureSpec] = {s.name: s for s in _SPECS}

RESPONSE_FEATURES = frozenset(n for n, s in FEATURE_SPECS.items() if s.is_response)
GUARD_FEATURES = frozenset(n for n, s in FEATURE_SPECS.items() if s.is_guard)

# numeric features the learner / adaptive monitor can stack into a matrix (excludes bool/str)
NUMERIC_FEATURES = [n for n, s in FEATURE_SPECS.items() if s.kind in (FeatureKind.FLOAT, FeatureKind.INT)]


def validate_feature_name(name: str) -> None:
    if name not in FEATURE_SPECS:
        raise KeyError(f"unknown feature {name!r}; not in FEATURE_SPECS ({len(FEATURE_SPECS)} known)")


@dataclass
class FeatureVector:
    """A single extracted z_t. ``None`` means the feature could not be computed this tick; rules
    treat it as unknown and do not fire on it."""
    t: float
    sequence_num: int = 0
    values: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> Any:
        validate_feature_name(name)
        return self.values.get(name)

    def set(self, name: str, value: Any) -> None:
        validate_feature_name(name)
        self.values[name] = value

    def as_dict(self) -> Dict[str, Any]:
        return {name: self.values.get(name) for name in FEATURE_SPECS}
