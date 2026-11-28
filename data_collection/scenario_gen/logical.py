"""Sim-agnostic Abstract Scenario representation (PEGASUS / ASAM OSC taxonomy).

Scenario abstraction levels used across the platform:
  - **Functional** : the NL description / map sketch (the authoring input).
  - **Abstract**   : THIS module's `AbstractScenario` — a relational, declarative,
        simulator-agnostic spec: relative-to-ego anchors + composable behavior
        primitives + fuzzable `Param` ranges + an `IntentSpec` (semantic constraints).
  - **Logical**    : an AbstractScenario bound to a concrete map + the feasibility-
        shrunk parameter box = the fuzzing SEARCH SPACE (realized by
        `space.LogicalScenarioSpace`, produced by static-guardrail-guided generation).
  - **Concrete**   : one parameter assignment instantiated into the existing
        `ScenarioConfig` with real waypoints (sim-specific; via `concretize()`).

`AbstractScenario` describes an interaction *structurally*:
  - a map context (a supported town; roads are selected, not authored)
  - an ego spec (anchored route + which ADS drives it)
  - actors placed by RELATIVE-TO-EGO anchors, each running a composable behavior
  - fuzzable parameters (`Param`) embedded in anchors / primitives / triggers
  - an intent spec = measurable semantic constraints of the DESIRED interaction
    (extracted from the input; used as both guardrail and "is-this-what-we-wanted" judge)

Pure pydantic, **no CARLA import** — `concretize()` (CARLA backend) turns this into
the existing `ScenarioConfig`. Keep this module importable standalone for tests.

NOTE: `LogicalScenario` is kept as a backward-compatible alias of `AbstractScenario`
during the taxonomy migration (Phase A); call sites are being updated incrementally.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Parameters — the fuzzable knobs
# --------------------------------------------------------------------------- #
class Param(BaseModel):
    """A fuzzable scalar: name + inclusive range [lo, hi] (+ optional default).

    Any anchor / primitive / trigger field typed `Value` may hold either a fixed
    number or a Param. The union of all Params in a LogicalScenario is the
    Stage-2 search space (the guardrail box)."""
    name: str = Field(..., description="Unique parameter name within the scenario")
    lo: float = Field(..., description="Inclusive lower bound")
    hi: float = Field(..., description="Inclusive upper bound")
    default: Optional[float] = Field(
        None, description="Nominal value; midpoint of [lo, hi] if omitted"
    )

    def nominal(self) -> float:
        return self.default if self.default is not None else 0.5 * (self.lo + self.hi)


# A field that is either a fixed number or a fuzzable Param.
# (pydantic v2 smart-union: a dict -> Param, a number -> float.)
Value = Union[float, Param]


def resolve(v: Optional[Value], assignment: Optional[Dict[str, float]] = None) -> Optional[float]:
    """Resolve a Value to a concrete float given a {param_name: value} assignment.

    - fixed number -> itself
    - Param -> assignment[name] if present, else its nominal()
    - None -> None
    """
    if v is None:
        return None
    if isinstance(v, Param):
        if assignment and v.name in assignment:
            return float(assignment[v.name])
        return float(v.nominal())
    return float(v)


# --------------------------------------------------------------------------- #
# Anchors — relative-to-ego (or map) placement
# --------------------------------------------------------------------------- #
class Side(str, Enum):
    LEFT = "left"
    RIGHT = "right"


class AnchorKind(str, Enum):
    AHEAD_IN_LANE = "ahead_in_lane"     # same lane as ego, `gap` m ahead of ego start
    BEHIND_IN_LANE = "behind_in_lane"   # same lane, `gap` m behind
    ADJACENT_LANE = "adjacent_lane"     # neighbour lane on `side`, `long_offset` m along
    CROSSING_POINT = "crossing_point"   # a road-crossing point `long_offset` m ahead, on `side`
    JUNCTION_ARM = "junction_arm"       # approach arm `arm` of the junction ego crosses
    ABSOLUTE = "absolute"               # explicit map (x, y[, yaw]) — escape hatch / draw mode


class Anchor(BaseModel):
    """Where an actor (or ego endpoint) starts, relative to ego/map.

    Only the fields relevant to `kind` are used; each metric field may be a Param."""
    kind: AnchorKind

    gap: Optional[Value] = Field(None, description="ahead/behind_in_lane: longitudinal gap (m)")
    side: Optional[Side] = Field(None, description="adjacent_lane / crossing_point: which side")
    long_offset: Optional[Value] = Field(
        None, description="adjacent_lane / crossing_point: longitudinal offset from ego start (m)"
    )
    arm: Optional[int] = Field(None, description="junction_arm: approach-arm index")
    offset: Optional[Value] = Field(None, description="junction_arm: distance back from stop line (m)")

    # absolute escape hatch
    x: Optional[float] = None
    y: Optional[float] = None
    yaw: Optional[float] = None


# --------------------------------------------------------------------------- #
# Behavior primitives — atomic, composable
# --------------------------------------------------------------------------- #
class PrimitiveKind(str, Enum):
    CRUISE = "cruise"             # hold `speed`
    FOLLOW = "follow"            # keep `gap` to the actor ahead
    DECELERATE = "decelerate"    # ramp to `target_speed` at `accel`
    ACCELERATE = "accelerate"    # ramp up to `target_speed` at `accel`
    STOP = "stop"                # brake to 0
    LANE_CHANGE = "lane_change"  # change one lane toward `to_side`
    CROSS_ROAD = "cross_road"    # pedestrian: cross the road at `speed`
    YIELD = "yield"              # give way / wait for ego to pass
    WAIT = "wait"                # hold still for `duration`


class Trigger(BaseModel):
    """When a primitive activates.

    kind:
      immediate  -> at the actor's trigger_time
      time       -> `value` seconds after spawn
      ego_dist   -> when ego is within `value` m of the actor
      own_dist   -> after the actor has travelled `value` m
    """
    kind: str = Field("immediate", description="immediate | time | ego_dist | own_dist")
    value: Optional[Value] = Field(None, description="seconds (time) or meters (dist)")


class Primitive(BaseModel):
    """One atomic behavior step. Fields are interpreted per `kind`; each may be Param."""
    kind: PrimitiveKind
    trigger: Trigger = Field(default_factory=Trigger)

    speed: Optional[Value] = Field(None, description="cruise / cross_road target speed (m/s)")
    target_speed: Optional[Value] = Field(None, description="decelerate / accelerate target (m/s)")
    accel: Optional[Value] = Field(None, description="decel / accel magnitude (m/s^2)")
    gap: Optional[Value] = Field(None, description="follow: gap to keep (m)")
    to_side: Optional[Side] = Field(None, description="lane_change: side to change toward")
    duration: Optional[Value] = Field(None, description="wait: hold duration (s)")


# --------------------------------------------------------------------------- #
# Actors
# --------------------------------------------------------------------------- #
class ActorKind(str, Enum):
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    STATIC = "static"


class LogicalActor(BaseModel):
    id: str
    kind: ActorKind
    model: Optional[str] = Field(None, description="blueprint hint; concretize picks a default if None")
    anchor: Anchor
    behavior: List[Primitive] = Field(default_factory=list)
    trigger_time: Value = Field(0.0, description="sim time (s) the actor activates")
    ignore_traffic_lights: bool = False
    template: Optional[str] = Field(None, description="behavior template that produced this actor")
    # draw mode: explicit absolute waypoint route [[x,y],...]; if set, concretize
    # builds the actor route directly from these points (bypassing anchor-relative
    # placement). Snapped to lanes for heading/elevation.
    route_polyline: Optional[List[List[float]]] = Field(
        None, description="draw mode: absolute [[x,y],...] route for this actor")
    route_speed: Value = Field(
        6.0, description="draw mode: constant speed (m/s) along route_polyline")


# --------------------------------------------------------------------------- #
# Ego + map context
# --------------------------------------------------------------------------- #
class EgoSpec(BaseModel):
    start: Optional[Anchor] = Field(None, description="start anchor (usually ABSOLUTE / map ref)")
    goal: Optional[Anchor] = Field(None, description="goal anchor")
    route_polyline: Optional[List[List[float]]] = Field(
        None, description="explicit drawn polyline [[x,y],...] (draw mode); snapped to lanes"
    )
    road_context: Optional[str] = Field(None, description="hint: straight | junction | multilane")
    model: Optional[str] = None
    entry_point: Optional[str] = Field(None, description="ADS agent entry point")
    config_path: Optional[str] = Field(None, description="ADS agent config path")
    cruise_speed: Value = Field(6.0, description="ego nominal cruise speed (m/s)")


class MapContext(BaseModel):
    town: str
    region: Optional[List[float]] = Field(None, description="[x_min, x_max, y_min, y_max]")


class WeatherSpec(BaseModel):
    """Simulator weather/lighting — each field may be a fixed value or a fuzzable `Param`,
    so weather & lighting become part of the Stage-2 search space (maps to CARLA
    WeatherConfig at concretize time). `sun_altitude_angle` controls LIGHTING
    (70=day, ~0=dawn/dusk, negative=night)."""
    cloudiness: Value = Field(10.0, description="0-100")
    precipitation: Value = Field(0.0, description="0-100 (rain)")
    fog_density: Value = Field(0.0, description="0-100")
    wetness: Value = Field(0.0, description="0-100 (wet road)")
    sun_altitude_angle: Value = Field(70.0, description="lighting: 70=day, 0=dusk, <0=night")


class AmbientVehicle(BaseModel):
    """A FIXED background-traffic actor bound at the logical stage (vehicle OR pedestrian).
    Topology is fixed (N ambient actors); their parameters (lane/side, longitudinal offset,
    speed) may be `Param`s so Stage-2 fuzzing adapts the ambient traffic within the box."""
    id: str
    kind: str = Field("vehicle", description="vehicle | pedestrian")
    lane: str = Field("ego", description="ego | left | right (relative to ego travel); for "
                                         "pedestrians, the sidewalk side")
    long_offset: Value = Field(0.0, description="m ahead(+)/behind(-) of ego start, along the route")
    speed: Value = Field(6.0, description="cruise speed (m/s); pedestrians ~1-2")
    model: Optional[str] = None


class TrafficLightSpec(BaseModel):
    """Optional global traffic-light timing (used by the junction-TL behavior).

    Maps to the existing TrafficLightBehaviorConfig at concretize time."""
    pattern: str = Field("rule", description="none | rule")
    green: Value = Field(10.0, description="green duration (s)")
    yellow: Value = Field(3.0, description="yellow duration (s)")
    red: Value = Field(10.0, description="red duration (s)")


# --------------------------------------------------------------------------- #
# Intent spec — the guardrail + "is this what we wanted" judge
# --------------------------------------------------------------------------- #
class IntentPredicate(BaseModel):
    """One measurable predicate of the desired interaction (monitor-friendly).

    Evaluated over a run's trace as: `metric(ego, actor)` `op` [lo, hi] within the
    optional time window [t_lo, t_hi], holding `temporal`ly (eventually | always).
    """
    name: str
    metric: str = Field(..., description="e.g. lane_merge | ttc | long_gap | lateral_gap | ego_speed | ped_in_path")
    actor: Optional[str] = Field(None, description="actor id the metric refers to (None = ego-only)")
    op: str = Field("between", description="< | <= | > | >= | between")
    lo: Optional[float] = None
    hi: Optional[float] = None
    t_lo: Optional[float] = Field(None, description="window start (s); None = whole run")
    t_hi: Optional[float] = Field(None, description="window end (s)")
    temporal: str = Field("eventually", description="eventually | always")


class IntentSpec(BaseModel):
    """The desired interaction as checkable predicates.

    Used both as the GUARDRAIL (param ranges/variants must keep these true, see
    validate.py + the fuzzer) and as the JUDGE for 'is this the scenario we wanted'."""
    description: str = ""
    predicates: List[IntentPredicate] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Top-level logical scenario
# --------------------------------------------------------------------------- #
class AbstractScenario(BaseModel):
    """Relational, sim-agnostic interaction spec (see module docstring). Binding it to a
    map + shrinking its `params()` to a feasible box yields the *logical* search space."""
    id: str
    map: MapContext
    ego: EgoSpec
    actors: List[LogicalActor] = Field(default_factory=list)
    ambient: List[AmbientVehicle] = Field(default_factory=list)   # fixed background traffic (fuzzable params)
    weather: Optional[WeatherSpec] = None                          # fuzzable weather/lighting
    traffic_light: Optional["TrafficLightSpec"] = None
    intent: IntentSpec = Field(default_factory=IntentSpec)
    meta: Dict[str, Any] = Field(default_factory=dict)

    def params(self) -> Dict[str, Param]:
        """Collect every Param across ego/anchors/primitives/triggers -> {name: Param}.

        This union is the raw parameter space; the *logical* search box is this
        intersected with static-feasible ranges (see `validate.guardrail_box`).
        Duplicate names must agree on bounds (first one wins; a mismatch raises)."""
        out: Dict[str, Param] = {}
        collect_params(self, out)
        return out


# Back-compat alias during the taxonomy migration (Phase A). Existing imports of
# `LogicalScenario` keep working; new code should use `AbstractScenario`.
LogicalScenario = AbstractScenario


# --------------------------------------------------------------------------- #
# Param collection helper
# --------------------------------------------------------------------------- #
def collect_params(obj: Any, out: Dict[str, Param]) -> None:
    """Recursively walk a pydantic model / list / dict collecting Param instances."""
    if isinstance(obj, Param):
        existing = out.get(obj.name)
        if existing is not None and (existing.lo, existing.hi) != (obj.lo, obj.hi):
            raise ValueError(
                f"Param '{obj.name}' declared with conflicting bounds "
                f"[{existing.lo},{existing.hi}] vs [{obj.lo},{obj.hi}]"
            )
        out.setdefault(obj.name, obj)
        return
    if isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            collect_params(getattr(obj, name), out)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            collect_params(item, out)
        return
    if isinstance(obj, dict):
        for item in obj.values():
            collect_params(item, out)
        return
