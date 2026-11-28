"""T3 intent monitor — the dynamic guardrail.

Evaluates a LogicalScenario's `intent` predicates against an executed run's trace
(ego + actor trajectories). Returns, per predicate, whether it held and a
robustness margin (STL-style: >0 satisfied, magnitude = how strongly), plus an
overall verdict. The fuzzer uses this to (a) confirm the intended interaction
actually happened vs the REAL ADS, and (b) reject/penalize variants that drift
out of the intent.

Sim-agnostic; operates on an extracted trace (no CARLA). A loader for Drivora's
`observation.jsonl.gz` is included.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .logical import IntentPredicate, IntentSpec


# --------------------------------------------------------------------------- #
# trace
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    t: float
    ego: Tuple[float, float, float, float]                 # x, y, yaw(deg), speed
    actors: Dict[str, Tuple[float, float, float, float]]   # id -> (x,y,yaw,speed)


def load_trace(observation_path: str, ego_id: str = "ego_0") -> List[Frame]:
    """Load Drivora observation.jsonl.gz into a list of Frames.

    NPC actor ids: the config ids aren't in the observation (only carla ids), so
    NPCs are keyed positionally as 'npc_0','npc_1',... in spawn order. The logical
    scenario's single cut-in/lead actor maps to 'npc_0'."""
    frames: List[Frame] = []
    with gzip.open(observation_path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            fr = json.loads(line)
            e = fr.get("egos", {}).get(ego_id)
            if not e or not isinstance(e.get("location"), list):
                continue
            ex, ey = e["location"][0], e["location"][1]
            eyaw = e["rotation"][2] if isinstance(e.get("rotation"), list) else 0.0
            esp = math.hypot(e["velocity"][0], e["velocity"][1])
            actors = {}
            for i, v in enumerate(fr.get("other_actors", {}).get("vehicles", []) or []):
                if isinstance(v.get("location"), list):
                    actors[f"npc_{i}"] = (v["location"][0], v["location"][1],
                                          v["rotation"][2] if isinstance(v.get("rotation"), list) else 0.0,
                                          math.hypot(v["velocity"][0], v["velocity"][1]))
            for i, w in enumerate(fr.get("other_actors", {}).get("walkers", []) or []):
                if isinstance(w.get("location"), list):
                    actors[f"walker_{i}"] = (w["location"][0], w["location"][1], 0.0,
                                             math.hypot(w["velocity"][0], w["velocity"][1]))
            frames.append(Frame(t=fr.get("timestamp", len(frames) * 0.05), ego=(ex, ey, eyaw, esp), actors=actors))
    return frames


# --------------------------------------------------------------------------- #
# geometry helpers (ego-trajectory as the "ego lane/path")
# --------------------------------------------------------------------------- #
def _ego_path(trace: List[Frame]) -> List[Tuple[float, float]]:
    return [(f.ego[0], f.ego[1]) for f in trace]


def _lateral_to_path(path: List[Tuple[float, float]], x: float, y: float) -> float:
    return min(math.hypot(x - px, y - py) for (px, py) in path[::2]) if path else float("inf")


def _long_gap(ego: Tuple[float, float, float, float], ax: float, ay: float) -> float:
    """Signed longitudinal gap (actor ahead of ego +) along the ego heading."""
    ex, ey, eyaw, _ = ego
    rad = math.radians(eyaw)
    return (ax - ex) * math.cos(rad) + (ay - ey) * math.sin(rad)


# --------------------------------------------------------------------------- #
# metric series  (metric -> list of float over time, aligned to trace)
# --------------------------------------------------------------------------- #
_LANE_W = 2.0   # half-lane tolerance for "in ego lane"


def _metric_series(metric: str, actor: Optional[str], trace: List[Frame]) -> List[Optional[float]]:
    path = _ego_path(trace)
    out: List[Optional[float]] = []
    actor_speeds = [f.actors.get(actor, (0, 0, 0, 0))[3] for f in trace] if actor else []
    run_max_aspeed = max(actor_speeds) if actor_speeds else 0.0
    for i, f in enumerate(trace):
        a = f.actors.get(actor) if actor else None
        if metric == "ego_speed":
            out.append(f.ego[3]); continue
        if a is None:
            out.append(None); continue
        ax, ay, ayaw, asp = a
        if metric == "lane_merge":
            out.append(1.0 if _lateral_to_path(path, ax, ay) <= _LANE_W else 0.0)
        elif metric == "ped_in_path":
            # pedestrian enters the ego's path zone — wider tolerance because the crossing
            # is at a (wide) junction crosswalk, where the ego path and crosswalk centre can
            # be a few metres apart.
            out.append(1.0 if _lateral_to_path(path, ax, ay) <= 5.0 else 0.0)
        elif metric in ("lateral_gap",):
            out.append(_lateral_to_path(path, ax, ay))
        elif metric in ("long_gap", "long_gap_at_merge"):
            out.append(_long_gap(f.ego, ax, ay))
        elif metric == "actor_decel":
            out.append(run_max_aspeed - asp)            # how much the actor slowed from its peak
        elif metric == "ttc":
            gap = math.hypot(ax - f.ego[0], ay - f.ego[1])
            closing = f.ego[3] - asp
            out.append(gap / closing if closing > 0.1 else float("inf"))
        elif metric == "actor_in_junction":
            # cross-traffic enters the junction conflict ZONE = comes within ~10 m of the
            # ego's planned path (junction conflict areas are wide; _LANE_W=2 is half-lane).
            out.append(1.0 if _lateral_to_path(path, ax, ay) <= 10.0 else 0.0)
        else:
            out.append(None)
    return out


# --------------------------------------------------------------------------- #
# predicate evaluation
# --------------------------------------------------------------------------- #
def _robustness(value: float, pred: IntentPredicate) -> float:
    """STL-style robustness for `value op [lo,hi]` (>0 satisfied)."""
    lo, hi = pred.lo, pred.hi
    if pred.op == "between":
        return min(value - lo, hi - value)
    if pred.op == ">":
        return value - lo
    if pred.op == ">=":
        return value - lo
    if pred.op == "<":
        return hi - value if hi is not None else lo - value
    if pred.op == "<=":
        return (hi if hi is not None else lo) - value
    return -1.0


def build_actor_map(ls) -> Dict[str, str]:
    """Map logical actor ids -> trace keys (NPCs/walkers are keyed positionally in
    spawn order in the observation)."""
    from .logical import ActorKind
    m: Dict[str, str] = {}
    vi = wi = 0
    for a in ls.actors:
        if a.kind == ActorKind.PEDESTRIAN:
            m[a.id] = f"walker_{wi}"; wi += 1
        elif a.kind == ActorKind.VEHICLE:
            m[a.id] = f"npc_{vi}"; vi += 1
    return m


def _eval_predicate(pred: IntentPredicate, trace: List[Frame],
                    actor_map: Optional[Dict[str, str]] = None) -> Tuple[bool, float]:
    actor = (actor_map or {}).get(pred.actor, pred.actor)
    series = _metric_series(pred.metric, actor, trace)
    pts = [(trace[i].t, v) for i, v in enumerate(series) if v is not None]
    # window
    if pred.t_lo is not None:
        pts = [(t, v) for (t, v) in pts if t >= pred.t_lo]
    if pred.t_hi is not None:
        pts = [(t, v) for (t, v) in pts if t <= pred.t_hi]
    if not pts:
        return (False, float("-inf"))   # metric not evaluable / no data -> not satisfied
    robs = [_robustness(v, pred) for (_, v) in pts]
    if pred.temporal == "always":
        rob = min(robs)
    else:  # eventually
        rob = max(robs)
    return (rob >= 0.0, rob)


@dataclass
class IntentResult:
    satisfied: bool
    robustness: float                                  # min over predicates (overall margin)
    per_predicate: List[Tuple[str, bool, float]] = field(default_factory=list)

    def __str__(self) -> str:
        head = f"intent {'SATISFIED' if self.satisfied else 'VIOLATED'} (rob={self.robustness:.2f})"
        body = "\n".join(f"  {n}: {'ok' if s else 'X'} rob={r:.2f}" for n, s, r in self.per_predicate)
        return head + ("\n" + body if body else "")


def evaluate_intent(intent: IntentSpec, trace: List[Frame],
                    actor_map: Optional[Dict[str, str]] = None) -> IntentResult:
    """Evaluate all intent predicates on the trace; overall satisfied = all hold.

    `actor_map` maps logical actor ids -> trace keys (see build_actor_map)."""
    per = []
    for pred in intent.predicates:
        sat, rob = _eval_predicate(pred, trace, actor_map)
        per.append((pred.name, sat, rob))
    if not per:
        return IntentResult(True, 0.0, per)            # no intent => trivially satisfied
    overall = all(s for _, s, _ in per)
    rob_min = min(r for _, _, r in per)
    return IntentResult(overall, rob_min, per)
