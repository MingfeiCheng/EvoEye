"""Reading Apollo Cyber RT record files for offline P/P/P/C monitoring / learning.

A run's recording (made by :mod:`scenario_gen.ns_monitor.recording`) is one or more
``<run_id>.record`` chunks. :func:`iter_ticks` reads all five module-output channels in
record (time) order and pairs every ``/apollo/planning`` message with the most recent
Prediction / Perception / Control / Localization message — the same causal alignment the
online ADS sees live. Planning is the monitor clock because it carries the richest features
(plan kinematics, obstacle debug, ST graph) and the ego/obstacle interaction needs the plan.

Pure-Python ``cyber_record`` reader (uv env) — no Apollo Cyber RT runtime, no ApolloSimFuzz
imports. ``cyber_record`` parses each message from the proto descriptors embedded in the record,
so the returned protos are duck-typed exactly like the Apollo protos the extractor expects.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

from loguru import logger

PERCEPTION_TOPIC = "/apollo/perception/obstacles"
PREDICTION_TOPIC = "/apollo/prediction"
PLANNING_TOPIC = "/apollo/planning"
CONTROL_TOPIC = "/apollo/control"
LOCALIZATION_TOPIC = "/apollo/localization/pose"

_ALL_TOPICS = [PERCEPTION_TOPIC, PREDICTION_TOPIC, PLANNING_TOPIC,
               CONTROL_TOPIC, LOCALIZATION_TOPIC]


@dataclass
class Tick:
    """One planning tick plus the latest causal companion messages (any may be ``None``)."""
    t: float                       # planning cyber message time, s
    planning: object
    prediction: Optional[object] = None
    perception: Optional[object] = None
    control: Optional[object] = None
    localization: Optional[object] = None


def _record_parts(path: Union[str, Path]) -> List[Path]:
    p = Path(path)
    if p.is_dir():
        for pat in ("*.record.*", "*.record*", "recording.*"):
            parts = sorted(p.glob(pat))
            if parts:
                return parts
        raise FileNotFoundError(f"no record parts under {p}")
    if not p.exists():
        raise FileNotFoundError(p)
    return [p]


def iter_ticks(path: Union[str, Path], *, skipped: Optional[List] = None) -> Iterator[Tick]:
    """Yield a :class:`Tick` per ``/apollo/planning`` message, each carrying the latest prior
    Prediction/Perception/Control/Localization message. Reads all record chunks in order.

    ``skipped``: if a list is passed, the path of every chunk that could not be read (corrupt/
    unfinalized) is appended to it, so the caller can tell a COMPLETE recording from one that lost
    chunks (and must therefore verify hazard coverage before trusting position-based labels)."""
    from cyber_record.record import Record

    latest: Dict[str, Optional[object]] = {
        PREDICTION_TOPIC: None, PERCEPTION_TOPIC: None,
        CONTROL_TOPIC: None, LOCALIZATION_TOPIC: None,
    }
    # CHUNK-TOLERANT: a multi-chunk recording whose LAST chunk failed to finalize (recorder force-killed
    # before it wrote the index → AttributeError/DecodeError mid-read) still has fully-valid EARLIER chunks.
    # Read each chunk in its OWN try so one bad chunk only loses that chunk's tail, not the whole recording
    # (which would drop e.g. 82 good planning frames and force a needless re-run). Best-effort per chunk.
    for part in _record_parts(path):
        logger.debug("ns_monitor: reading P/P/P/C from {}", part)
        try:
            rec = Record(str(part))
            for topic, msg, t in rec.read_messages(topics=_ALL_TOPICS):
                if topic == PLANNING_TOPIC:
                    yield Tick(t=t / 1e9, planning=msg,
                               prediction=latest[PREDICTION_TOPIC],
                               perception=latest[PERCEPTION_TOPIC],
                               control=latest[CONTROL_TOPIC],
                               localization=latest[LOCALIZATION_TOPIC])
                elif topic in latest:
                    latest[topic] = msg
        except Exception as exc:
            if skipped is not None:
                skipped.append(str(part))
            logger.warning("ns_monitor: skipping unreadable record chunk {} ({}: {})",
                           part, type(exc).__name__, exc)
            continue


def iter_planning_with_prediction(path: Union[str, Path]):
    """Back-compat helper: ``(ADCTrajectory, latest_prediction_or_None)`` per planning tick."""
    for tk in iter_ticks(path):
        yield tk.planning, tk.prediction
