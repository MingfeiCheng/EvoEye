"""Cyber recording of Apollo P/P/P/C channels around a scenario run.

The record-based monitor reads the ADS's OWN module outputs, so the canary must capture them. This
starts ``cyber_recorder`` inside the Apollo container recording the Perception/Prediction/Planning/
Control (+ localization) channels for the episode, then collects the ``.record`` into the run out_dir.
Best-effort throughout — a recording failure must never break the scenario run. No ApolloSimFuzz imports.
"""
from __future__ import annotations

import glob
import os
import subprocess
import time
from typing import List, Optional

# The ADS module-output channels to record. The first 5 are what the P/P/P/C extractor consumes; the
# rest (route + traffic light + chassis + tf) are captured for completeness / future analysis so the
# adaptive recordings match the GA recordings' channel set. (traffic_light publishes status
# continuously even with no light in view; routing_response is published when the route is set.)
#
# CAMERA: we also record the front camera's COMPRESSED image channel so the recording is self-contained
# for the image-based monitors (SelfOracle + our image branch) WITHOUT a side CARLA jpg dump. We record
# the *compressed* (JPEG) stream, not the raw ``.../image`` — raw front_6mm is ~6 MB/frame (GBs/scenario),
# while compressed is ~100-300 KB/frame. The bridge's sensor injector publishes this channel whenever the
# camera sensor is on and cv2 is available (it is — the Dreamview camera panel consumes the same channel).
CAMERA_NAME = "front_6mm"
CAMERA_COMPRESSED_CHANNEL = f"/apollo/sensor/camera/{CAMERA_NAME}/image/compressed"
RECORD_CHANNELS: List[str] = [
    "/apollo/perception/obstacles",
    "/apollo/prediction",
    "/apollo/planning",
    "/apollo/control",
    "/apollo/localization/pose",
    "/apollo/perception/traffic_light",
    "/apollo/routing_response",
    "/apollo/routing_response_history",
    "/apollo/canbus/chassis",
    "/tf",
    "/tf_static",
    CAMERA_COMPRESSED_CHANNEL,
]

_IN_CTN_DIR = "/apollo/data/records"


def _dexec(ctn: str, cmd: str, detach: bool = False, timeout: int = 60):
    base = ["docker", "exec"]
    if detach:
        base.append("-d")
    base += [ctn, "bash", "-lc", f"source /apollo/scripts/apollo_base.sh >/dev/null 2>&1; {cmd}"]
    return subprocess.run(base, capture_output=not detach, text=True, timeout=timeout)


# Apollo cyber_recorder binary; fall back to PATH if the bazel-bin path is absent.
_RECORDER = "/apollo/bazel-bin/cyber/tools/cyber_recorder/cyber_recorder"


def _ctn_run_dir(ctn: str, run_id: str) -> str:
    # /apollo is a SHARED host bind-mount across ALL worker containers, so /apollo/data/records is ONE
    # physical directory for every worker. Without namespacing, parallel workers all record to
    # /apollo/data/records/<sid> (sid is identical per campaign, e.g. "a_000001") and CLOBBER each other —
    # producing corrupt, byte-identical, mostly-unreadable records (few windows). Namespace each run dir by
    # CONTAINER name so the 4 workers write to disjoint paths. (Container PID namespaces are separate, so the
    # per-container `pkill cyber_recorder` still only touches that worker's recorder.)
    return f"{_IN_CTN_DIR}/{ctn}/{run_id}"


def is_recording(ctn: str) -> bool:
    """True iff a cyber_recorder process is currently running in the container."""
    try:
        r = _dexec(ctn, "pgrep -f '[c]yber_recorder' >/dev/null && echo UP || echo DOWN", timeout=20)
        return "UP" in (r.stdout or "")
    except Exception:
        return False


def start(ctn: str, run_id: str, channels: Optional[List[str]] = None) -> str:
    """Start cyber_recorder recording P/P/P/C into a PER-RUN subdir
    /apollo/data/records/<run_id>/recording.record*. The per-run subdir isolates each run so the
    fuzzing loop (many runs, same container) can't cross-contaminate records. VERIFIES the recorder
    actually came up (retries once) and waits for it to be subscribed BEFORE returning, so the caller
    starts the scenario with the recorder already ON (no missed opening frames, no silent no-record run).
    Returns the in-container run dir. (Still best-effort: the window-validity gate in the bridge re-runs a
    scenario whose record turns out unusable.)"""
    # one -c per channel (cyber_recorder takes a single channel per flag)
    chans = " ".join(f"-c {c}" for c in (channels or RECORD_CHANNELS))
    run_in = _ctn_run_dir(ctn, run_id)
    cr = (f'CR={_RECORDER}; command -v "$CR" >/dev/null 2>&1 || CR=cyber_recorder')
    for _attempt in range(2):
        try:
            _dexec(ctn, f"rm -rf {run_in}; mkdir -p {run_in}; pkill -f '[c]yber_recorder' 2>/dev/null; "
                        "for i in $(seq 1 10); do pgrep -f '[c]yber_recorder' >/dev/null || break; sleep 0.5; done; true")
            _dexec(ctn, f'{cr}; "$CR" record {chans} -o {run_in}/recording '
                        f">{run_in}/record.log 2>&1", detach=True)
        except Exception:
            pass
        # wait up to ~5s for the recorder PROCESS to be up, then a short settle so it has actually
        # subscribed to the -c channels before the scenario starts (pgrep only proves the process exists,
        # not that subscription finished — the settle minimizes missed opening frames).
        for _ in range(10):
            time.sleep(0.5)
            if is_recording(ctn):
                time.sleep(1.0)
                return run_in
    return run_in  # best-effort: couldn't confirm it came up; the bridge gate will catch an empty record


def stop_and_collect(ctn: str, run_id: str, out_dir: str) -> Optional[str]:
    """Gracefully stop the recorder (SIGINT so the .record index finalizes), then docker-cp ONLY this
    run's record chunks (/apollo/data/records/<run_id>/.) into ``out_dir/apollo_record/``. Returns the
    collected record DIRECTORY (all chunks), or None. MUST be called BEFORE the container is removed."""
    run_in = _ctn_run_dir(ctn, run_id)
    try:
        # SIGINT, then WAIT for the recorder to actually exit so it finalizes the .record index/chunks
        # (a premature force-kill truncates the recording -> 0 planning even when the run was fine, and
        # makes the post-run validation see "no recording" and skip the retry). Force-kill only stragglers.
        # SIGINT then wait LONGER for a clean exit (the recorder finalizes its index/last chunk on exit;
        # a force-kill before that truncates the .record -> DecodeError / "NoneType has no indexes" on read,
        # i.e. a corrupt recording the build then drops). Only force-kill a genuinely stuck recorder.
        _dexec(ctn, "pkill -INT -f '[c]yber_recorder' 2>/dev/null; "
                    "for i in $(seq 1 40); do pgrep -f '[c]yber_recorder' >/dev/null || break; sleep 1; done; true")
        time.sleep(1.0)
        _dexec(ctn, "pkill -f '[c]yber_recorder' 2>/dev/null; true")
    except Exception:
        pass
    # FINALIZE unindexed parts. A part whose trailing index never got written (recorder killed/raced
    # before it flushed) is UNREADABLE by the offline cyber_record lib (which seeks via that index) — its
    # entire MB are then silently dropped (e.g. a 31MB run collapsing to 62 windows). `cyber_recorder
    # recover` rebuilds the index from the sequential chunk data, so we recover any part that fails `info`
    # BEFORE copying it out — only replacing the original once the recovered copy verifies as readable.
    # (Validated: an unfinalized part went from 0 → 94 readable planning msgs after recover.) Must run AFTER
    # the recorder is fully stopped (above) — you cannot recover a file still being written.
    try:
        cr = f'CR={_RECORDER}; command -v "$CR" >/dev/null 2>&1 || CR=cyber_recorder'
        _dexec(ctn, f'{cr}; for f in {run_in}/recording.*; do [ -f "$f" ] || continue; '
                    f'if ! "$CR" info "$f" >/dev/null 2>&1; then '
                    f'"$CR" recover -f "$f" -o "$f.recovered" >/dev/null 2>&1; '
                    f'if "$CR" info "$f.recovered" >/dev/null 2>&1; then mv -f "$f.recovered" "$f"; '
                    f'else rm -f "$f.recovered"; fi; fi; done; true', timeout=300)
    except Exception:
        pass
    dest = os.path.join(out_dir, "apollo_record")
    os.makedirs(dest, exist_ok=True)
    try:
        # docker cp reads regardless of in-container file ownership; copy only THIS run's subdir
        subprocess.run(["docker", "cp", f"{ctn}:{run_in}/.", dest],
                       capture_output=True, timeout=180)
    except Exception:
        return None
    # cyber_recorder writes recording.NNNNN (no ".record" suffix) — match BOTH patterns (same as find_record)
    got = glob.glob(os.path.join(dest, "*.record*")) or glob.glob(os.path.join(dest, "recording.*"))
    return dest if got else None


def find_record(out_dir: str) -> Optional[str]:
    """Locate the collected Apollo record DIRECTORY inside a run output dir, or None. Returns the dir
    (not a single chunk) so the reader picks up ALL chunks of a split recording."""
    for d in (os.path.join(out_dir, "apollo_record"), out_dir):
        if glob.glob(os.path.join(d, "*.record*")) or glob.glob(os.path.join(d, "recording.*")):
            return d
    return None
