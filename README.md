# EvoEye

> ⚠️ This repository is still under active maintenance and development; APIs and layout may change.

**FusionMonitor** — a learned runtime collision monitor for autonomous-driving stacks, plus the
data pipeline and scenario framework it needs to go from a raw ADS recording to a trained,
calibrated monitor.

EvoEye reads what the ADS *itself* produces — its Perception / Prediction / Planning / Control
(P/P/P/C) module outputs — rather than raw sensors, and predicts `P(collision within the risk
horizon)`. Because it consumes module outputs, it is model-agnostic and transfers across
geometry-specific failure modes that surrogate metrics (TTC, RSS) miss.

This is a self-contained slice extracted from the Drivora research codebase: **code only**, with the
heavy vendored data (native Apollo stack, HD maps, debug dumps, map caches) deliberately left out.

---

## Layout

```
EvoEye/
├── monitors/                 # the FusionMonitor + its network and the WindowBatch contract
│   ├── fusion_monitor.py     #   FusionMonitor — fit / score / load / partial_fit / calibrate_temperature
│   ├── nn_blocks.py          #   4-branch P/P/P/C encoder + temporal head, training/inference, temperature scaling
│   ├── features.py           #   feature/channel definitions (native ADS fields only)
│   ├── data.py               #   WindowBatch — the universal monitor input
│   ├── base.py               #   Monitor ABC
│   └── adapters/             #   format-specific loaders -> WindowBatch
│       └── apollo_recording.py  #   Apollo cyber recording (+ captured camera frames) -> WindowBatch
│
├── data_collection/          # recording -> per-window tensors (+ collision labeling & filtering)
│   ├── extract/
│   │   ├── struct_extract.py #   build_scenario(): recording -> per-frame P/P/P/C struct + hazard labels
│   │   └── encoder.py        #   assemble(): K-frame look-back tensors at fixed DT (rate-normalized)
│   ├── recording/
│   │   ├── recordio.py       #   iter_ticks(): read cyber records tick by tick
│   │   ├── recording.py      #   record discovery / channel names
│   │   └── safety.py         #   read_outcome(), valid_collision() — collision labeling + filtering
│   ├── monitor_core/features/#   PPPCFeatureExtractor + feature schema
│   └── scenario_gen/         #   load_trace() — observation-trace loader (ground-truth gaps/labels)
│
├── agent_corpus/             # the ADS-under-test integration (our code; no vendored Apollo)
│   ├── apollo/               #   ApolloRealAgent + Cyber bridge (publishers/subscribers/dreamview)
│   └── atomic/               #   CARLA leaderboard-style base agent + navigation
│
├── scenario_corpus/          # scenario definition (base tree + OpenSCENARIO executors)
├── scenario_elements/        # behaviors / criteria / triggers used to build scenarios
├── scenario_runner/          # container manager + scenario manager (CtnSimOperator, ScenarioManager)
├── tools/                    # GameTime, watchdog, result writer, recorder, env/logger helpers
└── registry/                 # fuzzer/manager/runner registries
```

---

## The monitor

```python
from monitors import FusionMonitor, WindowBatch

# architectures: "frame_pool" (default) pools the obstacle set per frame;
#   temporal head over the K-frame look-back: "concat" | "gru" | "lstm"
mon = FusionMonitor(arch="frame_pool", temporal="gru", epochs=25, lr=1e-3, batch_size=384, seed=0)

mon.fit(train_batch)                 # supervised, class-balanced BCE on labelled windows
mon.calibrate_temperature(val_batch) # optional temperature scaling for calibrated probabilities
scores = mon.score(test_batch)       # np.ndarray, one P(collision) per window

mon.save(path); FusionMonitor(...).load(path, like_batch)   # persist / restore
mon.partial_fit(batch, epochs=..., lr=...)                  # warm-start / incremental update
```

`FusionMonitor` reads four look-back tensors from a `WindowBatch` — `obs`, `mask`, `plan`, `aux` —
each a `K`-frame window assembled at a **fixed** `DT` (so the temporal context is rate-normalized;
the raw recording Hz does not change the look-back timescale).

Scenario-level detection (used in the experiments) flags a scenario when `J` consecutive windows
exceed a threshold θ; θ is calibrated to a target false-positive rate on safe-scenario negative
frames.

---

## From a recording to a batch

An **adapter** turns a concrete ADS/log format into the universal `WindowBatch`. The monitors are
system-independent; all format-specific knowledge lives in the adapter.

```python
from monitors.adapters.apollo_recording import scenario_to_batch, scenarios_to_batch

batch = scenario_to_batch(scenario_dir, sid, k_frames=5, with_images=True)   # one recording
batch = scenarios_to_batch([(dir1, sid1), (dir2, sid2)], k_frames=5)         # many, concatenated
```

Under the hood: `struct_extract.build_scenario()` parses the cyber record into per-frame P/P/P/C
structs and hazard labels, then `encoder.assemble()` builds the K-frame look-back tensors.

### Collision labeling & filtering

`data_collection/recording/safety.py` loads the observation trace (via
`data_collection/scenario_gen/monitor.load_trace`), computes per-frame OBB surface gaps, and labels
the hazard window as `[t_contact − horizon, t_contact)`, where `t_contact` is the first frame with
surface gap ≤ `COLLISION_GAP` (0.1 m).

`valid_collision(outcome)` drops **spurious** collisions so the monitor is not trained on artifacts:

- offline-detected collision count **>** sensor-detected count, or
- an NPC **rear-ends** the ego **and** the ego did **not** change lanes
  (`ego_lane_changed` = lateral offset from initial heading > `LANE_CHANGE_M`, 2.5 m).

A scenario failing `valid_collision` is excluded from `build_scenario`.

---

## Environments

Two venvs (uv-managed), matching the original pipeline:

- **extraction / recording / scenarios** — reads cyber records, builds `WindowBatch`
  (needs `cyber_record`, `shapely`, `pydantic`, `carla`, …)
- **monitor training / inference** — `FusionMonitor` fit/score (needs `torch`)

Torch is imported lazily inside the network factory, so importing `monitors` is cheap and does not
require torch until you actually train or score.

### External runtime dependencies (not vendored)

The only unresolved imports are environment-provided, by design:

- `torch` — monitor training/inference
- `carla`, `cyber.python.cyber_py3`, `modules.*.proto` — Apollo container / CARLA runtime
- `shapely`, `pydantic`, `py_trees`, `loguru`, `numpy`, `networkx`, `docker`, `cv2`, `PIL`, … — pip

Also intentionally **not** copied (data, not code): the native Apollo stack, Apollo HD maps
(`agent_corpus/apollo/map`), debug dumps (`agent_corpus/apollo/debug`), and the `scenario_gen` map
caches. Point the Apollo agent at an existing map directory if you need to run it live.
