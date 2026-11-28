"""Adapters — system-specific loaders that turn a concrete ADS/log format into a ``monitors.WindowBatch``.

The core monitors are system-independent; an adapter is the bridge from a real data source to the universal
monitor input. Add a new adapter module per ADS/log format; keep all format-specific knowledge here.

  * :mod:`monitors.adapters.apollo_recording` — Apollo cyber recording (+ captured camera frames).

Adapters are imported lazily (they pull heavy, environment-specific deps such as ``cyber_record``), so
importing ``monitors.adapters`` itself stays cheap; import the concrete adapter module when you need it.
"""
