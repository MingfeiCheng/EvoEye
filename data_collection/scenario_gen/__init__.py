"""EvoEye — trimmed scenario_gen package.

Only the trace-loading path used by the recording-extraction pipeline is exposed
(`load_trace` + the `logical` intent types it depends on). The full authoring
platform (behaviors/validate/library/space/fuzz/nlp/mapcache) is intentionally excluded.
"""
from .logical import IntentPredicate, IntentSpec  # noqa: F401
from .monitor import load_trace  # noqa: F401
