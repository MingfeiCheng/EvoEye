"""EvoEye data pipeline — trimmed monitor_core package.

Only the feature layer the recording->WindowBatch adapter needs is exposed here
(PPPCFeatureExtractor + the feature schema). The full SafetyMonitor stack
(status/config/rules/state/monitor) is intentionally excluded.
"""
from .features.schema import FeatureVector, FEATURE_SPECS, validate_feature_name  # noqa: F401
from .features.extractor import PPPCFeatureExtractor  # noqa: F401
