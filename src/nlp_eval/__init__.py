"""Reproducible evaluation pipeline for What Small Coding Models Can and Cannot Do."""

from nlp_eval.cache_key import CacheKeyInput, build_cache_key, hash_rendered_messages
from nlp_eval.config import ExperimentConfig, load_experiment_config
from nlp_eval.schemas import (
    SCHEMA_VERSION,
    CandidateRecord,
    ContainersLock,
    CostRecord,
    DatasetsLock,
    ExecutionMatrixRecord,
    HeldOutResultRecord,
    LockedBenchmarkEntry,
    LockedModelEntry,
    ModelsLock,
    RepairCheckpoint,
    RepairTrajectoryRecord,
    SandboxResult,
    SelectionDecisionRecord,
    SelectionTestRecord,
)
from nlp_eval.storage import (
    append_jsonl,
    read_json,
    read_jsonl,
    write_json_atomic,
    write_jsonl_atomic,
)

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "CacheKeyInput",
    "build_cache_key",
    "hash_rendered_messages",
    "ExperimentConfig",
    "load_experiment_config",
    "LockedModelEntry",
    "ModelsLock",
    "LockedBenchmarkEntry",
    "DatasetsLock",
    "ContainersLock",
    "SandboxResult",
    "CandidateRecord",
    "SelectionTestRecord",
    "ExecutionMatrixRecord",
    "RepairCheckpoint",
    "RepairTrajectoryRecord",
    "SelectionDecisionRecord",
    "HeldOutResultRecord",
    "CostRecord",
    "write_json_atomic",
    "read_json",
    "write_jsonl_atomic",
    "append_jsonl",
    "read_jsonl",
]
__version__ = "0.1.0"
