"""Matrix benchmark runner, manifest parsing, evaluation metrics, and reporting."""

from voice_cmd.benchmark.evaluator import (
    ComboMetrics,
    ComboSpec,
    PositiveSampleResult,
    aggregate_combo_metrics,
    evaluate_positive_sample,
)
from voice_cmd.benchmark.manifest import (
    NegativeSample,
    PositiveSample,
    load_negative_manifest,
    load_positive_manifest,
)
from voice_cmd.benchmark.report import write_benchmark_reports
from voice_cmd.benchmark.runner import BenchmarkRunner, expand_matrix_combos

__all__ = [
    "BenchmarkRunner",
    "ComboMetrics",
    "ComboSpec",
    "NegativeSample",
    "PositiveSample",
    "PositiveSampleResult",
    "aggregate_combo_metrics",
    "evaluate_positive_sample",
    "expand_matrix_combos",
    "load_negative_manifest",
    "load_positive_manifest",
    "write_benchmark_reports",
]
