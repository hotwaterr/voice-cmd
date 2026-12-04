"""Evaluation metrics, positive matching rules, 72h FA rate, and KPI checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from voice_cmd.benchmark.manifest import PositiveSample
from voice_cmd.config.schema import (
    CommercialStatus,
    KpiTargetsConfig,
    ParamPresetConfig,
    PipelineMode,
)
from voice_cmd.pipeline.state_machine import StateEvent


@dataclass(frozen=True, slots=True)
class ComboSpec:
    """Single experiment configuration point in the benchmark matrix."""

    combo_id: str
    kws_model_id: str
    kws_precision: str
    kws_commercial_status: CommercialStatus
    vad_model_id: str
    vad_commercial_status: CommercialStatus
    pipeline_mode: PipelineMode
    hpf_enabled: bool
    param_preset: ParamPresetConfig


@dataclass(frozen=True, slots=True)
class PositiveSampleResult:
    """Evaluation outcome for one positive sample (TP capped at 1)."""

    sample: PositiveSample
    hit: bool
    latency_ms: Optional[float]
    matched_pts_ms: Optional[float]


@dataclass(frozen=True, slots=True)
class FalseAlarmRecord:
    """False-alarm trigger recorded during negative evaluation."""

    sample_id: str
    wav_path: str
    category: str
    pts_ms: float
    keyword: str
    clip_path: str


@dataclass(slots=True)
class ComboMetrics:
    """Aggregated metrics for one ComboSpec."""

    spec: ComboSpec
    quiet_wake_total: int = 0
    quiet_wake_hits: int = 0
    quiet_wake_tpr: Optional[float] = None
    noisy_wake_total: int = 0
    noisy_wake_hits: int = 0
    noisy_wake_tpr: Optional[float] = None
    isolated_exit_total: int = 0
    isolated_exit_hits: int = 0
    isolated_exit_recall: Optional[float] = None
    embedded_exit_total: int = 0
    embedded_exit_hits: int = 0
    embedded_exit_recall: Optional[float] = None
    neg_total_hours: float = 0.0
    fa_count: int = 0
    fa_per_72h: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    rtf: float = 0.0
    peak_rss_mb: float = 0.0
    kpi_pass: bool = False
    kpi_failures: list[str] = field(default_factory=list)
    commercial_ready: str = "NO"
    missed_positive_ids: list[str] = field(default_factory=list)
    false_alarms: list[FalseAlarmRecord] = field(default_factory=list)


def evaluate_positive_sample(
    sample: PositiveSample,
    events: list[StateEvent],
    match_tolerance_s: float = 1.5,
) -> PositiveSampleResult:
    """Determine if a positive sample achieved a valid TP hit within its window."""
    target_event_type = (
        "WAKE_DETECTED" if sample.keyword_role == "wake" else "EXIT_DETECTED"
    )
    start_ms = (
        sample.keyword_start_s * 1000.0 if sample.keyword_start_s is not None else 0.0
    )
    end_ms = (
        (sample.keyword_end_s + match_tolerance_s) * 1000.0
        if sample.keyword_end_s is not None
        else float("inf")
    )

    for ev in events:
        if ev.event_type != target_event_type:
            continue
        if ev.keyword and sample.expected_keyword and ev.keyword != sample.expected_keyword:
            continue
        if start_ms <= ev.pts_ms <= end_ms:
            latency_ms = (
                max(0.0, ev.pts_ms - sample.keyword_end_s * 1000.0)
                if sample.keyword_end_s is not None
                else None
            )
            return PositiveSampleResult(
                sample=sample,
                hit=True,
                latency_ms=latency_ms,
                matched_pts_ms=ev.pts_ms,
            )

    return PositiveSampleResult(
        sample=sample,
        hit=False,
        latency_ms=None,
        matched_pts_ms=None,
    )


def compute_commercial_ready(
    kws_status: CommercialStatus,
    vad_status: CommercialStatus,
) -> str:
    """Combine KWS and VAD commercial statuses into YES / LEGAL_REVIEW / NO."""
    if "baseline_only" in (kws_status, vad_status):
        return "NO"
    if "legal_review_required" in (kws_status, vad_status):
        return "LEGAL_REVIEW"
    return "YES"


def _ratio(hits: int, total: int) -> Optional[float]:
    return (hits / float(total)) if total > 0 else None


def aggregate_combo_metrics(
    spec: ComboSpec,
    pos_results: list[PositiveSampleResult],
    false_alarms: list[FalseAlarmRecord],
    neg_total_hours: float,
    rtf: float,
    peak_rss_mb: float,
    kpi_targets: KpiTargetsConfig,
) -> ComboMetrics:
    """Aggregate per-sample outcomes into PRD KPIs and pass/fail flags."""
    m = ComboMetrics(
        spec=spec,
        neg_total_hours=float(neg_total_hours),
        fa_count=len(false_alarms),
        rtf=float(rtf),
        peak_rss_mb=float(peak_rss_mb),
        commercial_ready=compute_commercial_ready(
            spec.kws_commercial_status,
            spec.vad_commercial_status,
        ),
        false_alarms=list(false_alarms),
    )

    latencies: list[float] = []
    for res in pos_results:
        cat = res.sample.category
        if cat == "wake_quiet":
            m.quiet_wake_total += 1
            if res.hit:
                m.quiet_wake_hits += 1
        elif cat == "wake_noisy":
            m.noisy_wake_total += 1
            if res.hit:
                m.noisy_wake_hits += 1
        elif cat == "exit_isolated":
            m.isolated_exit_total += 1
            if res.hit:
                m.isolated_exit_hits += 1
        elif cat == "exit_embedded":
            m.embedded_exit_total += 1
            if res.hit:
                m.embedded_exit_hits += 1

        if not res.hit:
            m.missed_positive_ids.append(res.sample.sample_id)
        elif res.latency_ms is not None:
            latencies.append(res.latency_ms)

    m.quiet_wake_tpr = _ratio(m.quiet_wake_hits, m.quiet_wake_total)
    m.noisy_wake_tpr = _ratio(m.noisy_wake_hits, m.noisy_wake_total)
    m.isolated_exit_recall = _ratio(m.isolated_exit_hits, m.isolated_exit_total)
    m.embedded_exit_recall = _ratio(m.embedded_exit_hits, m.embedded_exit_total)

    if neg_total_hours > 0.0:
        m.fa_per_72h = (m.fa_count / neg_total_hours) * 72.0

    if latencies:
        arr = np.asarray(latencies, dtype=np.float64)
        m.avg_latency_ms = float(np.mean(arr))
        m.p95_latency_ms = float(np.percentile(arr, 95))

    failures: list[str] = []
    if m.quiet_wake_tpr is not None and m.quiet_wake_tpr < kpi_targets.min_quiet_wake_tpr:
        failures.append(f"quiet_wake_tpr={m.quiet_wake_tpr:.3f}<{kpi_targets.min_quiet_wake_tpr}")
    if m.noisy_wake_tpr is not None and m.noisy_wake_tpr < kpi_targets.min_noisy_wake_tpr:
        failures.append(f"noisy_wake_tpr={m.noisy_wake_tpr:.3f}<{kpi_targets.min_noisy_wake_tpr}")
    if (
        m.isolated_exit_recall is not None
        and m.isolated_exit_recall < kpi_targets.min_isolated_exit_recall
    ):
        failures.append(
            f"isolated_exit_recall={m.isolated_exit_recall:.3f}<{kpi_targets.min_isolated_exit_recall}"
        )
    if (
        m.embedded_exit_recall is not None
        and m.embedded_exit_recall < kpi_targets.min_embedded_exit_recall
    ):
        failures.append(
            f"embedded_exit_recall={m.embedded_exit_recall:.3f}<{kpi_targets.min_embedded_exit_recall}"
        )
    if m.fa_per_72h is not None and m.fa_per_72h > kpi_targets.max_fa_per_72h:
        failures.append(f"fa_per_72h={m.fa_per_72h:.2f}>{kpi_targets.max_fa_per_72h}")
    if m.p95_latency_ms is not None and m.p95_latency_ms > kpi_targets.max_latency_ms:
        failures.append(f"p95_latency_ms={m.p95_latency_ms:.1f}>{kpi_targets.max_latency_ms}")
    if m.rtf > kpi_targets.max_rtf:
        failures.append(f"rtf={m.rtf:.3f}>{kpi_targets.max_rtf}")
    if m.peak_rss_mb > kpi_targets.max_rss_mb:
        failures.append(f"peak_rss_mb={m.peak_rss_mb:.1f}>{kpi_targets.max_rss_mb}")

    m.kpi_failures = failures
    m.kpi_pass = len(failures) == 0
    return m
