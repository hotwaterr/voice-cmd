"""CSV and Markdown benchmark comparison report generator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from voice_cmd.benchmark.evaluator import ComboMetrics
from voice_cmd.config.schema import KpiTargetsConfig


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "N/A"


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def write_benchmark_reports(
    output_dir: str | Path,
    run_id: str,
    metrics_list: list[ComboMetrics],
    kpi_targets: KpiTargetsConfig,
    save_missed_positive_list: bool = True,
) -> tuple[Path, Path]:
    """Write ``summary.csv`` and ``report.md`` under ``output_dir/run_id``."""
    out_root = Path(output_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "summary.csv"
    md_path = out_root / "report.md"

    # Sort: KPI pass first, commercial ready YES -> LEGAL_REVIEW -> NO, lowest FA rate
    commercial_rank = {"YES": 0, "LEGAL_REVIEW": 1, "NO": 2}
    ordered = sorted(
        metrics_list,
        key=lambda m: (
            0 if m.kpi_pass else 1,
            commercial_rank.get(m.commercial_ready, 3),
            m.fa_per_72h if m.fa_per_72h is not None else float("inf"),
            -(m.quiet_wake_tpr or 0.0),
        ),
    )

    csv_fields = [
        "combo_id",
        "kws_model_id",
        "kws_precision",
        "kws_commercial_status",
        "vad_model_id",
        "vad_commercial_status",
        "pipeline_mode",
        "hpf_enabled",
        "param_preset",
        "quiet_wake_tpr",
        "noisy_wake_tpr",
        "isolated_exit_recall",
        "embedded_exit_recall",
        "neg_total_hours",
        "fa_count",
        "fa_per_72h",
        "avg_latency_ms",
        "p95_latency_ms",
        "rtf",
        "peak_rss_mb",
        "kpi_pass",
        "commercial_ready",
        "kpi_failures",
    ]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for m in ordered:
            writer.writerow(
                {
                    "combo_id": m.spec.combo_id,
                    "kws_model_id": m.spec.kws_model_id,
                    "kws_precision": m.spec.kws_precision,
                    "kws_commercial_status": m.spec.kws_commercial_status,
                    "vad_model_id": m.spec.vad_model_id,
                    "vad_commercial_status": m.spec.vad_commercial_status,
                    "pipeline_mode": m.spec.pipeline_mode,
                    "hpf_enabled": m.spec.hpf_enabled,
                    "param_preset": m.spec.param_preset.name,
                    "quiet_wake_tpr": _fmt_num(m.quiet_wake_tpr, 4),
                    "noisy_wake_tpr": _fmt_num(m.noisy_wake_tpr, 4),
                    "isolated_exit_recall": _fmt_num(m.isolated_exit_recall, 4),
                    "embedded_exit_recall": _fmt_num(m.embedded_exit_recall, 4),
                    "neg_total_hours": _fmt_num(m.neg_total_hours, 4),
                    "fa_count": m.fa_count,
                    "fa_per_72h": _fmt_num(m.fa_per_72h, 3),
                    "avg_latency_ms": _fmt_num(m.avg_latency_ms, 1),
                    "p95_latency_ms": _fmt_num(m.p95_latency_ms, 1),
                    "rtf": _fmt_num(m.rtf, 4),
                    "peak_rss_mb": _fmt_num(m.peak_rss_mb, 1),
                    "kpi_pass": "PASS" if m.kpi_pass else "FAIL",
                    "commercial_ready": m.commercial_ready,
                    "kpi_failures": "; ".join(m.kpi_failures),
                }
            )

    lines: list[str] = [
        f"# 语音唤醒与 VAD 多模型横向评测报告（Run: `{run_id}`）",
        "",
        "## 1. KPI 验收标准",
        f"- 安静近场唤醒率 ≥ `{kpi_targets.min_quiet_wake_tpr * 100:.1f}%`",
        f"- 轻噪唤醒率 ≥ `{kpi_targets.min_noisy_wake_tpr * 100:.1f}%`",
        f"- 孤立退出词召回率 ≥ `{kpi_targets.min_isolated_exit_recall * 100:.1f}%`",
        f"- 整句夹带退出词召回率 ≥ `{kpi_targets.min_embedded_exit_recall * 100:.1f}%`",
        f"- 误唤醒率 ≤ `{kpi_targets.max_fa_per_72h:.2f}` 次 / 72 小时",
        f"- P95 触发延迟 ≤ `{kpi_targets.max_latency_ms:.0f} ms`，RTF < `{kpi_targets.max_rtf:.2f}`，峰值 RSS < `{kpi_targets.max_rss_mb:.0f} MB`",
        "",
        "## 2. 推荐选型摘要（KPI 达标且非 baseline_only）",
    ]

    recommended = [
        m for m in ordered if m.kpi_pass and m.commercial_ready in ("YES", "LEGAL_REVIEW")
    ]
    if recommended:
        for m in recommended:
            lines.append(
                f"- **{m.spec.combo_id}** | 商用状态: `{m.commercial_ready}` | "
                f"安静唤醒: `{_fmt_pct(m.quiet_wake_tpr)}` | 轻噪唤醒: `{_fmt_pct(m.noisy_wake_tpr)}` | "
                f"夹带退出: `{_fmt_pct(m.embedded_exit_recall)}` | 72h 误唤醒: `{_fmt_num(m.fa_per_72h, 2)}` | "
                f"RTF: `{_fmt_num(m.rtf, 4)}`"
            )
    else:
        lines.append("- 当前批次暂无同时满足全部 KPI 且非 `baseline_only` 的组合，请结合下表调优阈值或扩展训练数据。")

    lines.extend(
        [
            "",
            "## 3. 全量矩阵对比表",
            "",
            "| Combo ID | 商用状态 | KPI | 安静唤醒 | 轻噪唤醒 | 孤立退出 | 夹带退出 | 72h误唤醒 | P95延迟(ms) | RTF | RSS(MB) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for m in ordered:
        lines.append(
            f"| `{m.spec.combo_id}` | `{m.commercial_ready}` | "
            f"`{'PASS' if m.kpi_pass else 'FAIL'}` | "
            f"{_fmt_pct(m.quiet_wake_tpr)} | {_fmt_pct(m.noisy_wake_tpr)} | "
            f"{_fmt_pct(m.isolated_exit_recall)} | {_fmt_pct(m.embedded_exit_recall)} | "
            f"{_fmt_num(m.fa_per_72h, 2)} ({m.fa_count}) | "
            f"{_fmt_num(m.p95_latency_ms, 1)} | {_fmt_num(m.rtf, 4)} | {_fmt_num(m.peak_rss_mb, 1)} |"
        )

    if save_missed_positive_list:
        lines.extend(["", "## 4. 漏检正样本与误唤醒切片明细", ""])
        for m in ordered:
            if not m.missed_positive_ids and not m.false_alarms:
                continue
            lines.append(f"### `{m.spec.combo_id}`")
            if m.missed_positive_ids:
                lines.append(f"- 漏检正样本 ID: `{', '.join(m.missed_positive_ids)}`")
            if m.false_alarms:
                lines.append("- 误唤醒事件:")
                for fa in m.false_alarms:
                    lines.append(
                        f"  - `{fa.sample_id}` ({fa.category}) @ `{fa.pts_ms:.0f}ms` "
                        f"word=`{fa.keyword}` clip=`{fa.clip_path}`"
                    )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
