"""End-to-end tests for mix_noise, manifest loading, benchmark runner, and reports."""

import csv
from pathlib import Path

import numpy as np

from voice_cmd.audio.wav_io import write_wav_int16
from voice_cmd.benchmark.evaluator import ComboSpec
from voice_cmd.benchmark.report import write_benchmark_reports
from voice_cmd.benchmark.runner import BenchmarkRunner
from voice_cmd.config.schema import (
    AppConfig,
    BenchmarkConfig,
    DatasetConfig,
    ExecutionConfig,
    KeywordEntryConfig,
    KeywordsConfig,
    KpiTargetsConfig,
    KwsModelConfig,
    MatrixConfig,
    ModelsRegistryConfig,
    ObservabilityConfig,
    ParamPresetConfig,
    RuntimeConfig,
    VadModelConfig,
)
from voice_cmd.engines.keyword_compiler import CompiledKeyword, CompiledKeywordSet
from voice_cmd.engines.kws import KwsAdapter
from voice_cmd.engines.vad import VadAdapter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from mix_noise import mix_audio_with_snr  # noqa: E402


class _MockVadBackend:
    def accept_waveform(self, samples: np.ndarray) -> None:
        return None

    def is_speech_detected(self) -> bool:
        return True

    def pop_segments(self) -> list[np.ndarray]:
        return []

    def flush(self) -> None:
        return None

    def clear(self) -> None:
        return None

    def reset(self) -> None:
        return None


class _MockKwsBackend:
    """Triggers WAKE on ~0.50 marker and EXIT on ~0.80 marker."""

    def __init__(self) -> None:
        self._hits: list[str] = []

    def accept_waveform(self, _sr: int, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        if np.any(np.abs(arr - 0.50) < 0.03):
            self._hits.append("小智小智")
        if np.any(np.abs(arr - 0.80) < 0.03):
            self._hits.append("退下退下")

    def decode(self) -> list[str]:
        out = list(self._hits)
        self._hits.clear()
        return out

    def input_finished(self) -> None:
        return None

    def reset_stream(self) -> None:
        self._hits.clear()


def _mock_engine_factory(
    _combo: ComboSpec,
    _kws_cfg: KwsModelConfig,
    vad_cfg: VadModelConfig,
    _app_cfg: AppConfig,
    _kw_path: Path,
) -> tuple[VadAdapter, KwsAdapter]:
    wake = CompiledKeyword("小智小智", "wake", ("x",), 1.5, 0.3, "小智小智")
    exit_kw = CompiledKeyword("退下退下", "exit", ("t",), 1.8, 0.2, "退下退下")
    cset = CompiledKeywordSet(
        entries=(wake, exit_kw),
        by_label={"小智小智": wake, "退下退下": exit_kw},
        by_tokens_str={"x": wake, "t": exit_kw},
        keywords_txt_content="",
    )
    return (
        VadAdapter(_MockVadBackend(), window_size=vad_cfg.window_size),
        KwsAdapter(_MockKwsBackend(), compiled_keywords=cset, sample_rate=16000),
    )


def test_mix_noise_snr_precision() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = 0.2 * np.sin(2.0 * np.pi * 500.0 * t)
    noise = 0.5 * np.cos(2.0 * np.pi * 120.0 * t)
    mixed = mix_audio_with_snr(clean, noise, snr_db=10.0)
    recovered_noise = mixed - clean
    measured_snr = 10.0 * np.log10(
        np.mean(clean ** 2) / np.mean(recovered_noise ** 2)
    )
    assert abs(measured_snr - 10.0) < 0.2


def test_end_to_end_benchmark_runner_and_reports(tmp_path: Path) -> None:
    sr = 16000
    # Create positive WAVs: 1 wake_quiet (hit), 1 wake_noisy (hit), 1 exit_isolated (hit), 1 exit_embedded (miss)
    pos_dir = tmp_path / "pos"
    neg_dir = tmp_path / "neg"
    pos_dir.mkdir()
    neg_dir.mkdir()

    def _tone_wav(path: Path, amp: float, dur_s: float = 1.0) -> None:
        arr = np.zeros(int(sr * dur_s), dtype=np.float32)
        arr[4000:5600] = amp
        write_wav_int16(path, arr, sample_rate=sr)

    _tone_wav(pos_dir / "wq1.wav", 0.50)
    _tone_wav(pos_dir / "wn1.wav", 0.50)
    _tone_wav(pos_dir / "ei1.wav", 0.80)
    _tone_wav(pos_dir / "ee1.wav", 0.10)  # miss intentionally

    # Negative WAVs: 3600s equivalent? Use 2 files of 5s each (10s total) with 1 false alarm -> FA/72h = 1 / (10/3600) * 72
    _tone_wav(neg_dir / "neg1.wav", 0.50, dur_s=5.0)  # 1 FA
    _tone_wav(neg_dir / "neg2.wav", 0.05, dur_s=5.0)  # 0 FA

    pos_csv = tmp_path / "pos.csv"
    with pos_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id", "wav_path", "category", "expected_keyword",
                "keyword_role", "acoustic_env", "snr_db", "speaker_id",
                "keyword_start_s", "keyword_end_s", "notes",
            ],
        )
        w.writeheader()
        w.writerow({"sample_id": "p1", "wav_path": str(pos_dir / "wq1.wav"), "category": "wake_quiet", "expected_keyword": "小智小智", "keyword_role": "wake", "acoustic_env": "quiet", "snr_db": "", "speaker_id": "s1", "keyword_start_s": "0.2", "keyword_end_s": "0.35", "notes": ""})
        w.writerow({"sample_id": "p2", "wav_path": str(pos_dir / "wn1.wav"), "category": "wake_noisy", "expected_keyword": "小智小智", "keyword_role": "wake", "acoustic_env": "cabin", "snr_db": "10", "speaker_id": "s1", "keyword_start_s": "0.2", "keyword_end_s": "0.35", "notes": ""})
        w.writerow({"sample_id": "p3", "wav_path": str(pos_dir / "ei1.wav"), "category": "exit_isolated", "expected_keyword": "退下退下", "keyword_role": "exit", "acoustic_env": "quiet", "snr_db": "", "speaker_id": "s1", "keyword_start_s": "0.2", "keyword_end_s": "0.35", "notes": ""})
        w.writerow({"sample_id": "p4", "wav_path": str(pos_dir / "ee1.wav"), "category": "exit_embedded", "expected_keyword": "退下退下", "keyword_role": "exit", "acoustic_env": "quiet", "snr_db": "", "speaker_id": "s1", "keyword_start_s": "0.2", "keyword_end_s": "0.35", "notes": ""})

    neg_csv = tmp_path / "neg.csv"
    with neg_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "wav_path", "category", "duration_s", "notes"])
        w.writeheader()
        w.writerow({"sample_id": "n1", "wav_path": str(neg_dir / "neg1.wav"), "category": "cabin_real", "duration_s": "", "notes": ""})
        w.writerow({"sample_id": "n2", "wav_path": str(neg_dir / "neg2.wav"), "category": "cabin_real", "duration_s": "", "notes": ""})

    registry = ModelsRegistryConfig(
        vad_models={
            "silero_v5": VadModelConfig(
                model_id="silero_v5",
                engine="silero_vad",
                model_path="dummy.onnx",
                window_size=512,
                license="MIT",
                commercial_status="commercial_approved",
            )
        },
        kws_models={
            "zh_en_int8": KwsModelConfig(
                model_id="zh_en_int8",
                precision="int8",
                encoder="e.onnx",
                decoder="d.onnx",
                joiner="j.onnx",
                tokens="t.txt",
                license="Apache-2.0",
                commercial_status="legal_review_required",
            )
        },
    )
    app_cfg = AppConfig(
        version=1,
        models_registry_path="models.yaml",
        runtime=RuntimeConfig(kws_model_id="zh_en_int8", vad_model_id="silero_v5"),
        keywords=KeywordsConfig(
            wake=[KeywordEntryConfig(text="小智小智")],
            exit=[KeywordEntryConfig(text="退下退下")],
        ),
        observability=ObservabilityConfig(
            log_dir=str(tmp_path / "logs"),
            clips_dir=str(tmp_path / "clips"),
            clip_pre_seconds=1.0,
            clip_post_seconds=0.5,
        ),
    )
    bench_cfg = BenchmarkConfig(
        version=1,
        models_registry_path="models.yaml",
        base_app_config_path="app.yaml",
        datasets=DatasetConfig(positive_manifest=str(pos_csv), negative_manifest=str(neg_csv)),
        execution=ExecutionConfig(num_workers=1, output_dir=str(tmp_path / "reports")),
        matrix=MatrixConfig(
            kws_models=["zh_en_int8"],
            vad_models=["silero_v5"],
            pipeline_modes=["parallel"],
            hpf_enabled=[False],
            param_grid=[ParamPresetConfig(name="balanced")],
        ),
        kpi_targets=KpiTargetsConfig(),
    )

    runner = BenchmarkRunner(bench_cfg, app_cfg, registry, engine_factory=_mock_engine_factory)
    run_id, metrics_list = runner.run(run_id="test_batch")
    assert len(metrics_list) == 1
    m = metrics_list[0]
    assert m.quiet_wake_tpr == 1.0
    assert m.noisy_wake_tpr == 1.0
    assert m.isolated_exit_recall == 1.0
    assert m.embedded_exit_recall == 0.0
    assert m.missed_positive_ids == ["p4"]
    assert m.fa_count == 1
    assert abs(m.neg_total_hours - (10.0 / 3600.0)) < 1e-6
    assert m.commercial_ready == "LEGAL_REVIEW"
    assert m.kpi_pass is False

    csv_p, md_p = write_benchmark_reports(
        output_dir=tmp_path / "reports",
        run_id=run_id,
        metrics_list=metrics_list,
        kpi_targets=bench_cfg.kpi_targets,
    )
    assert csv_p.is_file()
    assert md_p.is_file()
    md_text = md_p.read_text(encoding="utf-8")
    assert "p4" in md_text
    assert "LEGAL_REVIEW" in md_text
