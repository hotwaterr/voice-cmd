"""Multi-process benchmark runner with per-worker ONNX model reuse."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Callable, Optional

from voice_cmd.audio.preprocess import AudioPreprocessor
from voice_cmd.audio.source import WavStreamAudioSource
from voice_cmd.benchmark.evaluator import (
    ComboMetrics,
    ComboSpec,
    FalseAlarmRecord,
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
from voice_cmd.config.schema import (
    AppConfig,
    BenchmarkConfig,
    KeywordsConfig,
    KeywordEntryConfig,
    KwsModelConfig,
    ModelsRegistryConfig,
    VadModelConfig,
    VadParamsConfig,
)
from voice_cmd.engines.keyword_compiler import CompiledKeywordSet, KeywordCompiler
from voice_cmd.engines.kws import KwsAdapter, SherpaKwsBackend
from voice_cmd.engines.vad import SherpaVadBackend, VadAdapter
from voice_cmd.observability.evidence import AudioEvidenceRecorder
from voice_cmd.observability.logger import EventLogger
from voice_cmd.observability.metrics import ResourceMonitor, get_current_rss_mb
from voice_cmd.pipeline.state_machine import VoiceState, VoiceStateMachine
from voice_cmd.pipeline.streaming_engine import StreamingEngine

EngineFactory = Callable[
    [ComboSpec, KwsModelConfig, VadModelConfig, AppConfig, Path],
    tuple[VadAdapter, KwsAdapter],
]

_WORKER_STATE: dict[str, object] = {}


def expand_matrix_combos(
    bench_cfg: BenchmarkConfig,
    registry: ModelsRegistryConfig,
) -> list[ComboSpec]:
    """Expand the Cartesian product of matrix axes into ComboSpec items."""
    combos: list[ComboSpec] = []
    for kws_id, vad_id, mode, hpf_on, preset in product(
        bench_cfg.matrix.kws_models,
        bench_cfg.matrix.vad_models,
        bench_cfg.matrix.pipeline_modes,
        bench_cfg.matrix.hpf_enabled,
        bench_cfg.matrix.param_grid,
    ):
        kws_cfg = registry.kws_models[kws_id]
        vad_cfg = registry.vad_models[vad_id]
        hpf_tag = "hpf_on" if hpf_on else "hpf_off"
        combo_id = f"{kws_id}__{vad_id}__{mode}__{hpf_tag}__{preset.name}"
        combos.append(
            ComboSpec(
                combo_id=combo_id,
                kws_model_id=kws_id,
                kws_precision=kws_cfg.precision,
                kws_commercial_status=kws_cfg.commercial_status,
                vad_model_id=vad_id,
                vad_commercial_status=vad_cfg.commercial_status,
                pipeline_mode=mode,
                hpf_enabled=bool(hpf_on),
                param_preset=preset,
            )
        )
    return combos


def _apply_preset_to_keywords(
    base_keywords: KeywordsConfig,
    combo: ComboSpec,
) -> KeywordsConfig:
    wake = [
        KeywordEntryConfig(
            text=k.text,
            boosting_score=combo.param_preset.wake_boosting_score,
            trigger_threshold=combo.param_preset.wake_trigger_threshold,
            tokens_override=k.tokens_override,
        )
        for k in base_keywords.wake
    ]
    exit_kws = [
        KeywordEntryConfig(
            text=k.text,
            boosting_score=combo.param_preset.exit_boosting_score,
            trigger_threshold=combo.param_preset.exit_trigger_threshold,
            tokens_override=k.tokens_override,
        )
        for k in base_keywords.exit
    ]
    return KeywordsConfig(wake=wake, exit=exit_kws)


def build_sherpa_adapters(
    combo: ComboSpec,
    kws_cfg: KwsModelConfig,
    vad_cfg: VadModelConfig,
    app_cfg: AppConfig,
    compiled_keywords_path: Path,
    num_threads: int = 1,
) -> tuple[VadAdapter, KwsAdapter]:
    """Create production SherpaVadBackend + SherpaKwsBackend adapters."""
    effective_kw = _apply_preset_to_keywords(app_cfg.keywords, combo)
    compiled = KeywordCompiler.compile(
        effective_kw,
        tokens_path=kws_cfg.tokens,
        tokens_type=kws_cfg.tokens_type,
        model_id=kws_cfg.model_id,
        lexicon_path=kws_cfg.lexicon,
        output_path=compiled_keywords_path,
    )
    vad_params = replace(app_cfg.vad_params, threshold=combo.param_preset.vad_threshold)
    vad_backend = SherpaVadBackend(
        vad_cfg,
        vad_params=vad_params,
        num_threads=num_threads,
        sample_rate=app_cfg.audio.target_sample_rate,
    )
    kws_backend = SherpaKwsBackend(
        kws_cfg,
        keywords_file=compiled_keywords_path,
        num_threads=num_threads,
        sample_rate=app_cfg.audio.target_sample_rate,
    )
    return (
        VadAdapter(vad_backend, window_size=vad_cfg.window_size),
        KwsAdapter(
            kws_backend,
            compiled_keywords=compiled,
            sample_rate=app_cfg.audio.target_sample_rate,
        ),
    )


def _create_engine_for_combo(
    combo: ComboSpec,
    kws_cfg: KwsModelConfig,
    vad_cfg: VadModelConfig,
    app_cfg: AppConfig,
    run_id: str,
    clips_dir: Path,
    keywords_cache_dir: Path,
    save_evidence: bool,
    num_threads: int,
    engine_factory: Optional[EngineFactory] = None,
) -> StreamingEngine:
    kw_path = keywords_cache_dir / f"{combo.combo_id}_keywords.txt"
    if engine_factory is not None:
        vad_adapter, kws_adapter = engine_factory(
            combo, kws_cfg, vad_cfg, app_cfg, kw_path
        )
    else:
        vad_adapter, kws_adapter = build_sherpa_adapters(
            combo, kws_cfg, vad_cfg, app_cfg, kw_path, num_threads=num_threads
        )

    preproc = AudioPreprocessor(
        target_sample_rate=app_cfg.audio.target_sample_rate,
        hpf_enabled=combo.hpf_enabled,
        hpf_cutoff_hz=app_cfg.audio.hpf.cutoff_hz,
        hpf_order=app_cfg.audio.hpf.order,
    )
    # Disable silence timeout during deterministic benchmark scoring
    sm_cfg = replace(app_cfg.state_machine, silence_timeout_s=0.0, play_beep=False)
    sm = VoiceStateMachine(sm_cfg)
    recorder = (
        AudioEvidenceRecorder(
            clips_dir=clips_dir,
            run_id=run_id,
            combo_id=combo.combo_id,
            sample_rate=app_cfg.audio.target_sample_rate,
            pre_seconds=app_cfg.observability.clip_pre_seconds,
            post_seconds=app_cfg.observability.clip_post_seconds,
            enabled=save_evidence,
        )
        if save_evidence
        else None
    )
    return StreamingEngine(
        preprocessor=preproc,
        vad=vad_adapter,
        kws=kws_adapter,
        state_machine=sm,
        pipeline_mode=combo.pipeline_mode,
        pre_roll_ms=app_cfg.runtime.pre_roll_ms,
        sample_rate=app_cfg.audio.target_sample_rate,
        evidence_recorder=recorder,
        collect_asr_segments=False,
    )


def _init_worker(
    combo: ComboSpec,
    kws_cfg: KwsModelConfig,
    vad_cfg: VadModelConfig,
    app_cfg: AppConfig,
    run_id: str,
    clips_dir_str: str,
    keywords_cache_dir_str: str,
    save_evidence: bool,
    num_threads: int,
    frame_duration_ms: int,
) -> None:
    engine = _create_engine_for_combo(
        combo=combo,
        kws_cfg=kws_cfg,
        vad_cfg=vad_cfg,
        app_cfg=app_cfg,
        run_id=run_id,
        clips_dir=Path(clips_dir_str),
        keywords_cache_dir=Path(keywords_cache_dir_str),
        save_evidence=save_evidence,
        num_threads=num_threads,
    )
    _WORKER_STATE.clear()
    _WORKER_STATE["engine"] = engine
    _WORKER_STATE["frame_duration_ms"] = frame_duration_ms


def _eval_positive_task(
    task: tuple[PositiveSample, float],
) -> tuple[PositiveSampleResult, list[dict], float, float, float]:
    sample, match_tolerance_s = task
    engine: StreamingEngine = _WORKER_STATE["engine"]  # type: ignore[assignment]
    frame_ms: int = _WORKER_STATE["frame_duration_ms"]  # type: ignore[assignment]
    initial_state = (
        VoiceState.ACTIVE if sample.keyword_role == "exit" else VoiceState.IDLE
    )
    engine.reset(initial_state=initial_state)
    src = WavStreamAudioSource(sample.wav_path, frame_duration_ms=frame_ms)
    summary = engine.run_frames(src, sample_id=sample.sample_id)
    res = evaluate_positive_sample(sample, summary.events, match_tolerance_s)
    serialized = [
        {
            "sample_id": sample.sample_id,
            "wav_path": sample.wav_path,
            "event": ev,
            "clip_path": "",
        }
        for ev in summary.events
    ]
    return res, serialized, summary.total_audio_s, summary.infer_time_s, get_current_rss_mb()


def _eval_negative_task(
    sample: NegativeSample,
) -> tuple[list[FalseAlarmRecord], list[dict], float, float, float]:
    engine: StreamingEngine = _WORKER_STATE["engine"]  # type: ignore[assignment]
    frame_ms: int = _WORKER_STATE["frame_duration_ms"]  # type: ignore[assignment]
    engine.reset(initial_state=VoiceState.IDLE)
    src = WavStreamAudioSource(sample.wav_path, frame_duration_ms=frame_ms)
    summary = engine.run_frames(src, sample_id=sample.sample_id)

    fas: list[FalseAlarmRecord] = []
    serialized: list[dict] = []
    clip_idx = 0
    for ev in summary.events:
        clip_path = ""
        if ev.event_type == "WAKE_DETECTED":
            if clip_idx < len(summary.evidence_paths):
                clip_path = summary.evidence_paths[clip_idx]
                clip_idx += 1
            fas.append(
                FalseAlarmRecord(
                    sample_id=sample.sample_id,
                    wav_path=sample.wav_path,
                    category=sample.category,
                    pts_ms=ev.pts_ms,
                    keyword=ev.keyword or "",
                    clip_path=clip_path,
                )
            )
        serialized.append(
            {
                "sample_id": sample.sample_id,
                "wav_path": sample.wav_path,
                "event": ev,
                "clip_path": clip_path,
            }
        )
    return fas, serialized, summary.total_audio_s, summary.infer_time_s, get_current_rss_mb()


class BenchmarkRunner:
    """Executes matrix evaluations across models, pipeline modes, and param presets."""

    def __init__(
        self,
        bench_cfg: BenchmarkConfig,
        app_cfg: AppConfig,
        registry: ModelsRegistryConfig,
        engine_factory: Optional[EngineFactory] = None,
    ) -> None:
        self.bench_cfg = bench_cfg
        self.app_cfg = app_cfg
        self.registry = registry
        self.engine_factory = engine_factory

    def run(
        self,
        run_id: Optional[str] = None,
        output_dir_override: Optional[str | Path] = None,
        workers_override: Optional[int] = None,
    ) -> tuple[str, list[ComboMetrics]]:
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = Path(
            output_dir_override or self.bench_cfg.execution.output_dir
        ) / run_id
        out_root.mkdir(parents=True, exist_ok=True)
        clips_dir = Path(self.app_cfg.observability.clips_dir)
        kw_cache_dir = out_root / "_compiled_keywords"
        kw_cache_dir.mkdir(parents=True, exist_ok=True)

        pos_samples = load_positive_manifest(self.bench_cfg.datasets.positive_manifest)
        neg_samples = load_negative_manifest(self.bench_cfg.datasets.negative_manifest)
        neg_total_hours = sum(s.duration_s for s in neg_samples) / 3600.0

        combos = expand_matrix_combos(self.bench_cfg, self.registry)
        num_workers = int(workers_override or self.bench_cfg.execution.num_workers)
        num_threads = int(self.bench_cfg.execution.num_threads_per_worker)
        save_fa_clips = bool(self.bench_cfg.execution.save_false_alarm_clips)

        event_logger = EventLogger(self.app_cfg.observability.log_dir, run_id=run_id)
        all_metrics: list[ComboMetrics] = []
        try:
            for combo in combos:
                kws_cfg = self.registry.kws_models[combo.kws_model_id]
                vad_cfg = self.registry.vad_models[combo.vad_model_id]
                res_mon = ResourceMonitor()
                pos_results: list[PositiveSampleResult] = []
                false_alarms: list[FalseAlarmRecord] = []

                use_mp = (
                    num_workers > 1
                    and self.engine_factory is None
                    and (len(pos_samples) + len(neg_samples)) > 1
                )

                if use_mp:
                    with ProcessPoolExecutor(
                        max_workers=num_workers,
                        initializer=_init_worker,
                        initargs=(
                            combo,
                            kws_cfg,
                            vad_cfg,
                            self.app_cfg,
                            run_id,
                            str(clips_dir),
                            str(kw_cache_dir),
                            save_fa_clips,
                            num_threads,
                            self.app_cfg.audio.frame_duration_ms,
                        ),
                    ) as pool:
                        pos_tasks = [
                            (s, self.bench_cfg.datasets.match_tolerance_s)
                            for s in pos_samples
                        ]
                        for res, ev_items, aud_s, inf_s, rss in pool.map(
                            _eval_positive_task, pos_tasks
                        ):
                            pos_results.append(res)
                            res_mon.record(aud_s, inf_s, rss)
                            for item in ev_items:
                                event_logger.log_event(
                                    run_id=run_id,
                                    combo_id=combo.combo_id,
                                    source_type="offline_positive",
                                    sample_id=item["sample_id"],
                                    wav_path=item["wav_path"],
                                    event=item["event"],
                                    evidence_clip_path=item["clip_path"],
                                )

                        for fas, ev_items, aud_s, inf_s, rss in pool.map(
                            _eval_negative_task, neg_samples
                        ):
                            false_alarms.extend(fas)
                            res_mon.record(aud_s, inf_s, rss)
                            for item in ev_items:
                                event_logger.log_event(
                                    run_id=run_id,
                                    combo_id=combo.combo_id,
                                    source_type="offline_negative",
                                    sample_id=item["sample_id"],
                                    wav_path=item["wav_path"],
                                    event=item["event"],
                                    evidence_clip_path=item["clip_path"],
                                )
                else:
                    engine = _create_engine_for_combo(
                        combo=combo,
                        kws_cfg=kws_cfg,
                        vad_cfg=vad_cfg,
                        app_cfg=self.app_cfg,
                        run_id=run_id,
                        clips_dir=clips_dir,
                        keywords_cache_dir=kw_cache_dir,
                        save_evidence=save_fa_clips,
                        num_threads=num_threads,
                        engine_factory=self.engine_factory,
                    )
                    frame_ms = self.app_cfg.audio.frame_duration_ms

                    for sample in pos_samples:
                        init_state = (
                            VoiceState.ACTIVE
                            if sample.keyword_role == "exit"
                            else VoiceState.IDLE
                        )
                        engine.reset(initial_state=init_state)
                        src = WavStreamAudioSource(sample.wav_path, frame_duration_ms=frame_ms)
                        summary = engine.run_frames(src, sample_id=sample.sample_id)
                        res_mon.record(summary.total_audio_s, summary.infer_time_s)
                        pos_results.append(
                            evaluate_positive_sample(
                                sample,
                                summary.events,
                                match_tolerance_s=self.bench_cfg.datasets.match_tolerance_s,
                            )
                        )
                        for ev in summary.events:
                            event_logger.log_event(
                                run_id=run_id,
                                combo_id=combo.combo_id,
                                source_type="offline_positive",
                                sample_id=sample.sample_id,
                                wav_path=sample.wav_path,
                                event=ev,
                            )

                    for neg in neg_samples:
                        engine.reset(initial_state=VoiceState.IDLE)
                        src = WavStreamAudioSource(neg.wav_path, frame_duration_ms=frame_ms)
                        summary = engine.run_frames(src, sample_id=neg.sample_id)
                        res_mon.record(summary.total_audio_s, summary.infer_time_s)
                        clip_idx = 0
                        for ev in summary.events:
                            clip_path = ""
                            if ev.event_type == "WAKE_DETECTED":
                                if clip_idx < len(summary.evidence_paths):
                                    clip_path = summary.evidence_paths[clip_idx]
                                    clip_idx += 1
                                false_alarms.append(
                                    FalseAlarmRecord(
                                        sample_id=neg.sample_id,
                                        wav_path=neg.wav_path,
                                        category=neg.category,
                                        pts_ms=ev.pts_ms,
                                        keyword=ev.keyword or "",
                                        clip_path=clip_path,
                                    )
                                )
                            event_logger.log_event(
                                run_id=run_id,
                                combo_id=combo.combo_id,
                                source_type="offline_negative",
                                sample_id=neg.sample_id,
                                wav_path=neg.wav_path,
                                event=ev,
                                evidence_clip_path=clip_path,
                            )

                metrics = aggregate_combo_metrics(
                    spec=combo,
                    pos_results=pos_results,
                    false_alarms=false_alarms,
                    neg_total_hours=neg_total_hours,
                    rtf=res_mon.rtf,
                    peak_rss_mb=res_mon.peak_rss_mb,
                    kpi_targets=self.bench_cfg.kpi_targets,
                )
                all_metrics.append(metrics)
        finally:
            event_logger.close()

        return run_id, all_metrics
