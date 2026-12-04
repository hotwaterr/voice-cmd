"""Unified CLI entry point for voice-cmd POC."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional, Sequence

from voice_cmd.audio.preprocess import AudioPreprocessor
from voice_cmd.audio.source import MicAudioSource, list_input_devices
from voice_cmd.audio.wav_io import write_wav_int16
from voice_cmd.benchmark.report import write_benchmark_reports
from voice_cmd.benchmark.runner import BenchmarkRunner
from voice_cmd.config.loader import (
    load_app_config,
    load_benchmark_config,
    load_models_registry,
)
from voice_cmd.config.schema import ConfigValidationError, validate_app_config
from voice_cmd.engines.keyword_compiler import KeywordCompiler, KeywordValidationError
from voice_cmd.engines.kws import KwsAdapter, SherpaKwsBackend
from voice_cmd.engines.vad import SherpaVadBackend, VadAdapter
from voice_cmd.observability.evidence import AudioEvidenceRecorder
from voice_cmd.observability.logger import (
    EventLogger,
    RealtimeConsoleDisplay,
    play_state_beep,
)
from voice_cmd.pipeline.state_machine import StateEvent, VoiceStateMachine
from voice_cmd.pipeline.streaming_engine import StreamingEngine


def _cmd_list_devices(_args: argparse.Namespace) -> int:
    devices = list_input_devices()
    if not devices:
        print("未检测到可用的音频输入设备。")
        return 0
    print(f"{'ID':<4} {'Default':<8} {'Ch':<4} {'Rate(Hz)':<10} Name")
    print("-" * 64)
    for dev in devices:
        default_mark = "*" if dev["is_default"] else ""
        print(
            f"{dev['index']:<4} {default_mark:<8} {dev['max_input_channels']:<4} "
            f"{int(dev['default_samplerate']):<10} {dev['name']}"
        )
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        registry = load_models_registry(
            args.models,
            check_files_exist=args.check_files,
        )
        app_cfg, _ = load_app_config(
            args.app,
            models_registry_override=args.models,
            check_files_exist=args.check_files,
        )
        bench_cfg, _, _ = load_benchmark_config(
            args.benchmark,
            models_registry_override=args.models,
            check_files_exist=args.check_files,
        )
        if args.check_files:
            for kws_id in bench_cfg.matrix.kws_models:
                kws_cfg = registry.kws_models[kws_id]
                KeywordCompiler.compile(
                    app_cfg.keywords,
                    tokens_path=kws_cfg.tokens,
                    tokens_type=kws_cfg.tokens_type,
                    model_id=kws_id,
                    lexicon_path=kws_cfg.lexicon,
                )
    except (ConfigValidationError, KeywordValidationError, FileNotFoundError) as exc:
        print(f"[配置校验失败]\n{exc}", file=sys.stderr)
        return 1

    print("[配置校验通过]")
    print(
        f"- models.yaml: {len(registry.vad_models)} 个 VAD 模型, "
        f"{len(registry.kws_models)} 个 KWS 模型"
    )
    print(
        f"- app.yaml: KWS={app_cfg.runtime.kws_model_id}, "
        f"VAD={app_cfg.runtime.vad_model_id}, MODE={app_cfg.runtime.pipeline_mode}, "
        f"HPF={'ON' if app_cfg.audio.hpf.enabled else 'OFF'}"
    )
    total_combos = (
        len(bench_cfg.matrix.kws_models)
        * len(bench_cfg.matrix.vad_models)
        * len(bench_cfg.matrix.pipeline_modes)
        * len(bench_cfg.matrix.hpf_enabled)
        * len(bench_cfg.matrix.param_grid)
    )
    print(f"- benchmark.yaml: 预计矩阵组合数 = {total_combos}")
    return 0


def _cmd_realtime(args: argparse.Namespace) -> int:
    app_cfg, registry = load_app_config(
        args.app,
        models_registry_override=args.models,
        check_files_exist=False,
    )

    runtime = app_cfg.runtime
    if args.kws_id:
        runtime = replace(runtime, kws_model_id=args.kws_id)
    if args.vad_id:
        runtime = replace(runtime, vad_model_id=args.vad_id)
    if args.mode:
        runtime = replace(runtime, pipeline_mode=args.mode)

    hpf = app_cfg.audio.hpf
    if args.hpf is not None:
        hpf = replace(hpf, enabled=(args.hpf == "on"))

    device = app_cfg.audio.device if args.device is None else args.device
    audio_cfg = replace(app_cfg.audio, device=device, hpf=hpf)
    app_cfg = replace(app_cfg, runtime=runtime, audio=audio_cfg)
    validate_app_config(app_cfg, registry, check_files_exist=True)

    kws_cfg = registry.kws_models[app_cfg.runtime.kws_model_id]
    vad_cfg = registry.vad_models[app_cfg.runtime.vad_model_id]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    combo_id = (
        f"{kws_cfg.model_id}__{vad_cfg.model_id}__{app_cfg.runtime.pipeline_mode}"
    )
    kw_out = Path(app_cfg.observability.log_dir) / run_id / "compiled_keywords.txt"
    compiled_kw = KeywordCompiler.compile(
        app_cfg.keywords,
        tokens_path=kws_cfg.tokens,
        tokens_type=kws_cfg.tokens_type,
        model_id=kws_cfg.model_id,
        lexicon_path=kws_cfg.lexicon,
        output_path=kw_out,
    )

    vad_backend = SherpaVadBackend(
        vad_cfg,
        vad_params=app_cfg.vad_params,
        sample_rate=app_cfg.audio.target_sample_rate,
    )
    kws_backend = SherpaKwsBackend(
        kws_cfg,
        keywords_file=kw_out,
        sample_rate=app_cfg.audio.target_sample_rate,
    )

    vad_adapter = VadAdapter(vad_backend, window_size=vad_cfg.window_size)
    kws_adapter = KwsAdapter(
        kws_backend,
        compiled_keywords=compiled_kw,
        sample_rate=app_cfg.audio.target_sample_rate,
    )
    preprocessor = AudioPreprocessor(
        target_sample_rate=app_cfg.audio.target_sample_rate,
        hpf_enabled=app_cfg.audio.hpf.enabled,
        hpf_cutoff_hz=app_cfg.audio.hpf.cutoff_hz,
        hpf_order=app_cfg.audio.hpf.order,
    )
    state_machine = VoiceStateMachine(app_cfg.state_machine)
    recorder = (
        AudioEvidenceRecorder(
            clips_dir=app_cfg.observability.clips_dir,
            run_id=run_id,
            combo_id=combo_id,
            sample_rate=app_cfg.audio.target_sample_rate,
            pre_seconds=app_cfg.observability.clip_pre_seconds,
            post_seconds=app_cfg.observability.clip_post_seconds,
            enabled=app_cfg.observability.save_evidence_clips,
        )
        if app_cfg.observability.save_evidence_clips
        else None
    )
    event_logger = EventLogger(app_cfg.observability.log_dir, run_id=run_id)
    display = RealtimeConsoleDisplay(
        kws_id=kws_cfg.model_id,
        vad_id=vad_cfg.model_id,
        mode=app_cfg.runtime.pipeline_mode,
        hpf_enabled=app_cfg.audio.hpf.enabled,
    )

    def _on_event(ev: StateEvent, clip_path: Optional[str]) -> None:
        event_logger.log_event(
            run_id=run_id,
            combo_id=combo_id,
            source_type="realtime",
            sample_id="realtime",
            wav_path="",
            event=ev,
            evidence_clip_path=clip_path,
        )
        display.push_event(ev)
        if app_cfg.state_machine.play_beep and ev.event_type in (
            "WAKE_DETECTED",
            "EXIT_DETECTED",
        ):
            play_state_beep(to_active=(ev.event_type == "WAKE_DETECTED"))

    engine = StreamingEngine(
        preprocessor=preprocessor,
        vad=vad_adapter,
        kws=kws_adapter,
        state_machine=state_machine,
        pipeline_mode=app_cfg.runtime.pipeline_mode,
        pre_roll_ms=app_cfg.runtime.pre_roll_ms,
        sample_rate=app_cfg.audio.target_sample_rate,
        evidence_recorder=recorder,
        collect_asr_segments=app_cfg.state_machine.save_asr_segments,
        on_event=_on_event,
    )

    mic = MicAudioSource(
        device=app_cfg.audio.device,
        frame_duration_ms=app_cfg.audio.frame_duration_ms,
        preferred_sample_rate=app_cfg.audio.target_sample_rate,
    )
    display.print_banner()
    asr_dir = Path(app_cfg.observability.log_dir) / run_id / "asr_segments"
    seg_counter = 0

    try:
        for frame in mic:
            _, segs = engine.process_frame(frame, sample_id="realtime")
            if app_cfg.state_machine.save_asr_segments:
                for seg in segs:
                    seg_counter += 1
                    write_wav_int16(
                        asr_dir / f"seg_{seg_counter:04d}.wav",
                        seg,
                        sample_rate=app_cfg.audio.target_sample_rate,
                    )
            display.update_meter(
                state=state_machine.state,
                is_speech=engine.last_is_speech,
                rms=engine.last_rms,
            )
    except KeyboardInterrupt:
        print("\n[已停止实时拾音]")
    finally:
        mic.close()
        if recorder is not None:
            recorder.flush_all()
        event_logger.close()
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    bench_cfg, app_cfg, registry = load_benchmark_config(
        args.benchmark,
        models_registry_override=args.models,
        check_files_exist=True,
    )
    runner = BenchmarkRunner(bench_cfg, app_cfg, registry)
    run_id, metrics_list = runner.run(
        output_dir_override=args.output_dir,
        workers_override=args.workers,
    )
    out_dir = args.output_dir or bench_cfg.execution.output_dir
    csv_path, md_path = write_benchmark_reports(
        output_dir=out_dir,
        run_id=run_id,
        metrics_list=metrics_list,
        kpi_targets=bench_cfg.kpi_targets,
        save_missed_positive_list=bench_cfg.execution.save_missed_positive_list,
    )
    print(f"[矩阵评测完成] Run ID: {run_id}")
    print(f"- Summary CSV: {csv_path}")
    print(f"- Report MD  : {md_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-cmd",
        description="Sherpa-onnx KWS & VAD POC CLI (Windows & RK3588)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("list-devices", help="枚举可用音频输入设备")
    p_dev.set_defaults(func=_cmd_list_devices)

    p_val = sub.add_parser("validate-config", help="校验配置文件与模型参数合法性")
    p_val.add_argument("--app", default="configs/app.yaml", help="app.yaml 路径")
    p_val.add_argument("--models", default="configs/models.yaml", help="models.yaml 路径")
    p_val.add_argument("--benchmark", default="configs/benchmark.yaml", help="benchmark.yaml 路径")
    p_val.add_argument(
        "--check-files",
        action="store_true",
        help="同时检查模型权重文件、tokens.txt 词表及 manifest CSV 是否存在",
    )
    p_val.set_defaults(func=_cmd_validate_config)

    p_rt = sub.add_parser("realtime", help="启动 USB 麦克风实时唤醒与退下测试")
    p_rt.add_argument("--app", default="configs/app.yaml", help="app.yaml 路径")
    p_rt.add_argument("--models", default=None, help="覆盖 models.yaml 路径")
    p_rt.add_argument("--kws-id", default=None, help="覆盖 KWS 模型 ID")
    p_rt.add_argument("--vad-id", default=None, help="覆盖 VAD 模型 ID")
    p_rt.add_argument(
        "--mode",
        choices=["parallel", "vad_gated"],
        default=None,
        help="覆盖流水线模式",
    )
    p_rt.add_argument("--device", default=None, help="覆盖音频输入设备索引或名称关键字")
    p_rt.add_argument(
        "--hpf",
        choices=["on", "off"],
        default=None,
        help="覆盖高通滤波开关",
    )
    p_rt.set_defaults(func=_cmd_realtime)

    p_bm = sub.add_parser("benchmark", help="运行多模型矩阵离线批测并生成对比报告")
    p_bm.add_argument("--benchmark", default="configs/benchmark.yaml", help="benchmark.yaml 路径")
    p_bm.add_argument("--models", default=None, help="覆盖 models.yaml 路径")
    p_bm.add_argument("--workers", type=int, default=None, help="覆盖并发 Worker 进程数")
    p_bm.add_argument("--output-dir", default=None, help="覆盖评测报告输出目录")
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
