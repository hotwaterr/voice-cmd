"""YAML configuration loading and project-relative path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from voice_cmd.config.schema import (
    AppConfig,
    AudioConfig,
    BenchmarkConfig,
    ConfigValidationError,
    DatasetConfig,
    ExecutionConfig,
    HpfConfig,
    KeywordEntryConfig,
    KeywordsConfig,
    KpiTargetsConfig,
    KwsModelConfig,
    MatrixConfig,
    ModelsRegistryConfig,
    ObservabilityConfig,
    ParamPresetConfig,
    RuntimeConfig,
    StateMachineConfig,
    VadModelConfig,
    VadParamsConfig,
    validate_app_config,
    validate_benchmark_config,
    validate_models_registry,
)


def resolve_project_root(config_path: UnionPath) -> Path:
    """Resolve repository root from a config path (supports configs/*.yaml or root files)."""
    p = Path(config_path).resolve()
    if p.parent.name == "configs":
        return p.parent.parent
    return p.parent


UnionPath = str | Path


def _resolve_path(raw: Optional[str], base_dir: Path) -> Optional[str]:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def _load_yaml(path: UnionPath) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigValidationError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigValidationError(f"配置文件格式无效（根节点必须为映射）: {p}")
    return data


def load_models_registry(
    path: UnionPath,
    base_dir: Optional[Path] = None,
    check_files_exist: bool = False,
) -> ModelsRegistryConfig:
    """Load and validate ``configs/models.yaml``."""
    cfg_path = Path(path).resolve()
    root = base_dir or resolve_project_root(cfg_path)
    raw = _load_yaml(cfg_path)

    vad_models: dict[str, VadModelConfig] = {}
    for model_id, item in (raw.get("vad_models") or {}).items():
        vad_models[model_id] = VadModelConfig(
            model_id=model_id,
            engine=item["engine"],
            model_path=_resolve_path(item["model_path"], root) or "",
            window_size=int(item.get("window_size", 512)),
            default_threshold=float(item.get("default_threshold", 0.5)),
            default_min_speech_duration=float(
                item.get("default_min_speech_duration", 0.25)
            ),
            default_min_silence_duration=float(
                item.get("default_min_silence_duration", 0.25)
            ),
            default_max_speech_duration=float(
                item.get("default_max_speech_duration", 15.0)
            ),
            num_threads=int(item.get("num_threads", 1)),
            license=str(item.get("license", "")),
            commercial_status=item.get("commercial_status", "legal_review_required"),
            license_notes=str(item.get("license_notes", "")),
        )

    kws_models: dict[str, KwsModelConfig] = {}
    for model_id, item in (raw.get("kws_models") or {}).items():
        kws_models[model_id] = KwsModelConfig(
            model_id=model_id,
            precision=str(item.get("precision", "fp32")),
            encoder=_resolve_path(item["encoder"], root) or "",
            decoder=_resolve_path(item["decoder"], root) or "",
            joiner=_resolve_path(item["joiner"], root) or "",
            tokens=_resolve_path(item["tokens"], root) or "",
            tokens_type=item.get("tokens_type", "ppinyin"),
            lexicon=_resolve_path(item.get("lexicon"), root),
            num_threads=int(item.get("num_threads", 1)),
            license=str(item.get("license", "")),
            commercial_status=item.get("commercial_status", "legal_review_required"),
            license_notes=str(item.get("license_notes", "")),
        )

    registry = ModelsRegistryConfig(
        version=int(raw.get("version", 1)),
        vad_models=vad_models,
        kws_models=kws_models,
    )
    validate_models_registry(registry, check_files_exist=check_files_exist)
    return registry


def _parse_keyword_list(items: list[dict[str, Any]]) -> list[KeywordEntryConfig]:
    result: list[KeywordEntryConfig] = []
    for item in items:
        result.append(
            KeywordEntryConfig(
                text=str(item["text"]),
                boosting_score=float(item.get("boosting_score", 1.5)),
                trigger_threshold=float(item.get("trigger_threshold", 0.25)),
                tokens_override=item.get("tokens_override"),
            )
        )
    return result


def load_app_config(
    path: UnionPath,
    models_registry_override: Optional[UnionPath] = None,
    base_dir: Optional[Path] = None,
    check_files_exist: bool = False,
) -> tuple[AppConfig, ModelsRegistryConfig]:
    """Load and validate ``configs/app.yaml`` along with its model registry."""
    cfg_path = Path(path).resolve()
    root = base_dir or resolve_project_root(cfg_path)
    raw = _load_yaml(cfg_path)

    reg_path_str = (
        str(Path(models_registry_override).resolve())
        if models_registry_override is not None
        else (_resolve_path(raw.get("models_registry", "configs/models.yaml"), root) or "")
    )
    registry = load_models_registry(
        reg_path_str,
        base_dir=root,
        check_files_exist=False,
    )

    rt_raw = raw.get("runtime") or {}
    runtime = RuntimeConfig(
        kws_model_id=str(rt_raw["kws_model_id"]),
        vad_model_id=str(rt_raw["vad_model_id"]),
        pipeline_mode=rt_raw.get("pipeline_mode", "parallel"),
        pre_roll_ms=int(rt_raw.get("pre_roll_ms", 400)),
    )

    audio_raw = raw.get("audio") or {}
    hpf_raw = audio_raw.get("hpf") or {}
    audio = AudioConfig(
        device=audio_raw.get("device"),
        target_sample_rate=int(audio_raw.get("target_sample_rate", 16000)),
        frame_duration_ms=int(audio_raw.get("frame_duration_ms", 100)),
        hpf=HpfConfig(
            enabled=bool(hpf_raw.get("enabled", True)),
            cutoff_hz=float(hpf_raw.get("cutoff_hz", 90.0)),
            order=int(hpf_raw.get("order", 2)),
        ),
    )

    vp_raw = raw.get("vad_params") or {}
    vad_params = VadParamsConfig(
        threshold=float(vp_raw.get("threshold", 0.5)),
        min_speech_duration=float(vp_raw.get("min_speech_duration", 0.25)),
        min_silence_duration=float(vp_raw.get("min_silence_duration", 0.30)),
        max_speech_duration=float(vp_raw.get("max_speech_duration", 15.0)),
    )

    kw_raw = raw.get("keywords") or {}
    keywords = KeywordsConfig(
        wake=_parse_keyword_list(kw_raw.get("wake") or []),
        exit=_parse_keyword_list(kw_raw.get("exit") or []),
    )

    sm_raw = raw.get("state_machine") or {}
    state_machine = StateMachineConfig(
        cooldown_ms=int(sm_raw.get("cooldown_ms", 1200)),
        silence_timeout_s=float(sm_raw.get("silence_timeout_s", 0.0)),
        active_wake_policy=sm_raw.get("active_wake_policy", "refresh_timer"),
        save_asr_segments=bool(sm_raw.get("save_asr_segments", False)),
        play_beep=bool(sm_raw.get("play_beep", True)),
    )

    obs_raw = raw.get("observability") or {}
    observability = ObservabilityConfig(
        log_dir=_resolve_path(obs_raw.get("log_dir", "outputs/logs"), root) or "",
        clips_dir=_resolve_path(obs_raw.get("clips_dir", "outputs/clips"), root) or "",
        save_evidence_clips=bool(obs_raw.get("save_evidence_clips", True)),
        clip_pre_seconds=float(obs_raw.get("clip_pre_seconds", 2.0)),
        clip_post_seconds=float(obs_raw.get("clip_post_seconds", 1.0)),
    )

    app_cfg = AppConfig(
        version=int(raw.get("version", 1)),
        models_registry_path=reg_path_str,
        runtime=runtime,
        audio=audio,
        vad_params=vad_params,
        keywords=keywords,
        state_machine=state_machine,
        observability=observability,
    )
    validate_app_config(app_cfg, registry, check_files_exist=check_files_exist)
    return app_cfg, registry


def load_benchmark_config(
    path: UnionPath,
    models_registry_override: Optional[UnionPath] = None,
    base_dir: Optional[Path] = None,
    check_files_exist: bool = False,
) -> tuple[BenchmarkConfig, AppConfig, ModelsRegistryConfig]:
    """Load and validate ``configs/benchmark.yaml`` along with base app & models registry."""
    cfg_path = Path(path).resolve()
    root = base_dir or resolve_project_root(cfg_path)
    raw = _load_yaml(cfg_path)

    reg_path_str = (
        str(Path(models_registry_override).resolve())
        if models_registry_override is not None
        else (_resolve_path(raw.get("models_registry", "configs/models.yaml"), root) or "")
    )
    base_app_path_str = (
        _resolve_path(raw.get("base_app_config", "configs/app.yaml"), root) or ""
    )

    app_cfg, registry = load_app_config(
        base_app_path_str,
        models_registry_override=reg_path_str,
        base_dir=root,
        check_files_exist=False,
    )

    ds_raw = raw.get("datasets") or {}
    datasets = DatasetConfig(
        positive_manifest=_resolve_path(ds_raw["positive_manifest"], root) or "",
        negative_manifest=_resolve_path(ds_raw["negative_manifest"], root) or "",
        match_tolerance_s=float(ds_raw.get("match_tolerance_s", 1.5)),
    )

    ex_raw = raw.get("execution") or {}
    execution = ExecutionConfig(
        num_workers=int(ex_raw.get("num_workers", 4)),
        num_threads_per_worker=int(ex_raw.get("num_threads_per_worker", 1)),
        output_dir=_resolve_path(ex_raw.get("output_dir", "outputs/reports"), root) or "",
        save_false_alarm_clips=bool(ex_raw.get("save_false_alarm_clips", True)),
        save_missed_positive_list=bool(ex_raw.get("save_missed_positive_list", True)),
    )

    mx_raw = raw.get("matrix") or {}
    param_grid = [
        ParamPresetConfig(
            name=str(p["name"]),
            wake_boosting_score=float(p.get("wake_boosting_score", 1.5)),
            wake_trigger_threshold=float(p.get("wake_trigger_threshold", 0.30)),
            exit_boosting_score=float(p.get("exit_boosting_score", 1.8)),
            exit_trigger_threshold=float(p.get("exit_trigger_threshold", 0.22)),
            vad_threshold=float(p.get("vad_threshold", 0.50)),
        )
        for p in (mx_raw.get("param_grid") or [])
    ]
    matrix = MatrixConfig(
        kws_models=list(mx_raw.get("kws_models") or []),
        vad_models=list(mx_raw.get("vad_models") or []),
        pipeline_modes=list(mx_raw.get("pipeline_modes") or []),
        hpf_enabled=[bool(v) for v in (mx_raw.get("hpf_enabled") or [])],
        param_grid=param_grid,
    )

    kpi_raw = raw.get("kpi_targets") or {}
    kpi_targets = KpiTargetsConfig(
        min_quiet_wake_tpr=float(kpi_raw.get("min_quiet_wake_tpr", 0.95)),
        min_noisy_wake_tpr=float(kpi_raw.get("min_noisy_wake_tpr", 0.90)),
        min_isolated_exit_recall=float(kpi_raw.get("min_isolated_exit_recall", 0.95)),
        min_embedded_exit_recall=float(kpi_raw.get("min_embedded_exit_recall", 0.90)),
        max_fa_per_72h=float(kpi_raw.get("max_fa_per_72h", 1.0)),
        max_latency_ms=float(kpi_raw.get("max_latency_ms", 500.0)),
        max_rtf=float(kpi_raw.get("max_rtf", 0.30)),
        max_rss_mb=float(kpi_raw.get("max_rss_mb", 300.0)),
    )

    bench_cfg = BenchmarkConfig(
        version=int(raw.get("version", 1)),
        models_registry_path=reg_path_str,
        base_app_config_path=base_app_path_str,
        datasets=datasets,
        execution=execution,
        matrix=matrix,
        kpi_targets=kpi_targets,
    )
    validate_benchmark_config(bench_cfg, registry, check_files_exist=check_files_exist)
    return bench_cfg, app_cfg, registry
