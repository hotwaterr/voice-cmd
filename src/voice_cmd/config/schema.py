"""Strongly-typed configuration schema and startup validation rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

CommercialStatus = Literal[
    "commercial_approved",
    "legal_review_required",
    "baseline_only",
]
VadEngineType = Literal["silero_vad", "ten_vad"]
PipelineMode = Literal["parallel", "vad_gated"]
TokensType = Literal["ppinyin", "fpinyin", "cjkchar", "phone+ppinyin", "raw_tokens"]
ActiveWakePolicy = Literal["ignore", "refresh_timer"]

VALID_COMMERCIAL_STATUSES = frozenset(
    {"commercial_approved", "legal_review_required", "baseline_only"}
)
VALID_VAD_ENGINES = frozenset({"silero_vad", "ten_vad"})
VALID_PIPELINE_MODES = frozenset({"parallel", "vad_gated"})
VALID_TOKENS_TYPES = frozenset(
    {"ppinyin", "fpinyin", "cjkchar", "phone+ppinyin", "raw_tokens"}
)
VALID_ACTIVE_WAKE_POLICIES = frozenset({"ignore", "refresh_timer"})
VALID_PRECISIONS = frozenset({"fp32", "int8"})


class ConfigValidationError(ValueError):
    """Raised when configuration fields or referenced paths fail validation."""


def _require_file(path_str: str, label: str, errors: list[str]) -> None:
    if not path_str:
        errors.append(f"{label} 不能为空")
        return
    if not Path(path_str).is_file():
        errors.append(f"{label} 文件不存在: {path_str}")


@dataclass(slots=True)
class VadModelConfig:
    """Registered VAD model specification."""

    model_id: str
    engine: VadEngineType
    model_path: str
    window_size: int = 512
    default_threshold: float = 0.50
    default_min_speech_duration: float = 0.25
    default_min_silence_duration: float = 0.25
    default_max_speech_duration: float = 15.0
    num_threads: int = 1
    license: str = ""
    commercial_status: CommercialStatus = "legal_review_required"
    license_notes: str = ""


@dataclass(slots=True)
class KwsModelConfig:
    """Registered KWS Zipformer-Transducer model specification."""

    model_id: str
    precision: str
    encoder: str
    decoder: str
    joiner: str
    tokens: str
    tokens_type: TokensType = "ppinyin"
    lexicon: Optional[str] = None
    num_threads: int = 1
    license: str = ""
    commercial_status: CommercialStatus = "legal_review_required"
    license_notes: str = ""


@dataclass(slots=True)
class ModelsRegistryConfig:
    """Collection of registered VAD and KWS models."""

    version: int = 1
    vad_models: dict[str, VadModelConfig] = field(default_factory=dict)
    kws_models: dict[str, KwsModelConfig] = field(default_factory=dict)


@dataclass(slots=True)
class HpfConfig:
    """High-pass filter settings for suppressing cabin low-frequency noise."""

    enabled: bool = True
    cutoff_hz: float = 90.0
    order: int = 2


@dataclass(slots=True)
class AudioConfig:
    """Audio capture and normalization settings."""

    device: Optional[Union[int, str]] = None
    target_sample_rate: int = 16000
    frame_duration_ms: int = 100
    hpf: HpfConfig = field(default_factory=HpfConfig)


@dataclass(slots=True)
class VadParamsConfig:
    """Runtime VAD thresholds and segmentation timing."""

    threshold: float = 0.50
    min_speech_duration: float = 0.25
    min_silence_duration: float = 0.30
    max_speech_duration: float = 15.0


@dataclass(slots=True)
class KeywordEntryConfig:
    """Single wake or exit keyword configuration with independent scoring."""

    text: str
    boosting_score: float = 1.50
    trigger_threshold: float = 0.25
    tokens_override: Optional[str] = None


@dataclass(slots=True)
class KeywordsConfig:
    """Wake and exit keyword groups."""

    wake: list[KeywordEntryConfig] = field(default_factory=list)
    exit: list[KeywordEntryConfig] = field(default_factory=list)


@dataclass(slots=True)
class StateMachineConfig:
    """Dual-state voice state machine configuration."""

    cooldown_ms: int = 1200
    silence_timeout_s: float = 0.0
    active_wake_policy: ActiveWakePolicy = "refresh_timer"
    save_asr_segments: bool = False
    play_beep: bool = True


@dataclass(slots=True)
class ObservabilityConfig:
    """Logging and evidence clip retention settings."""

    log_dir: str = "outputs/logs"
    clips_dir: str = "outputs/clips"
    save_evidence_clips: bool = True
    clip_pre_seconds: float = 2.0
    clip_post_seconds: float = 1.0


@dataclass(slots=True)
class RuntimeConfig:
    """Selected model pair and streaming pipeline mode."""

    kws_model_id: str
    vad_model_id: str
    pipeline_mode: PipelineMode = "parallel"
    pre_roll_ms: int = 400


@dataclass(slots=True)
class AppConfig:
    """Top-level runtime / realtime configuration."""

    version: int
    models_registry_path: str
    runtime: RuntimeConfig
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad_params: VadParamsConfig = field(default_factory=VadParamsConfig)
    keywords: KeywordsConfig = field(default_factory=KeywordsConfig)
    state_machine: StateMachineConfig = field(default_factory=StateMachineConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)


@dataclass(slots=True)
class DatasetConfig:
    """Offline benchmark manifest paths and matching window."""

    positive_manifest: str
    negative_manifest: str
    match_tolerance_s: float = 1.5


@dataclass(slots=True)
class ExecutionConfig:
    """Parallel execution and artifact settings for benchmark runs."""

    num_workers: int = 4
    num_threads_per_worker: int = 1
    output_dir: str = "outputs/reports"
    save_false_alarm_clips: bool = True
    save_missed_positive_list: bool = True


@dataclass(slots=True)
class ParamPresetConfig:
    """One hyperparameter point in the benchmark sweep grid."""

    name: str
    wake_boosting_score: float = 1.50
    wake_trigger_threshold: float = 0.30
    exit_boosting_score: float = 1.80
    exit_trigger_threshold: float = 0.22
    vad_threshold: float = 0.50


@dataclass(slots=True)
class MatrixConfig:
    """Cartesian matrix axes for multi-model evaluation."""

    kws_models: list[str] = field(default_factory=list)
    vad_models: list[str] = field(default_factory=list)
    pipeline_modes: list[PipelineMode] = field(default_factory=list)
    hpf_enabled: list[bool] = field(default_factory=list)
    param_grid: list[ParamPresetConfig] = field(default_factory=list)


@dataclass(slots=True)
class KpiTargetsConfig:
    """Acceptance thresholds defined in POC_PRD.md."""

    min_quiet_wake_tpr: float = 0.95
    min_noisy_wake_tpr: float = 0.90
    min_isolated_exit_recall: float = 0.95
    min_embedded_exit_recall: float = 0.90
    max_fa_per_72h: float = 1.0
    max_latency_ms: float = 500.0
    max_rtf: float = 0.30
    max_rss_mb: float = 300.0


@dataclass(slots=True)
class BenchmarkConfig:
    """Top-level matrix benchmark configuration."""

    version: int
    models_registry_path: str
    base_app_config_path: str
    datasets: DatasetConfig
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    matrix: MatrixConfig = field(default_factory=MatrixConfig)
    kpi_targets: KpiTargetsConfig = field(default_factory=KpiTargetsConfig)


def validate_models_registry(
    registry: ModelsRegistryConfig,
    check_files_exist: bool = False,
) -> None:
    """Validate all VAD and KWS entries in the model registry."""
    errors: list[str] = []

    if not registry.vad_models:
        errors.append("models.yaml 至少需要配置一个 vad_models 条目")
    if not registry.kws_models:
        errors.append("models.yaml 至少需要配置一个 kws_models 条目")

    for model_id, vad in registry.vad_models.items():
        if vad.engine not in VALID_VAD_ENGINES:
            errors.append(f"vad_models.{model_id}.engine 非法: {vad.engine!r}")
        if vad.commercial_status not in VALID_COMMERCIAL_STATUSES:
            errors.append(
                f"vad_models.{model_id}.commercial_status 非法: {vad.commercial_status!r}"
            )
        if vad.engine == "silero_vad" and vad.window_size not in (512, 1024, 1536):
            errors.append(
                f"vad_models.{model_id}.window_size={vad.window_size} 对于 16kHz Silero VAD 非法（建议 512）"
            )
        if vad.engine == "ten_vad" and vad.window_size <= 0:
            errors.append(f"vad_models.{model_id}.window_size 必须 > 0")
        if vad.num_threads <= 0:
            errors.append(f"vad_models.{model_id}.num_threads 必须 > 0")
        if not (0.0 < vad.default_threshold <= 1.0):
            errors.append(
                f"vad_models.{model_id}.default_threshold 必须在 (0, 1] 内"
            )
        if check_files_exist:
            _require_file(vad.model_path, f"vad_models.{model_id}.model_path", errors)

    for model_id, kws in registry.kws_models.items():
        if kws.precision not in VALID_PRECISIONS:
            errors.append(f"kws_models.{model_id}.precision 非法: {kws.precision!r}")
        if kws.tokens_type not in VALID_TOKENS_TYPES:
            errors.append(
                f"kws_models.{model_id}.tokens_type 非法: {kws.tokens_type!r}"
            )
        if kws.commercial_status not in VALID_COMMERCIAL_STATUSES:
            errors.append(
                f"kws_models.{model_id}.commercial_status 非法: {kws.commercial_status!r}"
            )
        if kws.num_threads <= 0:
            errors.append(f"kws_models.{model_id}.num_threads 必须 > 0")
        if check_files_exist:
            _require_file(kws.encoder, f"kws_models.{model_id}.encoder", errors)
            _require_file(kws.decoder, f"kws_models.{model_id}.decoder", errors)
            _require_file(kws.joiner, f"kws_models.{model_id}.joiner", errors)
            _require_file(kws.tokens, f"kws_models.{model_id}.tokens", errors)
            if kws.lexicon:
                _require_file(kws.lexicon, f"kws_models.{model_id}.lexicon", errors)

    if errors:
        raise ConfigValidationError("\n".join(errors))


def _validate_keyword_entries(
    entries: list[KeywordEntryConfig],
    group_name: str,
    errors: list[str],
) -> None:
    if not entries:
        errors.append(f"keywords.{group_name} 至少需要包含一个关键词")
        return
    for idx, entry in enumerate(entries):
        if not entry.text.strip():
            errors.append(f"keywords.{group_name}[{idx}].text 不能为空")
        if entry.boosting_score <= 0.0:
            errors.append(
                f"keywords.{group_name}[{idx}].boosting_score 必须 > 0"
            )
        if not (0.0 < entry.trigger_threshold <= 1.0):
            errors.append(
                f"keywords.{group_name}[{idx}].trigger_threshold 必须在 (0.0, 1.0] 内"
            )


def validate_app_config(
    app_cfg: AppConfig,
    registry: ModelsRegistryConfig,
    check_files_exist: bool = False,
) -> None:
    """Validate runtime configuration against model registry and schema limits."""
    errors: list[str] = []

    if app_cfg.runtime.kws_model_id not in registry.kws_models:
        errors.append(
            f"runtime.kws_model_id={app_cfg.runtime.kws_model_id!r} 未在 models.yaml 中注册"
        )
    if app_cfg.runtime.vad_model_id not in registry.vad_models:
        errors.append(
            f"runtime.vad_model_id={app_cfg.runtime.vad_model_id!r} 未在 models.yaml 中注册"
        )
    if app_cfg.runtime.pipeline_mode not in VALID_PIPELINE_MODES:
        errors.append(
            f"runtime.pipeline_mode 非法: {app_cfg.runtime.pipeline_mode!r}"
        )
    if not (100 <= app_cfg.runtime.pre_roll_ms <= 2000):
        errors.append("runtime.pre_roll_ms 必须在 [100, 2000] ms 范围内")

    if app_cfg.audio.target_sample_rate != 16000:
        errors.append("audio.target_sample_rate 当前 POC 固定支持 16000 Hz")
    if not (10 <= app_cfg.audio.frame_duration_ms <= 500):
        errors.append("audio.frame_duration_ms 必须在 [10, 500] ms 范围内")
    if not (20.0 <= app_cfg.audio.hpf.cutoff_hz <= 500.0):
        errors.append("audio.hpf.cutoff_hz 必须在 [20.0, 500.0] Hz 范围内")
    if app_cfg.audio.hpf.order not in (1, 2, 4):
        errors.append("audio.hpf.order 必须为 1, 2 或 4")

    if not (0.0 < app_cfg.vad_params.threshold <= 1.0):
        errors.append("vad_params.threshold 必须在 (0.0, 1.0] 内")
    if app_cfg.vad_params.min_speech_duration < 0.0:
        errors.append("vad_params.min_speech_duration 不能为负数")
    if app_cfg.vad_params.min_silence_duration < 0.0:
        errors.append("vad_params.min_silence_duration 不能为负数")
    if app_cfg.vad_params.max_speech_duration <= 0.0:
        errors.append("vad_params.max_speech_duration 必须 > 0")

    _validate_keyword_entries(app_cfg.keywords.wake, "wake", errors)
    _validate_keyword_entries(app_cfg.keywords.exit, "exit", errors)

    if app_cfg.state_machine.cooldown_ms < 0:
        errors.append("state_machine.cooldown_ms 不能为负数")
    if app_cfg.state_machine.silence_timeout_s < 0:
        errors.append("state_machine.silence_timeout_s 不能为负数")
    if app_cfg.state_machine.active_wake_policy not in VALID_ACTIVE_WAKE_POLICIES:
        errors.append(
            f"state_machine.active_wake_policy 非法: {app_cfg.state_machine.active_wake_policy!r}"
        )

    if app_cfg.observability.clip_pre_seconds < 0 or app_cfg.observability.clip_post_seconds < 0:
        errors.append("observability.clip_pre_seconds / clip_post_seconds 不能为负数")

    if check_files_exist:
        kws = registry.kws_models.get(app_cfg.runtime.kws_model_id)
        vad = registry.vad_models.get(app_cfg.runtime.vad_model_id)
        if kws is not None:
            _require_file(kws.encoder, f"kws_models.{kws.model_id}.encoder", errors)
            _require_file(kws.decoder, f"kws_models.{kws.model_id}.decoder", errors)
            _require_file(kws.joiner, f"kws_models.{kws.model_id}.joiner", errors)
            _require_file(kws.tokens, f"kws_models.{kws.model_id}.tokens", errors)
        if vad is not None:
            _require_file(vad.model_path, f"vad_models.{vad.model_id}.model_path", errors)

    if errors:
        raise ConfigValidationError("\n".join(errors))


def validate_benchmark_config(
    bench_cfg: BenchmarkConfig,
    registry: ModelsRegistryConfig,
    check_files_exist: bool = False,
) -> None:
    """Validate matrix benchmark specification against model registry."""
    errors: list[str] = []

    if bench_cfg.execution.num_workers <= 0:
        errors.append("execution.num_workers 必须 > 0")
    if bench_cfg.execution.num_threads_per_worker <= 0:
        errors.append("execution.num_threads_per_worker 必须 > 0")
    if bench_cfg.datasets.match_tolerance_s < 0:
        errors.append("datasets.match_tolerance_s 不能为负数")

    if not bench_cfg.matrix.kws_models:
        errors.append("matrix.kws_models 不能为空")
    for kws_id in bench_cfg.matrix.kws_models:
        if kws_id not in registry.kws_models:
            errors.append(f"matrix.kws_models 中的 {kws_id!r} 未在 models.yaml 中注册")

    if not bench_cfg.matrix.vad_models:
        errors.append("matrix.vad_models 不能为空")
    for vad_id in bench_cfg.matrix.vad_models:
        if vad_id not in registry.vad_models:
            errors.append(f"matrix.vad_models 中的 {vad_id!r} 未在 models.yaml 中注册")

    if not bench_cfg.matrix.pipeline_modes:
        errors.append("matrix.pipeline_modes 不能为空")
    for mode in bench_cfg.matrix.pipeline_modes:
        if mode not in VALID_PIPELINE_MODES:
            errors.append(f"matrix.pipeline_modes 包含非法模式: {mode!r}")

    if not bench_cfg.matrix.hpf_enabled:
        errors.append("matrix.hpf_enabled 不能为空")

    if not bench_cfg.matrix.param_grid:
        errors.append("matrix.param_grid 不能为空")
    for idx, preset in enumerate(bench_cfg.matrix.param_grid):
        if not preset.name.strip():
            errors.append(f"matrix.param_grid[{idx}].name 不能为空")
        if preset.wake_boosting_score <= 0 or preset.exit_boosting_score <= 0:
            errors.append(f"matrix.param_grid[{idx}] boosting_score 必须 > 0")
        for field_name, val in (
            ("wake_trigger_threshold", preset.wake_trigger_threshold),
            ("exit_trigger_threshold", preset.exit_trigger_threshold),
            ("vad_threshold", preset.vad_threshold),
        ):
            if not (0.0 < val <= 1.0):
                errors.append(
                    f"matrix.param_grid[{idx}].{field_name} 必须在 (0.0, 1.0] 内"
                )

    if check_files_exist:
        _require_file(
            bench_cfg.datasets.positive_manifest,
            "datasets.positive_manifest",
            errors,
        )
        _require_file(
            bench_cfg.datasets.negative_manifest,
            "datasets.negative_manifest",
            errors,
        )
        for kws_id in bench_cfg.matrix.kws_models:
            kws = registry.kws_models.get(kws_id)
            if kws:
                _require_file(kws.encoder, f"kws_models.{kws_id}.encoder", errors)
                _require_file(kws.decoder, f"kws_models.{kws_id}.decoder", errors)
                _require_file(kws.joiner, f"kws_models.{kws_id}.joiner", errors)
                _require_file(kws.tokens, f"kws_models.{kws_id}.tokens", errors)
        for vad_id in bench_cfg.matrix.vad_models:
            vad = registry.vad_models.get(vad_id)
            if vad:
                _require_file(vad.model_path, f"vad_models.{vad_id}.model_path", errors)

    if errors:
        raise ConfigValidationError("\n".join(errors))
