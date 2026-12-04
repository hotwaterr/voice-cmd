"""Tests for configuration loading, schema validation, and CLI validate-config."""

from pathlib import Path

import pytest

from voice_cmd.cli import main as cli_main
from voice_cmd.config.loader import (
    load_app_config,
    load_benchmark_config,
    load_models_registry,
)
from voice_cmd.config.schema import ConfigValidationError, validate_app_config


def test_repo_configs_load_and_validate() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    registry = load_models_registry(repo_root / "configs" / "models.yaml")
    app_cfg, _ = load_app_config(repo_root / "configs" / "app.yaml")
    bench_cfg, _, _ = load_benchmark_config(repo_root / "configs" / "benchmark.yaml")

    assert "silero_vad_v5" in registry.vad_models
    assert "kws_zh_en_3m_int8" in registry.kws_models
    assert app_cfg.keywords.wake[0].text == "小智小智"
    assert app_cfg.keywords.exit[0].text == "退下退下"
    assert len(bench_cfg.matrix.param_grid) == 3


def test_invalid_threshold_and_unknown_model_rejected() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    app_cfg, registry = load_app_config(repo_root / "configs" / "app.yaml")

    app_cfg.runtime.kws_model_id = "non_existent_kws"
    with pytest.raises(ConfigValidationError):
        validate_app_config(app_cfg, registry)

    app_cfg, registry = load_app_config(repo_root / "configs" / "app.yaml")
    app_cfg.keywords.wake[0].trigger_threshold = 1.5
    with pytest.raises(ConfigValidationError):
        validate_app_config(app_cfg, registry)


def test_cli_validate_config_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    rc = cli_main(
        [
            "validate-config",
            "--app",
            str(repo_root / "configs" / "app.yaml"),
            "--models",
            str(repo_root / "configs" / "models.yaml"),
            "--benchmark",
            str(repo_root / "configs" / "benchmark.yaml"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "[配置校验通过]" in captured.out
