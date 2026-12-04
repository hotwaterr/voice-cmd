"""Tests for KeywordCompiler token compilation and OOV rejection."""

from pathlib import Path
import sys
import types

import pytest

from voice_cmd.config.schema import KeywordEntryConfig, KeywordsConfig
from voice_cmd.engines.keyword_compiler import KeywordCompiler, KeywordValidationError


def _write_tokens(path: Path, tokens: list[str]) -> Path:
    lines = [f"{tok} {idx}" for idx, tok in enumerate(tokens)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_compile_with_tokens_override_and_independent_thresholds(tmp_path: Path) -> None:
    tokens_path = _write_tokens(
        tmp_path / "tokens.txt",
        ["<eps>", "x", "iǎo", "zh", "ì", "t", "uì", "ià"],
    )
    kw_cfg = KeywordsConfig(
        wake=[
            KeywordEntryConfig(
                text="小智小智",
                boosting_score=1.5,
                trigger_threshold=0.35,
                tokens_override="x iǎo zh ì x iǎo zh ì",
            )
        ],
        exit=[
            KeywordEntryConfig(
                text="退下退下",
                boosting_score=1.8,
                trigger_threshold=0.20,
                tokens_override="t uì x ià t uì x ià",
            )
        ],
    )
    out_file = tmp_path / "keywords.txt"
    compiled = KeywordCompiler.compile(
        kw_cfg,
        tokens_path=tokens_path,
        tokens_type="ppinyin",
        model_id="test_model",
        output_path=out_file,
    )

    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert lines[0] == "x iǎo zh ì x iǎo zh ì :1.5 #0.35 @小智小智"
    assert lines[1] == "t uì x ià t uì x ià :1.8 #0.2 @退下退下"

    assert compiled.match_result("小智小智").role == "wake"  # type: ignore[union-attr]
    assert compiled.match_result("@退下退下").role == "exit"  # type: ignore[union-attr]


def test_compile_rejects_oov_tokens_immediately(tmp_path: Path) -> None:
    tokens_path = _write_tokens(tmp_path / "tokens.txt", ["<eps>", "x", "iǎo"])
    kw_cfg = KeywordsConfig(
        wake=[
            KeywordEntryConfig(
                text="小智小智",
                boosting_score=1.5,
                trigger_threshold=0.3,
                tokens_override="x iǎo zh ì",
            )
        ],
        exit=[
            KeywordEntryConfig(
                text="退下退下",
                boosting_score=1.8,
                trigger_threshold=0.2,
                tokens_override="x iǎo",
            )
        ],
    )
    with pytest.raises(KeywordValidationError) as exc_info:
        KeywordCompiler.compile(
            kw_cfg,
            tokens_path=tokens_path,
            tokens_type="ppinyin",
            model_id="kws_test",
        )
    assert "zh" in str(exc_info.value)


def test_compile_cjkchar_and_ppinyin_with_mocked_pypinyin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokens_path = _write_tokens(
        tmp_path / "tokens.txt",
        ["<eps>", "小", "智", "退", "下", "x", "iǎo", "zh", "ì", "t", "uì", "ià"],
    )
    kw_cfg = KeywordsConfig(
        wake=[KeywordEntryConfig(text="小智小智", boosting_score=1.5, trigger_threshold=0.3)],
        exit=[KeywordEntryConfig(text="退下退下", boosting_score=1.8, trigger_threshold=0.2)],
    )

    cjk = KeywordCompiler.compile(kw_cfg, tokens_path=tokens_path, tokens_type="cjkchar")
    assert cjk.by_label["小智小智"].tokens == ("小", "智", "小", "智")

    # Provide minimal pypinyin stub matching sherpa_onnx's expected API
    fake_pypinyin = types.ModuleType("pypinyin")
    fake_contrib = types.ModuleType("pypinyin.contrib")
    fake_tone = types.ModuleType("pypinyin.contrib.tone_convert")

    mapping = {"小": "xiǎo", "智": "zhì", "退": "tuì", "下": "xià"}
    split_map = {
        "xiǎo": ("x", "iǎo"),
        "zhì": ("zh", "ì"),
        "tuì": ("t", "uì"),
        "xià": ("x", "ià"),
    }
    fake_pypinyin.pinyin = lambda txt: [[mapping[c]] for c in txt]  # type: ignore[attr-defined]
    fake_tone.to_initials = lambda item, strict=False: split_map[item][0]  # type: ignore[attr-defined]
    fake_tone.to_finals_tone = lambda item, strict=False: split_map[item][1]  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "pypinyin", fake_pypinyin)
    monkeypatch.setitem(sys.modules, "pypinyin.contrib", fake_contrib)
    monkeypatch.setitem(sys.modules, "pypinyin.contrib.tone_convert", fake_tone)

    pp = KeywordCompiler.compile(kw_cfg, tokens_path=tokens_path, tokens_type="ppinyin")
    assert pp.by_label["小智小智"].tokens == ("x", "iǎo", "zh", "ì", "x", "iǎo", "zh", "ì")
    assert pp.by_label["退下退下"].tokens == ("t", "uì", "x", "ià", "t", "uì", "x", "ià")
