"""Keyword compilation and tokens.txt vocabulary validation for sherpa-onnx KWS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal, Optional

from voice_cmd.config.schema import KeywordEntryConfig, KeywordsConfig

KeywordRole = Literal["wake", "exit"]

_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


class KeywordValidationError(ValueError):
    """Raised when a configured keyword produces tokens absent from tokens.txt."""


@dataclass(frozen=True, slots=True)
class CompiledKeyword:
    """Compiled keyword entry paired with its runtime scoring metadata."""

    text: str
    role: KeywordRole
    tokens: tuple[str, ...]
    boosting_score: float
    trigger_threshold: float
    label: str

    def format_line(self) -> str:
        """Format as a sherpa-onnx keywords.txt line."""
        tok_str = " ".join(self.tokens)
        return (
            f"{tok_str} :{self.boosting_score:.4g} "
            f"#{self.trigger_threshold:.4g} @{self.label}"
        )


@dataclass(frozen=True, slots=True)
class CompiledKeywordSet:
    """Compiled wake and exit keywords plus fast lookup by sherpa-onnx result."""

    entries: tuple[CompiledKeyword, ...]
    by_label: dict[str, CompiledKeyword]
    by_tokens_str: dict[str, CompiledKeyword]
    keywords_txt_content: str
    keywords_file_path: Optional[Path] = None

    def match_result(self, raw_result: str) -> Optional[CompiledKeyword]:
        """Resolve a raw KeywordSpotter result string back to its CompiledKeyword."""
        cleaned = raw_result.strip()
        if not cleaned:
            return None
        if cleaned.startswith("@"):
            cleaned_no_at = cleaned[1:]
            if cleaned_no_at in self.by_label:
                return self.by_label[cleaned_no_at]
        if cleaned in self.by_label:
            return self.by_label[cleaned]
        normalized_tokens = " ".join(cleaned.split())
        return self.by_tokens_str.get(normalized_tokens)


def _load_lexicon(lexicon_path: Path) -> dict[str, list[str]]:
    if not lexicon_path.is_file():
        raise KeywordValidationError(f"lexicon 文件不存在: {lexicon_path}")
    table: dict[str, list[str]] = {}
    with lexicon_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                table[parts[0]] = parts[1:]
    return table


def _chinese_to_pinyin_tokens(text: str, mode: str) -> list[str]:
    try:
        from pypinyin import pinyin
        from pypinyin.contrib.tone_convert import to_finals_tone, to_initials
    except ImportError as exc:
        raise KeywordValidationError(
            f"需要将中文关键词 {text!r} 自动转换为 {mode} 音素，请先安装 pypinyin，"
            f"或在配置中为该词显式设置 tokens_override"
        ) from exc

    py_items = [x[0] for x in pinyin(text)]
    if mode == "fpinyin":
        return py_items

    tokens: list[str] = []
    for item in py_items:
        initial = to_initials(item, strict=False)
        final = to_finals_tone(item, strict=False)
        if not initial and not final:
            tokens.append(item)
        else:
            if initial:
                tokens.append(initial)
            if final:
                tokens.append(final)
    return tokens


class KeywordCompiler:
    """Converts configured wake/exit words into validated sherpa-onnx keywords.txt."""

    @staticmethod
    def load_tokens_table(tokens_path: str | Path) -> set[str]:
        """Load valid modeling tokens from a model's ``tokens.txt``."""
        p = Path(tokens_path)
        if not p.is_file():
            raise KeywordValidationError(f"模型 tokens.txt 不存在: {p}")
        valid_tokens: set[str] = set()
        with p.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    raise KeywordValidationError(
                        f"tokens.txt 第 {line_no} 行格式非法: {line!r}"
                    )
                valid_tokens.add(parts[0])
        return valid_tokens

    @staticmethod
    def text_to_tokens(
        text: str,
        tokens_type: str,
        tokens_override: Optional[str] = None,
        lexicon_path: Optional[str | Path] = None,
    ) -> list[str]:
        """Convert business keyword text into model token units."""
        if tokens_override and tokens_override.strip():
            return tokens_override.strip().split()

        cleaned = text.strip()
        if not cleaned:
            raise KeywordValidationError("关键词文本不能为空")

        if tokens_type == "raw_tokens":
            return cleaned.split()
        if tokens_type == "cjkchar":
            return list("".join(cleaned.split()))
        if tokens_type in ("ppinyin", "fpinyin"):
            compact = "".join(cleaned.split())
            return _chinese_to_pinyin_tokens(compact, tokens_type)
        if tokens_type == "phone+ppinyin":
            phone_table = (
                _load_lexicon(Path(lexicon_path)) if lexicon_path else {}
            )
            tokens: list[str] = []
            for word in cleaned.split():
                if word in phone_table:
                    tokens.extend(phone_table[word])
                elif _CJK_RE.fullmatch(word):
                    tokens.extend(_chinese_to_pinyin_tokens(word, "ppinyin"))
                else:
                    raise KeywordValidationError(
                        f"词元 {word!r} 既不在 lexicon 中也不是纯中文字符，请配置 tokens_override"
                    )
            return tokens

        raise KeywordValidationError(f"不支持的 tokens_type: {tokens_type!r}")

    @classmethod
    def compile(
        cls,
        keywords_cfg: KeywordsConfig,
        tokens_path: str | Path,
        tokens_type: str,
        model_id: str = "",
        lexicon_path: Optional[str | Path] = None,
        output_path: Optional[str | Path] = None,
    ) -> CompiledKeywordSet:
        """Compile wake + exit keywords, verify all tokens exist, and optionally write file."""
        valid_tokens = cls.load_tokens_table(tokens_path)
        compiled: list[CompiledKeyword] = []
        by_label: dict[str, CompiledKeyword] = {}
        by_tokens_str: dict[str, CompiledKeyword] = {}

        groups: list[tuple[KeywordRole, list[KeywordEntryConfig]]] = [
            ("wake", keywords_cfg.wake),
            ("exit", keywords_cfg.exit),
        ]

        for role, entries in groups:
            for entry in entries:
                toks = cls.text_to_tokens(
                    entry.text,
                    tokens_type=tokens_type,
                    tokens_override=entry.tokens_override,
                    lexicon_path=lexicon_path,
                )
                oov = [t for t in toks if t not in valid_tokens]
                if oov:
                    model_tag = f" (model={model_id})" if model_id else ""
                    raise KeywordValidationError(
                        f"关键词 {entry.text!r}{model_tag} 包含未登录 token {oov}，"
                        f"不在词表 {tokens_path} 中，请检查拼音/多音字或设置 tokens_override"
                    )

                label = "_".join(entry.text.strip().split())
                if label in by_label:
                    raise KeywordValidationError(f"存在重复关键词标签: {label!r}")

                item = CompiledKeyword(
                    text=entry.text.strip(),
                    role=role,
                    tokens=tuple(toks),
                    boosting_score=float(entry.boosting_score),
                    trigger_threshold=float(entry.trigger_threshold),
                    label=label,
                )
                compiled.append(item)
                by_label[item.label] = item
                by_tokens_str[" ".join(item.tokens)] = item

        content = "\n".join(item.format_line() for item in compiled) + "\n"
        written_path: Optional[Path] = None
        if output_path is not None:
            written_path = Path(output_path)
            written_path.parent.mkdir(parents=True, exist_ok=True)
            written_path.write_text(content, encoding="utf-8")

        return CompiledKeywordSet(
            entries=tuple(compiled),
            by_label=by_label,
            by_tokens_str=by_tokens_str,
            keywords_txt_content=content,
            keywords_file_path=written_path,
        )
