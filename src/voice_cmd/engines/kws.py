"""Streaming KWS adapter wrapping sherpa_onnx.KeywordSpotter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from voice_cmd.config.schema import KwsModelConfig
from voice_cmd.engines.keyword_compiler import CompiledKeywordSet


@dataclass(frozen=True, slots=True)
class KwsMatch:
    """Keyword detection event emitted by KwsAdapter."""

    keyword: str
    role: str
    boosting_score: float
    trigger_threshold: float
    raw_result: str


class KwsBackend(Protocol):
    """Backend protocol enabling deterministic unit testing without native DLLs."""

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        ...

    def decode(self) -> list[str]:
        ...

    def input_finished(self) -> None:
        ...

    def reset_stream(self) -> None:
        ...


class SherpaKwsBackend:
    """Production KWS backend powered by ``sherpa_onnx.KeywordSpotter``."""

    def __init__(
        self,
        model_cfg: KwsModelConfig,
        keywords_file: str | Path,
        num_threads: Optional[int] = None,
        sample_rate: int = 16000,
    ) -> None:
        import sherpa_onnx  # Lazy import so config tools/tests work without DLL load

        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=model_cfg.tokens,
            encoder=model_cfg.encoder,
            decoder=model_cfg.decoder,
            joiner=model_cfg.joiner,
            keywords_file=str(keywords_file),
            num_threads=int(num_threads or model_cfg.num_threads),
            sample_rate=float(sample_rate),
            provider="cpu",
        )
        self._stream = self._kws.create_stream()

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self._stream.accept_waveform(sample_rate, samples)

    def decode(self) -> list[str]:
        results: list[str] = []
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            res = str(self._kws.get_result(self._stream)).strip()
            if res:
                results.append(res)
                # Critical: reset immediately after spotting to prevent duplicate hits
                self._kws.reset_stream(self._stream)
        return results

    def input_finished(self) -> None:
        self._stream.input_finished()

    def reset_stream(self) -> None:
        self._kws.reset_stream(self._stream)


class KwsAdapter:
    """High-level streaming KWS processor mapping raw results to wake/exit roles."""

    def __init__(
        self,
        backend: KwsBackend,
        compiled_keywords: CompiledKeywordSet,
        sample_rate: int = 16000,
        eof_tail_padding_s: float = 0.66,
    ) -> None:
        self._backend = backend
        self.compiled_keywords = compiled_keywords
        self.sample_rate = int(sample_rate)
        self._tail_padding = np.zeros(
            max(0, int(round(eof_tail_padding_s * self.sample_rate))),
            dtype=np.float32,
        )

    def reset(self) -> None:
        """Reset underlying KWS decoding stream."""
        self._backend.reset_stream()

    def process(self, samples: np.ndarray, eof: bool = False) -> list[KwsMatch]:
        """Feed audio samples and return all matched wake/exit keywords."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            self._backend.accept_waveform(self.sample_rate, arr)
        if eof:
            if self._tail_padding.size > 0:
                self._backend.accept_waveform(self.sample_rate, self._tail_padding)
            self._backend.input_finished()

        matches: list[KwsMatch] = []
        for raw in self._backend.decode():
            spec = self.compiled_keywords.match_result(raw)
            if spec is not None:
                matches.append(
                    KwsMatch(
                        keyword=spec.text,
                        role=spec.role,
                        boosting_score=spec.boosting_score,
                        trigger_threshold=spec.trigger_threshold,
                        raw_result=raw,
                    )
                )
            else:
                matches.append(
                    KwsMatch(
                        keyword=raw,
                        role="wake",
                        boosting_score=0.0,
                        trigger_threshold=0.0,
                        raw_result=raw,
                    )
                )
        return matches
