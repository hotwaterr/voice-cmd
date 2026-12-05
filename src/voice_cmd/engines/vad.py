"""Unified VAD adapter wrapping Silero VAD v4/v5 and TEN VAD in sherpa-onnx."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from voice_cmd.config.schema import VadModelConfig, VadParamsConfig


@dataclass(slots=True)
class VadStepResult:
    """Result returned for each upstream frame processed by VadAdapter."""

    is_speech: bool
    speech_just_started: bool
    segments: list[np.ndarray] = field(default_factory=list)


class VadBackend(Protocol):
    """Backend protocol enabling deterministic unit testing without native DLLs."""

    def accept_waveform(self, samples: np.ndarray) -> None:
        ...

    def is_speech_detected(self) -> bool:
        ...

    def pop_segments(self) -> list[np.ndarray]:
        ...

    def flush(self) -> None:
        ...

    def clear(self) -> None:
        ...

    def reset(self) -> None:
        ...


class SherpaVadBackend:
    """Production VAD backend powered by ``sherpa_onnx.VoiceActivityDetector``."""

    def __init__(
        self,
        model_cfg: VadModelConfig,
        vad_params: VadParamsConfig,
        num_threads: Optional[int] = None,
        sample_rate: int = 16000,
        buffer_size_in_seconds: float = 30.0,
    ) -> None:
        import sherpa_onnx  # Lazy import so config tools/tests work without DLL load

        cfg = sherpa_onnx.VadModelConfig()
        cfg.sample_rate = int(sample_rate)
        cfg.num_threads = int(num_threads or model_cfg.num_threads)
        cfg.provider = "cpu"
        cfg.debug = False

        if model_cfg.engine == "silero_vad":
            cfg.silero_vad.model = model_cfg.model_path
            cfg.silero_vad.threshold = float(vad_params.threshold)
            cfg.silero_vad.min_silence_duration = float(vad_params.min_silence_duration)
            cfg.silero_vad.min_speech_duration = float(vad_params.min_speech_duration)
            cfg.silero_vad.max_speech_duration = float(vad_params.max_speech_duration)
            cfg.silero_vad.window_size = int(model_cfg.window_size)
        elif model_cfg.engine == "ten_vad":
            cfg.ten_vad.model = model_cfg.model_path
            cfg.ten_vad.threshold = float(vad_params.threshold)
            cfg.ten_vad.min_silence_duration = float(vad_params.min_silence_duration)
            cfg.ten_vad.min_speech_duration = float(vad_params.min_speech_duration)
            cfg.ten_vad.max_speech_duration = float(vad_params.max_speech_duration)
            cfg.ten_vad.window_size = int(model_cfg.window_size)
        else:
            raise ValueError(f"Unsupported VAD engine: {model_cfg.engine!r}")

        self._vad = sherpa_onnx.VoiceActivityDetector(
            cfg,
            buffer_size_in_seconds=float(buffer_size_in_seconds),
        )

    def accept_waveform(self, samples: np.ndarray) -> None:
        self._vad.accept_waveform(samples)

    def is_speech_detected(self) -> bool:
        return bool(self._vad.is_speech_detected())

    def pop_segments(self) -> list[np.ndarray]:
        segments: list[np.ndarray] = []
        while not self._vad.empty():
            seg = np.asarray(self._vad.front.samples, dtype=np.float32).copy()
            segments.append(seg)
            self._vad.pop()
        return segments

    def flush(self) -> None:
        self._vad.flush()

    def clear(self) -> None:
        while not self._vad.empty():
            self._vad.pop()
        self._vad.reset()

    def reset(self) -> None:
        self._vad.reset()


class VadAdapter:
    """Buffers arbitrary-length chunks into exact ``window_size`` steps for VAD."""

    def __init__(self, backend: VadBackend, window_size: int = 512) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be > 0, got {window_size}")
        self._backend = backend
        self.window_size = int(window_size)
        self._remainder = np.empty(0, dtype=np.float32)
        self._prev_is_speech = False

    def clear(self) -> None:
        """Discard any pending speech segments and remainder buffer immediately."""
        self._remainder = np.empty(0, dtype=np.float32)
        self._prev_is_speech = False
        self._backend.clear()

    def reset(self) -> None:
        """Full reset between independent audio files or sessions."""
        self._remainder = np.empty(0, dtype=np.float32)
        self._prev_is_speech = False
        self._backend.reset()

    def process(self, samples: np.ndarray, eof: bool = False) -> VadStepResult:
        """Feed audio chunk, align to exact ``window_size`` frames, and return VAD state."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            buf = (
                np.concatenate((self._remainder, arr))
                if self._remainder.size > 0
                else arr
            )
            full_windows = buf.size // self.window_size
            consumed = full_windows * self.window_size
            for w_idx in range(full_windows):
                start = w_idx * self.window_size
                end = start + self.window_size
                self._backend.accept_waveform(buf[start:end])
            self._remainder = buf[consumed:].copy()

        if eof:
            if self._remainder.size > 0:
                padded = np.zeros(self.window_size, dtype=np.float32)
                padded[: self._remainder.size] = self._remainder
                self._backend.accept_waveform(padded)
                self._remainder = np.empty(0, dtype=np.float32)
            self._backend.flush()

        is_speech = bool(self._backend.is_speech_detected())
        speech_just_started = is_speech and not self._prev_is_speech
        self._prev_is_speech = is_speech
        segments = self._backend.pop_segments()

        return VadStepResult(
            is_speech=is_speech,
            speech_just_started=speech_just_started,
            segments=segments,
        )
