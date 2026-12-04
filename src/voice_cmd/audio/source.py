"""Unified audio sources for real-time USB microphone and offline WAV streaming."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
from typing import Any, Iterator, Optional, Protocol, Union

import numpy as np

from voice_cmd.audio.wav_io import iter_wav_chunks

try:
    import sounddevice as _sd
except ImportError:  # pragma: no cover
    _sd = None


@dataclass(slots=True)
class AudioFrame:
    """Single audio chunk moving through the streaming pipeline."""

    samples: np.ndarray
    sample_rate: int
    pts_ms: float
    eof: bool = False


class AudioSource(Protocol):
    """Protocol implemented by both real-time and offline audio sources."""

    def __iter__(self) -> Iterator[AudioFrame]:
        ...

    def close(self) -> None:
        ...


def list_input_devices() -> list[dict[str, Any]]:
    """Return available audio input devices using PortAudio (cross-platform)."""
    if _sd is None:
        raise RuntimeError("sounddevice 未安装，无法枚举音频设备")
    devices = _sd.query_devices()
    default_in = _sd.default.device[0] if _sd.default.device else None
    result: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        result.append(
            {
                "index": idx,
                "name": str(dev.get("name", "")),
                "max_input_channels": max_in,
                "default_samplerate": float(dev.get("default_samplerate", 16000.0)),
                "is_default": idx == default_in,
            }
        )
    return result


def resolve_input_device(device: Optional[Union[int, str]]) -> Optional[int]:
    """Resolve an explicit device index or substring name match to a device index."""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    if isinstance(device, str) and device.isdigit():
        return int(device)

    needle = str(device).lower()
    for dev in list_input_devices():
        if needle in dev["name"].lower():
            return int(dev["index"])
    raise ValueError(f"未找到匹配名称的音频输入设备: {device!r}")


class WavStreamAudioSource:
    """Full-speed offline WAV file reader emitting fixed-duration AudioFrames."""

    def __init__(
        self,
        wav_path: str | Path,
        frame_duration_ms: int = 100,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.frame_duration_ms = int(frame_duration_ms)

    def __iter__(self) -> Iterator[AudioFrame]:
        pts_ms = 0.0
        for chunk, sr, eof in iter_wav_chunks(
            self.wav_path,
            frame_duration_ms=self.frame_duration_ms,
        ):
            n_frames = chunk.shape[0]
            yield AudioFrame(
                samples=chunk,
                sample_rate=sr,
                pts_ms=pts_ms,
                eof=eof,
            )
            pts_ms += (n_frames / float(sr)) * 1000.0

    def close(self) -> None:
        return None


class MicAudioSource:
    """Cross-platform real-time microphone audio source backed by sounddevice."""

    def __init__(
        self,
        device: Optional[Union[int, str]] = None,
        frame_duration_ms: int = 100,
        preferred_sample_rate: int = 16000,
        queue_maxsize: int = 100,
    ) -> None:
        if _sd is None:
            raise RuntimeError("sounddevice 未安装，无法启动实时麦克风采集")
        self.device_index = resolve_input_device(device)
        self.frame_duration_ms = int(frame_duration_ms)
        self.preferred_sample_rate = int(preferred_sample_rate)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_maxsize)
        self._stream: Any = None
        self._stop_requested = False
        self.sample_rate = self._select_sample_rate()
        self.channels = 1
        self.blocksize = max(
            1, int(round(self.sample_rate * self.frame_duration_ms / 1000.0))
        )

    def _select_sample_rate(self) -> int:
        assert _sd is not None
        try:
            _sd.check_input_settings(
                device=self.device_index,
                channels=1,
                samplerate=self.preferred_sample_rate,
                dtype="float32",
            )
            return self.preferred_sample_rate
        except Exception:
            dev_info = _sd.query_devices(self.device_index, "input")
            return int(round(float(dev_info.get("default_samplerate", 48000.0))))

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,  # noqa: ARG002
        time_info: Any,  # noqa: ARG002
        status: Any,  # noqa: ARG002
    ) -> None:
        chunk = np.asarray(indata, dtype=np.float32).copy()
        if chunk.ndim == 2 and chunk.shape[1] == 1:
            chunk = chunk.reshape(-1)
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                pass

    def stop(self) -> None:
        """Signal iteration loop to stop gracefully."""
        self._stop_requested = True

    def __iter__(self) -> Iterator[AudioFrame]:
        assert _sd is not None
        self._stop_requested = False
        pts_ms = 0.0
        self._stream = _sd.InputStream(
            device=self.device_index,
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._audio_callback,
        )
        with self._stream:
            while not self._stop_requested:
                try:
                    chunk = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                n_frames = chunk.shape[0]
                yield AudioFrame(
                    samples=chunk,
                    sample_rate=self.sample_rate,
                    pts_ms=pts_ms,
                    eof=False,
                )
                pts_ms += (n_frames / float(self.sample_rate)) * 1000.0

    def close(self) -> None:
        self._stop_requested = True
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
