"""Cross-platform WAV streaming reader/writer with soundfile and stdlib wave support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import wave

import numpy as np

try:
    import soundfile as _sf
except ImportError:  # pragma: no cover - optional fallback tested when soundfile absent
    _sf = None


@dataclass(frozen=True, slots=True)
class WavInfo:
    """Basic metadata extracted from a WAV file header."""

    sample_rate: int
    channels: int
    num_frames: int
    duration_s: float


def get_wav_info(path: str | Path) -> WavInfo:
    """Read WAV header metadata without loading audio samples into memory."""
    p = Path(path)
    if _sf is not None:
        info = _sf.info(str(p))
        sr = int(info.samplerate)
        frames = int(info.frames)
        return WavInfo(
            sample_rate=sr,
            channels=int(info.channels),
            num_frames=frames,
            duration_s=(frames / sr) if sr > 0 else 0.0,
        )

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.getnframes()
        return WavInfo(
            sample_rate=sr,
            channels=channels,
            num_frames=frames,
            duration_s=(frames / sr) if sr > 0 else 0.0,
        )


def _decode_pcm_bytes(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        arr = arr.reshape(-1, channels)
    return arr


def iter_wav_chunks(
    path: str | Path,
    frame_duration_ms: int = 100,
) -> Iterator[tuple[np.ndarray, int, bool]]:
    """Yield ``(samples, sample_rate, eof)`` chunks from a WAV file at full speed."""
    p = Path(path)
    if _sf is not None:
        with _sf.SoundFile(str(p), "r") as sf_file:
            sr = int(sf_file.samplerate)
            block_frames = max(1, int(round(sr * frame_duration_ms / 1000.0)))
            total_frames = int(sf_file.frames)
            frames_read = 0
            while True:
                data = sf_file.read(block_frames, dtype="float32", always_2d=False)
                if data.size == 0:
                    break
                frames_read += data.shape[0]
                eof = frames_read >= total_frames
                yield np.asarray(data, dtype=np.float32), sr, eof
        return

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        block_frames = max(1, int(round(sr * frame_duration_ms / 1000.0)))
        frames_read = 0
        while True:
            raw = wf.readframes(block_frames)
            if not raw:
                break
            chunk = _decode_pcm_bytes(raw, sampwidth=sampwidth, channels=channels)
            n = chunk.shape[0]
            frames_read += n
            eof = frames_read >= total_frames
            yield chunk, sr, eof


def read_wav_float32(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an entire WAV file as float32 samples in ``[-1.0, 1.0]``."""
    p = Path(path)
    if _sf is not None:
        data, sr = _sf.read(str(p), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)

    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    return _decode_pcm_bytes(raw, sampwidth=sampwidth, channels=channels), sr


def write_wav_int16(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> Path:
    """Write mono float32 audio samples as a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")

    if _sf is not None:
        _sf.write(str(out_path), pcm16, sample_rate, subtype="PCM_16")
        return out_path

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return out_path
