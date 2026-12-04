"""Pre/post trigger audio evidence clip recorder (default: 2s pre + 1s post)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Optional

import numpy as np

from voice_cmd.audio.ring_buffer import FloatRingBuffer
from voice_cmd.audio.wav_io import write_wav_int16

_UNSAFE_CHARS_RE = re.compile(r'[<>:"/\\|?*\s]+')


def _sanitize_name(value: str) -> str:
    cleaned = _UNSAFE_CHARS_RE.sub("_", value.strip())
    return cleaned or "unknown"


@dataclass(slots=True)
class _PendingClip:
    output_path: Path
    pre_audio: np.ndarray
    target_post_samples: int
    post_chunks: list[np.ndarray] = field(default_factory=list)
    collected_post: int = 0


class AudioEvidenceRecorder:
    """Captures audio around wake/exit triggers for root-cause false-alarm auditing."""

    def __init__(
        self,
        clips_dir: str | Path,
        run_id: str,
        combo_id: str,
        sample_rate: int = 16000,
        pre_seconds: float = 2.0,
        post_seconds: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.clips_dir = Path(clips_dir)
        self.run_id = _sanitize_name(run_id)
        self.combo_id = _sanitize_name(combo_id)
        self.sample_rate = int(sample_rate)
        self.pre_seconds = float(pre_seconds)
        self.post_seconds = float(post_seconds)
        self.enabled = bool(enabled)

        pre_samples = max(1, int(round(self.sample_rate * max(0.0, self.pre_seconds))))
        self._post_samples = max(0, int(round(self.sample_rate * max(0.0, self.post_seconds))))
        self._ring = FloatRingBuffer(pre_samples)
        self._pending: list[_PendingClip] = []
        self.written_paths: list[str] = []

    def reset_ring(self) -> None:
        """Clear pre-trigger audio history between independent files."""
        self.flush_all()
        self._ring.clear()

    def push_audio(self, samples: np.ndarray) -> None:
        """Push new 16kHz mono float32 samples into history ring and active clips."""
        if not self.enabled:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return

        still_pending: list[_PendingClip] = []
        for clip in self._pending:
            need = clip.target_post_samples - clip.collected_post
            if need > 0:
                take = arr[:need].copy()
                clip.post_chunks.append(take)
                clip.collected_post += int(take.shape[0])
            if clip.collected_post >= clip.target_post_samples:
                self._finalize_clip(clip)
            else:
                still_pending.append(clip)
        self._pending = still_pending

        self._ring.append(arr)

    def trigger(
        self,
        event_type: str,
        keyword: str,
        sample_id: str,
        pts_ms: float,
    ) -> Optional[Path]:
        """Snapshot pre-trigger audio and schedule post-trigger collection."""
        if not self.enabled:
            return None

        filename = (
            f"{_sanitize_name(event_type)}_"
            f"{_sanitize_name(keyword)}_"
            f"{_sanitize_name(sample_id)}_"
            f"{int(round(pts_ms))}ms.wav"
        )
        out_path = self.clips_dir / self.run_id / self.combo_id / filename
        # Avoid overwrite if same millisecond triggers twice
        if out_path.exists():
            stem = out_path.stem
            idx = 1
            while out_path.with_name(f"{stem}_{idx}.wav").exists():
                idx += 1
            out_path = out_path.with_name(f"{stem}_{idx}.wav")

        clip = _PendingClip(
            output_path=out_path,
            pre_audio=self._ring.snapshot(),
            target_post_samples=self._post_samples,
        )
        if self._post_samples == 0:
            self._finalize_clip(clip)
        else:
            self._pending.append(clip)
        return out_path

    def flush_all(self) -> None:
        """Force-write any incomplete post-trigger clips (e.g., at file EOF)."""
        if not self._pending:
            return
        for clip in self._pending:
            self._finalize_clip(clip)
        self._pending.clear()

    def _finalize_clip(self, clip: _PendingClip) -> None:
        parts = [clip.pre_audio] if clip.pre_audio.size > 0 else []
        parts.extend(clip.post_chunks)
        audio = (
            np.concatenate(parts).astype(np.float32, copy=False)
            if parts
            else np.zeros(1, dtype=np.float32)
        )
        write_wav_int16(clip.output_path, audio, sample_rate=self.sample_rate)
        self.written_paths.append(str(clip.output_path))
