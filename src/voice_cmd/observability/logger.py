"""Structured event logger (JSONL + CSV), realtime console display, and optional beep."""

from __future__ import annotations

from collections import deque
import csv
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

from voice_cmd.pipeline.state_machine import StateEvent, VoiceState

try:
    from rich.console import Console as _RichConsole
except ImportError:  # pragma: no cover
    _RichConsole = None


def play_state_beep(to_active: bool) -> None:
    """Play a brief non-blocking audible cue on Windows when transitioning states."""
    if sys.platform != "win32":
        return

    def _beep() -> None:
        try:
            import winsound

            freq = 1040 if to_active else 620
            winsound.Beep(freq, 90)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


class EventLogger:
    """Writes structured events synchronously to ``events.jsonl`` and ``events.csv``."""

    CSV_FIELDS = [
        "run_id",
        "combo_id",
        "source_type",
        "sample_id",
        "wav_path",
        "pts_ms",
        "event_type",
        "state_before",
        "state_after",
        "keyword",
        "keyword_role",
        "boosting_score",
        "trigger_threshold",
        "segment_duration_s",
        "estimated_latency_ms",
        "evidence_clip_path",
        "details",
    ]

    def __init__(self, log_dir: str | Path, run_id: str) -> None:
        self.log_dir = Path(log_dir) / run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "events.jsonl"
        self.csv_path = self.log_dir / "events.csv"
        self._jsonl_file = self.jsonl_path.open("a", encoding="utf-8")
        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        self._csv_file = self.csv_path.open("a", encoding="utf-8-sig", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self.CSV_FIELDS)
        if write_header:
            self._csv_writer.writeheader()

    def log_event(
        self,
        run_id: str,
        combo_id: str,
        source_type: str,
        sample_id: str,
        wav_path: str,
        event: StateEvent,
        evidence_clip_path: Optional[str] = None,
        estimated_latency_ms: Optional[float] = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "run_id": run_id,
            "combo_id": combo_id,
            "source_type": source_type,
            "sample_id": sample_id,
            "wav_path": wav_path,
            "pts_ms": round(float(event.pts_ms), 2),
            "event_type": event.event_type,
            "state_before": event.state_before.value,
            "state_after": event.state_after.value,
            "keyword": event.keyword or "",
            "keyword_role": event.keyword_role or "",
            "boosting_score": event.boosting_score,
            "trigger_threshold": event.trigger_threshold,
            "segment_duration_s": (
                round(event.segment_duration_s, 3)
                if event.segment_duration_s is not None
                else None
            ),
            "estimated_latency_ms": estimated_latency_ms,
            "evidence_clip_path": evidence_clip_path or "",
            "details": event.details,
        }
        self._jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._jsonl_file.flush()
        self._csv_writer.writerow(record)
        self._csv_file.flush()
        return record

    def close(self) -> None:
        self._jsonl_file.close()
        self._csv_file.close()


class RealtimeConsoleDisplay:
    """Lightweight CLI live status renderer with rich fallback."""

    def __init__(self, kws_id: str, vad_id: str, mode: str, hpf_enabled: bool) -> None:
        self.kws_id = kws_id
        self.vad_id = vad_id
        self.mode = mode
        self.hpf_enabled = hpf_enabled
        self._recent: deque[str] = deque(maxlen=5)
        self._last_render = 0.0
        self._console = _RichConsole() if _RichConsole is not None else None

    def print_banner(self) -> None:
        msg = (
            f"[voice-cmd realtime] KWS={self.kws_id} | VAD={self.vad_id} | "
            f"MODE={self.mode} | HPF={'ON' if self.hpf_enabled else 'OFF'} | 按 Ctrl+C 退出"
        )
        if self._console is not None:
            self._console.print(f"[bold cyan]{msg}[/bold cyan]")
        else:
            print(msg)

    def push_event(self, event: StateEvent) -> None:
        ts = f"{event.pts_ms / 1000.0:7.2f}s"
        if event.event_type in ("WAKE_DETECTED", "EXIT_DETECTED"):
            line = (
                f"[{ts}] {event.event_type} ({event.keyword}) : "
                f"{event.state_before.value} -> {event.state_after.value}"
            )
            self._recent.append(line)
            if self._console is not None:
                color = "green" if event.event_type == "WAKE_DETECTED" else "yellow"
                self._console.print(f"[{color}]{line}[/{color}]")
            else:
                print(f"\n{line}")
        elif event.event_type == "VAD_SEGMENT_READY":
            dur = event.segment_duration_s or 0.0
            line = f"[{ts}] [模拟ASR语音段] duration={dur:.2f}s"
            self._recent.append(line)
            if self._console is not None:
                self._console.print(f"[dim]{line}[/dim]")
            else:
                print(f"\n{line}")

    def update_meter(self, state: VoiceState, is_speech: bool, rms: float) -> None:
        now = time.monotonic()
        if now - self._last_render < 0.25:
            return
        self._last_render = now
        bars = min(20, int(rms * 200))
        meter = "#" * bars + "-" * (20 - bars)
        vad_tag = "SPEECH" if is_speech else "quiet "
        sys.stdout.write(
            f"\rSTATE={state.value:<6} | VAD={vad_tag} | RMS=[{meter}] {rms:.4f}"
        )
        sys.stdout.flush()
