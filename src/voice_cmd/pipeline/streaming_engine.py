"""Unified streaming engine shared by real-time mic and offline batch evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Optional

import numpy as np

from voice_cmd.audio.preprocess import AudioPreprocessor
from voice_cmd.audio.ring_buffer import FloatRingBuffer
from voice_cmd.audio.source import AudioFrame
from voice_cmd.config.schema import PipelineMode
from voice_cmd.engines.kws import KwsAdapter, KwsMatch
from voice_cmd.engines.vad import VadAdapter, VadStepResult
from voice_cmd.observability.evidence import AudioEvidenceRecorder
from voice_cmd.pipeline.state_machine import StateEvent, VoiceState, VoiceStateMachine


@dataclass(slots=True)
class StreamingSummary:
    """Summary returned after processing an audio stream or WAV file."""

    events: list[StateEvent] = field(default_factory=list)
    asr_segments: list[np.ndarray] = field(default_factory=list)
    total_audio_s: float = 0.0
    infer_time_s: float = 0.0
    evidence_paths: list[str] = field(default_factory=list)

    @property
    def rtf(self) -> float:
        return (self.infer_time_s / self.total_audio_s) if self.total_audio_s > 0 else 0.0


class StreamingEngine:
    """Orchestrates AudioPreprocessor, VadAdapter, KwsAdapter, and VoiceStateMachine."""

    def __init__(
        self,
        preprocessor: AudioPreprocessor,
        vad: VadAdapter,
        kws: KwsAdapter,
        state_machine: VoiceStateMachine,
        pipeline_mode: PipelineMode = "parallel",
        pre_roll_ms: int = 400,
        sample_rate: int = 16000,
        evidence_recorder: Optional[AudioEvidenceRecorder] = None,
        collect_asr_segments: bool = False,
        on_event: Optional[Callable[[StateEvent, Optional[str]], None]] = None,
    ) -> None:
        self.preprocessor = preprocessor
        self.vad = vad
        self.kws = kws
        self.state_machine = state_machine
        self.pipeline_mode = pipeline_mode
        self.sample_rate = int(sample_rate)
        self.evidence_recorder = evidence_recorder
        self.collect_asr_segments = bool(collect_asr_segments)
        self.on_event = on_event

        pre_roll_samples = max(1, int(round(self.sample_rate * pre_roll_ms / 1000.0)))
        self._pre_roll = FloatRingBuffer(pre_roll_samples)
        self._gate_open = False

        self.total_audio_s = 0.0
        self.infer_time_s = 0.0
        self.last_rms = 0.0
        self.last_is_speech = False

    def reset(self, initial_state: Optional[VoiceState] = None) -> None:
        """Reset all stateful components before a new file or session."""
        self.preprocessor.reset()
        self.vad.reset()
        self.kws.reset()
        self.state_machine.reset(initial_state=initial_state)
        self._pre_roll.clear()
        self._gate_open = False
        if self.evidence_recorder is not None:
            self.evidence_recorder.reset_ring()
        self.total_audio_s = 0.0
        self.infer_time_s = 0.0
        self.last_rms = 0.0
        self.last_is_speech = False

    def _run_kws_for_frame(
        self,
        samples: np.ndarray,
        vad_res: VadStepResult,
        eof: bool,
    ) -> list[KwsMatch]:
        if self.pipeline_mode == "parallel":
            return self.kws.process(samples, eof=eof)

        # Mode B: vad_gated + Pre-roll while IDLE; bypass gate once ACTIVE
        if self.state_machine.state == VoiceState.ACTIVE:
            self._gate_open = True
            return self.kws.process(samples, eof=eof)

        # Current state is IDLE
        if not self._gate_open:
            if vad_res.is_speech or vad_res.speech_just_started:
                pre_audio = self._pre_roll.snapshot()
                self._pre_roll.clear()
                self._gate_open = True
                matches: list[KwsMatch] = []
                if pre_audio.size > 0:
                    matches.extend(self.kws.process(pre_audio, eof=False))
                matches.extend(self.kws.process(samples, eof=eof))
                return matches

            self._pre_roll.append(samples)
            return []

        # Gate already open in IDLE
        if vad_res.is_speech and not eof:
            return self.kws.process(samples, eof=False)

        # Speech ended (or EOF) without transitioning to ACTIVE -> flush & reset gate
        matches = self.kws.process(samples, eof=True)
        self.kws.reset()
        self._gate_open = False
        return matches

    def process_frame(
        self,
        frame: AudioFrame,
        sample_id: str = "realtime",
    ) -> tuple[list[StateEvent], list[np.ndarray]]:
        """Process a single AudioFrame and return emitted events and ASR segments."""
        samples = self.preprocessor.process(
            frame.samples,
            sample_rate=frame.sample_rate,
            eof=frame.eof,
        )
        if samples.size == 0 and not frame.eof:
            return [], []

        self.total_audio_s += samples.size / float(self.sample_rate)
        if samples.size > 0:
            self.last_rms = float(np.sqrt(np.mean(samples * samples)))
        if self.evidence_recorder is not None and samples.size > 0:
            self.evidence_recorder.push_audio(samples)

        t0 = time.perf_counter()
        vad_res = self.vad.process(samples, eof=frame.eof)
        self.last_is_speech = vad_res.is_speech
        matches = self._run_kws_for_frame(samples, vad_res, eof=frame.eof)
        self.infer_time_s += time.perf_counter() - t0

        frame_end_pts_ms = frame.pts_ms + (samples.size / float(self.sample_rate)) * 1000.0
        emitted: list[StateEvent] = []
        collected_segments: list[np.ndarray] = []
        cleared_vad = False

        for match in matches:
            outcome = self.state_machine.handle_kws_match(match, pts_ms=frame_end_pts_ms)
            for ev in outcome.events:
                clip_path: Optional[str] = None
                if (
                    self.evidence_recorder is not None
                    and ev.event_type in ("WAKE_DETECTED", "EXIT_DETECTED")
                ):
                    p = self.evidence_recorder.trigger(
                        event_type=ev.event_type,
                        keyword=ev.keyword or "",
                        sample_id=sample_id,
                        pts_ms=ev.pts_ms,
                    )
                    clip_path = str(p) if p is not None else None
                emitted.append(ev)
                if self.on_event is not None:
                    self.on_event(ev, clip_path)

            if outcome.clear_vad:
                self.vad.clear()
                self._gate_open = False
                self._pre_roll.clear()
                cleared_vad = True

        # Process VAD segments only if still ACTIVE and not just exited
        if not cleared_vad and self.state_machine.state == VoiceState.ACTIVE:
            for seg in vad_res.segments:
                seg_outcome = self.state_machine.handle_vad_segment(
                    segment_samples_count=int(seg.shape[0]),
                    sample_rate=self.sample_rate,
                    pts_ms=frame_end_pts_ms,
                )
                for ev in seg_outcome.events:
                    emitted.append(ev)
                    if self.on_event is not None:
                        self.on_event(ev, None)
                if self.collect_asr_segments:
                    collected_segments.append(seg)

            tick_outcome = self.state_machine.tick(
                pts_ms=frame_end_pts_ms,
                is_speech=vad_res.is_speech,
            )
            for ev in tick_outcome.events:
                emitted.append(ev)
                if self.on_event is not None:
                    self.on_event(ev, None)
            if tick_outcome.clear_vad:
                self.vad.clear()
                self._gate_open = False
                self._pre_roll.clear()

        if frame.eof and self.evidence_recorder is not None:
            self.evidence_recorder.flush_all()

        return emitted, collected_segments

    def run_frames(
        self,
        frames,
        sample_id: str = "offline",
    ) -> StreamingSummary:
        """Consume an iterable of AudioFrames and return a StreamingSummary."""
        summary = StreamingSummary()
        for frame in frames:
            events, segs = self.process_frame(frame, sample_id=sample_id)
            summary.events.extend(events)
            if self.collect_asr_segments and segs:
                summary.asr_segments.extend(segs)

        if self.evidence_recorder is not None:
            self.evidence_recorder.flush_all()
            summary.evidence_paths = list(self.evidence_recorder.written_paths)

        summary.total_audio_s = self.total_audio_s
        summary.infer_time_s = self.infer_time_s
        return summary
