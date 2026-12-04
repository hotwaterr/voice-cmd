"""Tests for VoiceStateMachine, StreamingEngine Mode A/B, and AudioEvidenceRecorder."""

from pathlib import Path

import numpy as np

from voice_cmd.audio.preprocess import AudioPreprocessor
from voice_cmd.audio.source import AudioFrame
from voice_cmd.audio.wav_io import read_wav_float32
from voice_cmd.config.schema import (
    KeywordEntryConfig,
    KeywordsConfig,
    StateMachineConfig,
)
from voice_cmd.engines.keyword_compiler import CompiledKeyword, CompiledKeywordSet
from voice_cmd.engines.kws import KwsAdapter, KwsMatch
from voice_cmd.engines.vad import VadAdapter
from voice_cmd.observability.evidence import AudioEvidenceRecorder
from voice_cmd.pipeline.state_machine import VoiceState, VoiceStateMachine
from voice_cmd.pipeline.streaming_engine import StreamingEngine


def _make_compiled_set() -> CompiledKeywordSet:
    wake = CompiledKeyword("小智小智", "wake", ("x", "iǎo", "zh", "ì"), 1.5, 0.3, "小智小智")
    exit_kw = CompiledKeyword("退下退下", "exit", ("t", "uì", "x", "ià"), 1.8, 0.2, "退下退下")
    return CompiledKeywordSet(
        entries=(wake, exit_kw),
        by_label={"小智小智": wake, "退下退下": exit_kw},
        by_tokens_str={
            "x iǎo zh ì": wake,
            "t uì x ià": exit_kw,
        },
        keywords_txt_content="",
    )


class _ScriptedVadBackend:
    """Emits speech when input amplitude > 0.2 and produces segment on falling edge."""

    def __init__(self) -> None:
        self._in_speech = False
        self._current_samples = 0
        self._segments: list[np.ndarray] = []
        self.cleared = False

    def accept_waveform(self, samples: np.ndarray) -> None:
        energy = float(np.max(np.abs(samples)))
        if energy > 0.2:
            self._in_speech = True
            self._current_samples += int(samples.shape[0])
        else:
            if self._in_speech and self._current_samples > 0:
                self._segments.append(np.ones(self._current_samples, dtype=np.float32) * 0.3)
            self._in_speech = False
            self._current_samples = 0

    def is_speech_detected(self) -> bool:
        return self._in_speech

    def pop_segments(self) -> list[np.ndarray]:
        out = list(self._segments)
        self._segments.clear()
        return out

    def flush(self) -> None:
        if self._in_speech and self._current_samples > 0:
            self._segments.append(np.ones(self._current_samples, dtype=np.float32) * 0.3)
        self._in_speech = False
        self._current_samples = 0

    def clear(self) -> None:
        self.cleared = True
        self._in_speech = False
        self._current_samples = 0
        self._segments.clear()

    def reset(self) -> None:
        self.clear()
        self.cleared = False


class _ScriptedKwsBackend:
    """Detects '小智小智' if marker ~0.5 appears in waveform, '退下退下' if marker ~0.8 appears."""

    def __init__(self) -> None:
        self.received_chunks: list[np.ndarray] = []
        self._pending: list[str] = []

    def accept_waveform(self, _sr: int, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        self.received_chunks.append(arr.copy())
        if np.any(np.isclose(arr, 0.50, atol=0.02)):
            self._pending.append("小智小智")
        if np.any(np.isclose(arr, 0.80, atol=0.02)):
            self._pending.append("退下退下")

    def decode(self) -> list[str]:
        out = list(self._pending)
        self._pending.clear()
        return out

    def input_finished(self) -> None:
        return None

    def reset_stream(self) -> None:
        self._pending.clear()


def test_state_machine_transitions_cooldown_and_timeout() -> None:
    sm = VoiceStateMachine(
        StateMachineConfig(cooldown_ms=1000, silence_timeout_s=2.0, active_wake_policy="refresh_timer")
    )
    wake = KwsMatch("小智小智", "wake", 1.5, 0.3, "小智小智")
    exit_kw = KwsMatch("退下退下", "exit", 1.8, 0.2, "退下退下")

    # Exit while IDLE -> ignored
    r0 = sm.handle_kws_match(exit_kw, pts_ms=100.0)
    assert sm.state == VoiceState.IDLE
    assert r0.events[0].event_type == "IGNORED_EXIT_IN_IDLE"

    # Wake -> ACTIVE
    r1 = sm.handle_kws_match(wake, pts_ms=500.0)
    assert sm.state == VoiceState.ACTIVE
    assert r1.events[0].event_type == "WAKE_DETECTED"

    # Immediate exit within cooldown (500 + 1000 = 1500) -> suppressed
    r2 = sm.handle_kws_match(exit_kw, pts_ms=900.0)
    assert sm.state == VoiceState.ACTIVE
    assert r2.events[0].event_type == "SUPPRESSED_BY_COOLDOWN"

    # Exit after cooldown -> IDLE + clear_vad=True
    r3 = sm.handle_kws_match(exit_kw, pts_ms=1600.0)
    assert sm.state == VoiceState.IDLE
    assert r3.clear_vad is True
    assert r3.events[0].event_type == "EXIT_DETECTED"

    # Silence timeout test
    sm.handle_kws_match(wake, pts_ms=3000.0)
    assert sm.state == VoiceState.ACTIVE
    assert sm.tick(pts_ms=4000.0, is_speech=False).events == []
    t_out = sm.tick(pts_ms=5100.0, is_speech=False)
    assert sm.state == VoiceState.IDLE
    assert t_out.clear_vad is True
    assert t_out.events[0].event_type == "SILENCE_TIMEOUT_EXIT"


def test_streaming_engine_vad_gated_preroll_and_embedded_exit_clears_vad(tmp_path: Path) -> None:
    vad_backend = _ScriptedVadBackend()
    kws_backend = _ScriptedKwsBackend()
    vad = VadAdapter(vad_backend, window_size=512)
    kws = KwsAdapter(kws_backend, _make_compiled_set(), sample_rate=16000)
    preproc = AudioPreprocessor(target_sample_rate=16000, hpf_enabled=False)
    sm = VoiceStateMachine(StateMachineConfig(cooldown_ms=500, silence_timeout_s=0.0))
    recorder = AudioEvidenceRecorder(
        clips_dir=tmp_path / "clips",
        run_id="test_run",
        combo_id="combo1",
        sample_rate=16000,
        pre_seconds=0.3,
        post_seconds=0.2,
        enabled=True,
    )
    engine = StreamingEngine(
        preprocessor=preproc,
        vad=vad,
        kws=kws,
        state_machine=sm,
        pipeline_mode="vad_gated",
        pre_roll_ms=300,
        sample_rate=16000,
        evidence_recorder=recorder,
        collect_asr_segments=True,
    )

    # Frame 0 (0..100ms): quiet pre-roll containing subtle wake onset marker 0.10 (< 0.2 VAD thresh)
    f0 = AudioFrame(np.full(1600, 0.10, dtype=np.float32), 16000, pts_ms=0.0, eof=False)
    # Frame 1 (100..200ms): speech triggers VAD (0.50 -> wake)
    f1 = AudioFrame(np.full(1600, 0.50, dtype=np.float32), 16000, pts_ms=100.0, eof=False)
    # Frame 2..7 (200..800ms): quiet gap past cooldown
    f_sil = [
        AudioFrame(np.zeros(1600, dtype=np.float32), 16000, pts_ms=200.0 + i * 100.0, eof=False)
        for i in range(6)
    ]
    # Frame 8 (800..900ms): embedded exit marker 0.80 inside continuous speech even if VAD has trailing audio
    f_exit = AudioFrame(np.full(1600, 0.80, dtype=np.float32), 16000, pts_ms=800.0, eof=False)
    # Frame 9 (900..1000ms): trailing syllable "吧" (0.30) + EOF -> MUST NOT emit ASR segment after exit!
    f_tail = AudioFrame(np.full(1600, 0.30, dtype=np.float32), 16000, pts_ms=900.0, eof=True)

    summary = engine.run_frames([f0, f1, *f_sil, f_exit, f_tail], sample_id="utt_1")
    event_types = [e.event_type for e in summary.events]
    assert "WAKE_DETECTED" in event_types
    assert "EXIT_DETECTED" in event_types
    assert sm.state == VoiceState.IDLE
    assert vad_backend.cleared is True

    # Verify pre-roll (0.10 samples from f0) was delivered to KWS when VAD triggered on f1
    all_kws_audio = np.concatenate(kws_backend.received_chunks)
    assert np.any(np.isclose(all_kws_audio, 0.10, atol=1e-4))

    # Verify evidence clips were flushed (both WAKE and EXIT near EOF!)
    assert len(summary.evidence_paths) == 2
    for clip_p in summary.evidence_paths:
        arr, sr = read_wav_float32(clip_p)
        assert sr == 16000
        assert arr.size > 0
