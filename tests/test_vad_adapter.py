"""Tests for VadAdapter exact window_size remainder buffering and clear/flush."""

import numpy as np

from voice_cmd.engines.vad import VadAdapter


class _RecordingVadBackend:
    def __init__(self, speech_on_window: int = 2) -> None:
        self.accepted_lengths: list[int] = []
        self.speech_on_window = speech_on_window
        self._segments: list[np.ndarray] = []
        self.cleared = False
        self.flushed = False

    def accept_waveform(self, samples: np.ndarray) -> None:
        self.accepted_lengths.append(int(samples.shape[0]))
        if len(self.accepted_lengths) == self.speech_on_window:
            self._segments.append(np.ones(1600, dtype=np.float32))

    def is_speech_detected(self) -> bool:
        return len(self.accepted_lengths) >= self.speech_on_window

    def pop_segments(self) -> list[np.ndarray]:
        out = list(self._segments)
        self._segments.clear()
        return out

    def flush(self) -> None:
        self.flushed = True

    def clear(self) -> None:
        self.cleared = True
        self._segments.clear()

    def reset(self) -> None:
        self.accepted_lengths.clear()
        self._segments.clear()
        self.cleared = False
        self.flushed = False


def test_vad_adapter_aligns_100ms_frames_to_512_and_256_windows() -> None:
    backend_512 = _RecordingVadBackend(speech_on_window=2)
    adapter = VadAdapter(backend_512, window_size=512)

    # 1600 samples -> 3 * 512 = 1536 consumed, 64 remainder
    res1 = adapter.process(np.zeros(1600, dtype=np.float32), eof=False)
    assert backend_512.accepted_lengths == [512, 512, 512]
    assert res1.is_speech is True
    assert res1.speech_just_started is True
    assert len(res1.segments) == 1

    # Next 1600 + 64 remainder = 1664 -> 3 * 512 = 1536 consumed, 128 remainder
    res2 = adapter.process(np.zeros(1600, dtype=np.float32), eof=False)
    assert backend_512.accepted_lengths == [512] * 6
    assert res2.is_speech is True
    assert res2.speech_just_started is False

    # EOF pads remaining 128 -> 1 more 512 window and calls flush
    adapter.process(np.empty(0, dtype=np.float32), eof=True)
    assert backend_512.accepted_lengths == [512] * 7
    assert backend_512.flushed is True

    # TEN VAD window_size=256 check
    backend_256 = _RecordingVadBackend(speech_on_window=1)
    adapter_256 = VadAdapter(backend_256, window_size=256)
    adapter_256.process(np.zeros(1600, dtype=np.float32), eof=False)
    # 1600 // 256 == 6 windows (1536 samples)
    assert backend_256.accepted_lengths == [256] * 6

    adapter_256.clear()
    assert backend_256.cleared is True
