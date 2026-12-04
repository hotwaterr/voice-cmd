"""Tests for FloatRingBuffer, stateful HPF, streaming resampling, and WAV I/O."""

from pathlib import Path

import numpy as np

from voice_cmd.audio.preprocess import AudioPreprocessor, StatefulHighPassFilter
from voice_cmd.audio.ring_buffer import FloatRingBuffer
from voice_cmd.audio.source import WavStreamAudioSource
from voice_cmd.audio.wav_io import get_wav_info, read_wav_float32, write_wav_int16


def test_ring_buffer_wraparound_and_clear() -> None:
    rb = FloatRingBuffer(5)
    rb.append(np.array([1, 2, 3], dtype=np.float32))
    np.testing.assert_allclose(rb.snapshot(), [1, 2, 3])

    rb.append(np.array([4, 5, 6, 7], dtype=np.float32))
    assert len(rb) == 5
    np.testing.assert_allclose(rb.snapshot(), [3, 4, 5, 6, 7])

    rb.append(np.array([10, 11, 12, 13, 14, 15], dtype=np.float32))
    np.testing.assert_allclose(rb.snapshot(), [11, 12, 13, 14, 15])

    rb.clear()
    assert len(rb) == 0
    assert rb.snapshot().size == 0


def test_stateful_hpf_attenuates_low_freq_and_is_chunk_continuous() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr  # 1.0s
    low_50hz = 0.5 * np.sin(2.0 * np.pi * 50.0 * t)
    high_1khz = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)

    hpf_whole = StatefulHighPassFilter(cutoff_hz=90.0, sample_rate=sr, order=2)
    filtered_low = hpf_whole.process(low_50hz)
    hpf_whole.reset()
    filtered_high = hpf_whole.process(high_1khz)

    # Check steady-state portion (after initial 0.2s transient)
    rms_low_in = float(np.sqrt(np.mean(low_50hz[3200:] ** 2)))
    rms_low_out = float(np.sqrt(np.mean(filtered_low[3200:] ** 2)))
    rms_high_in = float(np.sqrt(np.mean(high_1khz[3200:] ** 2)))
    rms_high_out = float(np.sqrt(np.mean(filtered_high[3200:] ** 2)))

    assert rms_low_out < rms_low_in * 0.35
    assert rms_high_out > rms_high_in * 0.90

    # Chunk-by-chunk stateful filtering must match whole-signal filtering closely
    mixed = (low_50hz + high_1khz).astype(np.float32)
    hpf_whole.reset()
    ref = hpf_whole.process(mixed)

    hpf_chunk = StatefulHighPassFilter(cutoff_hz=90.0, sample_rate=sr, order=2)
    chunks = [hpf_chunk.process(mixed[i : i + 1600]) for i in range(0, mixed.size, 1600)]
    chunked = np.concatenate(chunks)
    np.testing.assert_allclose(chunked, ref, atol=1e-5)


def test_preprocessor_stereo_and_48khz_to_16khz_and_wav_roundtrip(tmp_path: Path) -> None:
    sr_in = 48000
    dur_s = 0.5
    t = np.arange(int(sr_in * dur_s), dtype=np.float32) / sr_in
    mono = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([mono, mono], axis=1)

    pre = AudioPreprocessor(target_sample_rate=16000, hpf_enabled=False)
    out = pre.process(stereo, sample_rate=sr_in, eof=True)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert 7800 <= out.size <= 8100

    wav_path = tmp_path / "test_16k.wav"
    write_wav_int16(wav_path, out, sample_rate=16000)
    info = get_wav_info(wav_path)
    assert info.sample_rate == 16000
    assert info.channels == 1

    loaded, loaded_sr = read_wav_float32(wav_path)
    assert loaded_sr == 16000
    np.testing.assert_allclose(loaded, out, atol=1e-3)

    src = WavStreamAudioSource(wav_path, frame_duration_ms=100)
    frames = list(src)
    assert len(frames) >= 4
    assert frames[-1].eof is True
    assert all(not f.eof for f in frames[:-1])
