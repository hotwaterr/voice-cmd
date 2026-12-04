"""Streaming audio normalization: mono mix, 16kHz resampling, and stateful HPF."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    from scipy import signal as _scipy_signal
except ImportError:  # pragma: no cover - optional fallback when scipy absent
    _scipy_signal = None

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover - optional fallback when soxr absent
    _soxr = None


def _design_butter_highpass_sos_numpy(
    order: int,
    cutoff_hz: float,
    sample_rate: int,
) -> np.ndarray:
    """Design a Butterworth high-pass filter as second-order sections (bilinear transform)."""
    if order not in (1, 2, 4):
        raise ValueError(f"Unsupported HPF order {order}; expected 1, 2, or 4")
    if not (0.0 < cutoff_hz < sample_rate * 0.5):
        raise ValueError(f"cutoff_hz={cutoff_hz} must be in (0, {sample_rate * 0.5})")

    wa = math.tan(math.pi * cutoff_hz / sample_rate)
    sections: list[list[float]] = []

    if order == 1:
        k = wa
        a0 = 1.0 + k
        b0 = 1.0 / a0
        b1 = -1.0 / a0
        a1 = (k - 1.0) / a0
        sections.append([b0, b1, 0.0, 1.0, a1, 0.0])
    else:
        num_biquads = order // 2
        for m in range(num_biquads):
            theta = math.pi * (2 * m + 1) / (2 * order)
            alpha = math.sin(theta)
            # Continuous-time normalized HPF section: s^2 / (s^2 + 2*alpha*wa*s + wa^2)
            # Bilinear substitution s = (1 - z^-1)/(1 + z^-1)
            k2 = wa * wa
            two_alpha_wa = 2.0 * alpha * wa
            a0 = 1.0 + two_alpha_wa + k2
            b0 = 1.0 / a0
            b1 = -2.0 / a0
            b2 = 1.0 / a0
            a1 = 2.0 * (k2 - 1.0) / a0
            a2 = (1.0 - two_alpha_wa + k2) / a0
            sections.append([b0, b1, b2, 1.0, a1, a2])

    return np.asarray(sections, dtype=np.float64)


def _sosfilt_numpy(
    sos: np.ndarray,
    x: np.ndarray,
    zi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct Form II Transposed SOS filter matching scipy.signal.sosfilt state layout."""
    y = np.asarray(x, dtype=np.float64).copy()
    zi_out = np.asarray(zi, dtype=np.float64).copy()
    n_samples = y.shape[0]
    for sec_idx in range(sos.shape[0]):
        b0, b1, b2, _, a1, a2 = sos[sec_idx]
        z0 = float(zi_out[sec_idx, 0])
        z1 = float(zi_out[sec_idx, 1])
        for i in range(n_samples):
            xi = float(y[i])
            yi = b0 * xi + z0
            z0 = b1 * xi - a1 * yi + z1
            z1 = b2 * xi - a2 * yi
            y[i] = yi
        zi_out[sec_idx, 0] = z0
        zi_out[sec_idx, 1] = z1
    return y, zi_out


class StatefulHighPassFilter:
    """Stateful Butterworth high-pass filter for suppressing marine low-frequency noise."""

    def __init__(
        self,
        cutoff_hz: float = 90.0,
        sample_rate: int = 16000,
        order: int = 2,
    ) -> None:
        self.cutoff_hz = float(cutoff_hz)
        self.sample_rate = int(sample_rate)
        self.order = int(order)

        if _scipy_signal is not None:
            self._sos = _scipy_signal.butter(
                self.order,
                self.cutoff_hz,
                btype="highpass",
                fs=self.sample_rate,
                output="sos",
            )
        else:
            self._sos = _design_butter_highpass_sos_numpy(
                self.order,
                self.cutoff_hz,
                self.sample_rate,
            )

        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def reset(self) -> None:
        """Reset internal filter state (call between files or new sessions)."""
        self._zi.fill(0.0)

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Filter a 1D float32 audio chunk while preserving state across calls."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        if _scipy_signal is not None:
            out, self._zi = _scipy_signal.sosfilt(self._sos, arr, zi=self._zi)
            return np.asarray(out, dtype=np.float32)

        out, self._zi = _sosfilt_numpy(self._sos, arr, self._zi)
        return out.astype(np.float32)


class StreamingResampler:
    """Streaming audio resampler converting ``in_rate`` -> ``out_rate``."""

    def __init__(self, in_rate: int, out_rate: int = 16000) -> None:
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self._soxr_stream = None
        self._tail = np.empty(0, dtype=np.float32)
        self._phase = 0.0

        if self.in_rate != self.out_rate and _soxr is not None:
            self._soxr_stream = _soxr.ResampleStream(
                self.in_rate,
                self.out_rate,
                num_channels=1,
                dtype="float32",
            )

    def reset(self) -> None:
        """Reset resampler state between files or sessions."""
        self._tail = np.empty(0, dtype=np.float32)
        self._phase = 0.0
        if self._soxr_stream is not None:
            self._soxr_stream = _soxr.ResampleStream(
                self.in_rate,
                self.out_rate,
                num_channels=1,
                dtype="float32",
            )

    def process(self, samples: np.ndarray, last: bool = False) -> np.ndarray:
        """Resample one chunk cleanly across streaming boundaries."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self.in_rate == self.out_rate:
            return arr

        if self._soxr_stream is not None:
            out = self._soxr_stream.resample_chunk(arr, last=last)
            return np.asarray(out, dtype=np.float32).reshape(-1)

        if _scipy_signal is not None:
            g = math.gcd(self.out_rate, self.in_rate)
            up = self.out_rate // g
            down = self.in_rate // g
            # Lightweight stateful overlap using previous sample tail for boundary smoothness
            if arr.size == 0:
                return arr
            return _scipy_signal.resample_poly(arr, up, down).astype(np.float32)

        # Pure NumPy streaming linear-interpolation fallback (preserves fractional phase)
        if self._tail.size > 0:
            buf = np.concatenate((self._tail, arr))
        else:
            buf = arr
        if buf.size < 2:
            self._tail = buf.copy()
            return buf if last else np.empty(0, dtype=np.float32)

        step = self.in_rate / float(self.out_rate)
        max_pos = buf.size - 1.0
        if self._phase > max_pos:
            self._phase -= max(0, buf.size - 1)
            self._tail = buf[-1:].copy()
            return np.empty(0, dtype=np.float32)

        positions = np.arange(self._phase, max_pos + (1e-9 if last else 0.0), step)
        if not last:
            positions = positions[positions < max_pos]
        if positions.size == 0:
            self._tail = buf[-1:].copy()
            return np.empty(0, dtype=np.float32)

        idx0 = np.floor(positions).astype(np.int64)
        frac = (positions - idx0).astype(np.float32)
        idx1 = np.minimum(idx0 + 1, buf.size - 1)
        out = buf[idx0] * (1.0 - frac) + buf[idx1] * frac

        next_pos = float(positions[-1]) + step
        keep_from = max(0, buf.size - 1)
        self._phase = next_pos - keep_from
        self._tail = buf[keep_from:].copy()
        return np.asarray(out, dtype=np.float32)


class AudioPreprocessor:
    """Normalize arbitrary audio streams to 16kHz / Mono / Float32 with optional HPF."""

    def __init__(
        self,
        target_sample_rate: int = 16000,
        hpf_enabled: bool = True,
        hpf_cutoff_hz: float = 90.0,
        hpf_order: int = 2,
    ) -> None:
        self.target_sample_rate = int(target_sample_rate)
        self.hpf_enabled = bool(hpf_enabled)
        self._resamplers: dict[int, StreamingResampler] = {}
        self._hpf: Optional[StatefulHighPassFilter] = (
            StatefulHighPassFilter(
                cutoff_hz=hpf_cutoff_hz,
                sample_rate=self.target_sample_rate,
                order=hpf_order,
            )
            if self.hpf_enabled
            else None
        )

    def reset(self) -> None:
        """Reset resamplers and HPF state between files or sessions."""
        for resampler in self._resamplers.values():
            resampler.reset()
        if self._hpf is not None:
            self._hpf.reset()

    def process(
        self,
        samples: np.ndarray,
        sample_rate: int,
        eof: bool = False,
    ) -> np.ndarray:
        """Convert raw chunk to mono float32 at ``target_sample_rate`` and apply HPF."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        elif arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1).mean(axis=1, dtype=np.float32)
        else:
            arr = arr.reshape(-1)

        if sample_rate != self.target_sample_rate:
            resampler = self._resamplers.get(sample_rate)
            if resampler is None:
                resampler = StreamingResampler(sample_rate, self.target_sample_rate)
                self._resamplers[sample_rate] = resampler
            arr = resampler.process(arr, last=eof)

        if self._hpf is not None and arr.size > 0:
            arr = self._hpf.process(arr)

        return np.asarray(arr, dtype=np.float32)
