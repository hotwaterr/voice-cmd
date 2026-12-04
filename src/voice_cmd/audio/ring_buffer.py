"""Fixed-capacity float32 ring buffer for pre-roll and evidence capture."""

from __future__ import annotations

import numpy as np


class FloatRingBuffer:
    """Circular buffer storing the most recent ``capacity_samples`` float32 samples."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError(f"capacity_samples must be > 0, got {capacity_samples}")
        self._capacity = int(capacity_samples)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._write_pos = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        """Reset buffered sample count to zero."""
        self._write_pos = 0
        self._size = 0
        self._buf.fill(0.0)

    def append(self, samples: np.ndarray) -> None:
        """Append 1D float32 samples, overwriting oldest data if capacity exceeded."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = int(arr.shape[0])
        if n == 0:
            return
        if n >= self._capacity:
            self._buf[:] = arr[-self._capacity :]
            self._write_pos = 0
            self._size = self._capacity
            return

        first_part = min(n, self._capacity - self._write_pos)
        self._buf[self._write_pos : self._write_pos + first_part] = arr[:first_part]
        remainder = n - first_part
        if remainder > 0:
            self._buf[:remainder] = arr[first_part:]
        self._write_pos = (self._write_pos + n) % self._capacity
        self._size = min(self._capacity, self._size + n)

    def snapshot(self) -> np.ndarray:
        """Return buffered samples in chronological order as a contiguous float32 array."""
        if self._size == 0:
            return np.empty(0, dtype=np.float32)
        if self._size < self._capacity:
            return self._buf[: self._size].copy()
        if self._write_pos == 0:
            return self._buf.copy()
        return np.concatenate(
            (self._buf[self._write_pos :], self._buf[: self._write_pos])
        ).astype(np.float32, copy=False)
