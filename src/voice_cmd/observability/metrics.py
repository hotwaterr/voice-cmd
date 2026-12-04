"""CPU RTF and peak resident-memory (RSS) monitoring utilities."""

from __future__ import annotations

import os
import sys

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover
    _psutil = None


def get_current_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) in MiB cross-platform."""
    if _psutil is not None:
        return _psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            h_proc = kernel32.GetCurrentProcess()

            get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_mem is None:
                get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            get_mem.restype = wintypes.BOOL

            ok = get_mem(h_proc, ctypes.byref(counters), counters.cb)
            if ok:
                return counters.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0

    # Linux /proc/self/status fallback (for RK3588 minimal env)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return 0.0


class ResourceMonitor:
    """Tracks pure inference time, audio duration, RTF, and peak RSS."""

    def __init__(self) -> None:
        self.total_audio_s = 0.0
        self.total_infer_time_s = 0.0
        self.peak_rss_mb = get_current_rss_mb()

    def record(self, audio_s: float, infer_time_s: float, rss_mb: float | None = None) -> None:
        self.total_audio_s += float(audio_s)
        self.total_infer_time_s += float(infer_time_s)
        current_rss = rss_mb if rss_mb is not None else get_current_rss_mb()
        if current_rss > self.peak_rss_mb:
            self.peak_rss_mb = current_rss

    @property
    def rtf(self) -> float:
        return (
            self.total_infer_time_s / self.total_audio_s
            if self.total_audio_s > 0
            else 0.0
        )
