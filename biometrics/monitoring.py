"""Lightweight thread-safe performance and latency telemetry collector."""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List
import numpy as np


class PerformanceMonitor:
    def __init__(self, max_samples: int = 500) -> None:
        self._lock = threading.Lock()
        self._start_time = time.time()
        self._max_samples = max_samples
        self._timings: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))
        self._counters: Dict[str, int] = defaultdict(int)
        self._model_load_times: Dict[str, float] = {}

    def record_latency(self, stage: str, elapsed_ms: float) -> None:
        with self._lock:
            self._timings[stage].append(float(elapsed_ms))

    def record_model_load(self, model_name: str, elapsed_ms: float) -> None:
        with self._lock:
            self._model_load_times[model_name] = round(float(elapsed_ms), 2)

    def inc(self, counter: str, by: int = 1) -> None:
        with self._lock:
            self._counters[counter] += by

    def _memory_snapshot(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"pid": os.getpid()}
        try:
            import psutil  # type: ignore
            proc = psutil.Process(os.getpid())
            mem = proc.memory_info()
            info["rss_mb"] = round(mem.rss / (1024 * 1024), 2)
            info["cpu_percent"] = proc.cpu_percent(interval=None)
        except Exception:
            # Windows fallback via ctypes if psutil isn't installed
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                    info["rss_mb"] = round(pmc.WorkingSetSize / (1024 * 1024), 2)
                    info["peak_rss_mb"] = round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
            except Exception:
                pass
        return info

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            latency_summary: Dict[str, Dict[str, Any]] = {}
            for stage, values in sorted(self._timings.items()):
                if not values:
                    continue
                arr = np.asarray(values, dtype=np.float64)
                latency_summary[stage] = {
                    "count": int(arr.size),
                    "mean_ms": round(float(arr.mean()), 2),
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "max_ms": round(float(arr.max()), 2),
                }
            counters = dict(self._counters)
            loads = dict(self._model_load_times)

        return {
            "uptime_sec": round(time.time() - self._start_time, 1),
            "memory": self._memory_snapshot(),
            "model_load_times_ms": loads,
            "latencies": latency_summary,
            "counters": counters,
        }


monitor = PerformanceMonitor()
