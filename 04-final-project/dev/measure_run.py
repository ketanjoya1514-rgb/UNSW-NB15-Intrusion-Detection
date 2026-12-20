"""
Course: AI in Cybersecurity - Final Project (packet analysis pipeline)

dev/measure_run.py - local efficiency check (NOT uploaded). Runs main.py in this process, exactly with the grading
arguments, then prints wall time, CPU time, CPU use (CPU time / wall time), packets per second and peak memory.
Windows only for the memory number (uses GetProcessMemoryInfo).

Usage (from the StudentTemplates folder):
    ..\\venv312\\Scripts\\python.exe ..\\dev\\measure_run.py --input <csv> --policies ..\\policy.yaml --output <dir>
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_memory_mb() -> float:
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return float("nan")
    return counters.PeakWorkingSetSize / 2**20


if __name__ == "__main__":
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    sys.path.insert(0, os.getcwd())
    import main  # noqa: E402  (imports pandas/numpy too, so their cost is counted)
    code = main.main(sys.argv[1:])
    wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    packets = json.loads((output / "run_metadata.json").read_text())["packets"]
    print(f"exit {code} | {packets} packets | wall {wall:.2f}s | cpu {cpu:.2f}s | cpu use {cpu / wall:.0%} of one core | "
          f"{packets / wall:,.0f} packets/s | peak memory {peak_memory_mb():.0f} MB")
