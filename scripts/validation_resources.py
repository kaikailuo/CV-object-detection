"""Read-only Windows experiment telemetry; no process or system setting changes."""

import argparse
import ctypes as c
import json
import os
import platform
import time
import winreg
from ctypes import wintypes as w
from datetime import UTC, datetime
from pathlib import Path


class Entry(c.Structure):
    _fields_ = [
        ("size", w.DWORD),
        ("usage", w.DWORD),
        ("pid", w.DWORD),
        ("heap", c.c_size_t),
        ("module", w.DWORD),
        ("threads", w.DWORD),
        ("parent", w.DWORD),
        ("priority", w.LONG),
        ("flags", w.DWORD),
        ("name", w.WCHAR * 260),
    ]


class Memory(c.Structure):
    _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
        (name, c.c_ulonglong)
        for name in (
            "total_phys",
            "avail_phys",
            "total_page",
            "avail_page",
            "total_virtual",
            "avail_virtual",
            "avail_extended",
        )
    ]


class ProcessMemory(c.Structure):
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
        (name, c.c_size_t)
        for name in (
            "peak_rss",
            "rss",
            "peak_paged",
            "paged",
            "peak_nonpaged",
            "nonpaged",
            "pagefile",
            "peak_pagefile",
        )
    ]


kernel = c.WinDLL("kernel32", use_last_error=True)
kernel.CreateToolhelp32Snapshot.argtypes = [w.DWORD, w.DWORD]
kernel.CreateToolhelp32Snapshot.restype = w.HANDLE
kernel.Process32FirstW.argtypes = [w.HANDLE, c.POINTER(Entry)]
kernel.Process32NextW.argtypes = [w.HANDLE, c.POINTER(Entry)]
kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
kernel.OpenProcess.restype = w.HANDLE
kernel.CloseHandle.argtypes = [w.HANDLE]
kernel.GetProcessTimes.argtypes = [w.HANDLE] + [c.POINTER(w.FILETIME)] * 4
kernel.GetSystemTimes.argtypes = [c.POINTER(w.FILETIME)] * 3
psapi = c.WinDLL("psapi", use_last_error=True)
psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(ProcessMemory), w.DWORD]


def ticks(t):
    return (t.dwHighDateTime << 32) | t.dwLowDateTime


def snapshot():
    mem = Memory(length=c.sizeof(Memory))
    memory_ok = bool(kernel.GlobalMemoryStatusEx(c.byref(mem)))
    ts = [w.FILETIME() for _ in range(3)]
    system_ok = bool(kernel.GetSystemTimes(*(c.byref(t) for t in ts)))
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    entry = Entry(size=c.sizeof(Entry))
    processes = {}
    try:
        ok = kernel.Process32FirstW(handle, c.byref(entry))
        while ok:
            p = {"name": entry.name, "parent": entry.parent, "threads": entry.threads}
            ph = kernel.OpenProcess(0x410, False, entry.pid)
            if ph:
                try:
                    times = [w.FILETIME() for _ in range(4)]
                    if kernel.GetProcessTimes(ph, *(c.byref(t) for t in times)):
                        p["cpu_seconds"] = (ticks(times[2]) + ticks(times[3])) / 1e7
                        p["created_ticks"] = ticks(times[0])
                    pm = ProcessMemory(cb=c.sizeof(ProcessMemory))
                    if psapi.GetProcessMemoryInfo(ph, c.byref(pm), pm.cb):
                        p.update(rss_bytes=pm.rss, peak_rss_bytes=pm.peak_rss)
                finally:
                    kernel.CloseHandle(ph)
            processes[str(entry.pid)] = p
            ok = kernel.Process32NextW(handle, c.byref(entry))
    finally:
        kernel.CloseHandle(handle)
    return {
        "utc": datetime.now(UTC).isoformat(),
        "monotonic": time.perf_counter(),
        "memory": {
            "total_bytes": mem.total_phys,
            "available_bytes": mem.avail_phys,
            "load_percent": mem.load,
        }
        if memory_ok
        else None,
        "system_ticks": [ticks(t) for t in ts] if system_ok else None,
        "processes": processes,
    }


def compare(before, after):
    elapsed = after["monotonic"] - before["monotonic"]
    active = []
    for pid, p in after["processes"].items():
        old = before["processes"].get(pid, {})
        if "cpu_seconds" in p and "cpu_seconds" in old:
            if p.get("created_ticks") != old.get("created_ticks"):
                continue
            seconds = p["cpu_seconds"] - old["cpu_seconds"]
            if seconds > 0.01:
                active.append(
                    {
                        "pid": int(pid),
                        **p,
                        "delta_cpu_seconds": seconds,
                        "cpu_one_core_percent": 100 * seconds / elapsed,
                    }
                )
    system = None
    if before["system_ticks"] and after["system_ticks"]:
        idle, kern, user = [
            a - b for a, b in zip(after["system_ticks"], before["system_ticks"], strict=True)
        ]
        system = 100 * (1 - idle / max(1, kern + user))
    return {
        "elapsed_seconds": elapsed,
        "system_cpu_percent": system,
        "active_processes": sorted(active, key=lambda p: -p["delta_cpu_seconds"]),
    }


def environment():
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "pid": os.getpid(),
        "memory": snapshot()["memory"],
        "CIM": "Unavailable in sandbox; native read-only APIs",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2)
    args = parser.parse_args()
    before = snapshot()
    time.sleep(args.seconds)
    after = snapshot()
    value = {
        "environment": environment(),
        "before": before,
        "after": after,
        "delta": compare(before, after),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "environment": value["environment"],
                "system_cpu_percent": value["delta"]["system_cpu_percent"],
                "top_active_processes": value["delta"]["active_processes"][:5],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
