"""Process query, launch, monitoring, and lifecycle manager for OSCL."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    """Represents OS process metadata details."""

    pid: int
    name: str
    username: str
    status: str
    cpu_percent: float
    memory_mb: float


class ProcessManager:
    """List, find, monitor, and kill system processes."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"

    def list_processes(self) -> list[ProcessInfo]:
        """List currently running system processes."""
        processes: list[ProcessInfo] = []

        try:
            import psutil

            for proc in psutil.process_iter(["pid", "name", "username", "status", "memory_info"]):
                try:
                    info = proc.info
                    mem_mb = (info["memory_info"].rss / (1024 * 1024)) if info["memory_info"] else 0.0
                    processes.append(
                        ProcessInfo(
                            pid=info["pid"],
                            name=info["name"] or "unknown",
                            username=info["username"] or "system",
                            status=info["status"] or "running",
                            cpu_percent=0.0,
                            memory_mb=round(mem_mb, 2),
                        )
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except ImportError:
            # Fallback using tasklist on Windows
            if self._is_windows:
                try:
                    res = subprocess.run(["tasklist", "/FO", "CSV"], capture_output=True, text=True, check=False)
                    for line in res.stdout.strip().split("\n")[1:]:
                        parts = [p.strip('"') for p in line.split(",")]
                        if len(parts) >= 2:
                            try:
                                processes.append(
                                    ProcessInfo(
                                        pid=int(parts[1]),
                                        name=parts[0],
                                        username="unknown",
                                        status="running",
                                        cpu_percent=0.0,
                                        memory_mb=0.0,
                                    )
                                )
                            except ValueError:
                                continue
                except Exception:
                    pass

        return processes

    def find_process(self, name: str) -> list[ProcessInfo]:
        """Find processes matching a given name query."""
        name_lower = name.lower()
        return [p for p in self.list_processes() if name_lower in p.name.lower()]

    def kill_process(self, pid: int) -> bool:
        """Terminate a running process by its PID."""
        try:
            import psutil

            proc = psutil.Process(pid)
            proc.kill()
            return True
        except ImportError:
            if self._is_windows:
                try:
                    res = subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
                    return res.returncode == 0
                except Exception:
                    pass
            else:
                try:
                    os.kill(pid, 9)
                    return True
                except Exception:
                    pass
        except Exception:
            pass
        return False

    def restart_process(self, pid: int) -> bool:
        """Kill and restart a process (simulated fallback or querying executable path)."""
        try:
            import psutil

            proc = psutil.Process(pid)
            exe = proc.exe()
            cmd = proc.cmdline()
            proc.kill()
            subprocess.Popen(cmd or [exe])
            return True
        except Exception:
            return False
