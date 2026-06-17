"""Memory and performance profiling utilities for Smaller Bites."""

import torch
import psutil
import time
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class MemorySnapshot:
    """Snapshot of memory usage at a point in time."""
    timestamp: float = field(default_factory=time.time)
    vram_allocated_mb: float = 0.0
    vram_reserved_mb: float = 0.0
    ram_used_mb: float = 0.0
    ram_available_mb: float = 0.0


class MemoryProfiler:
    """Tracks memory usage over time for profiling and debugging."""

    def __init__(self, track_history: bool = True, max_history: int = 100):
        self.track_history = track_history
        self.max_history = max_history
        self._history: list[MemorySnapshot] = []
        self._start_time = time.time()

    def snapshot(self) -> MemorySnapshot:
        """Take a current memory snapshot."""
        snap = MemorySnapshot()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            snap.vram_allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            snap.vram_reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)

        vm = psutil.virtual_memory()
        snap.ram_used_mb = vm.used / (1024 ** 2)
        snap.ram_available_mb = vm.available / (1024 ** 2)

        if self.track_history:
            self._history.append(snap)
            if len(self._history) > self.max_history:
                self._history.pop(0)

        return snap

    def get_stats(self) -> Dict[str, Any]:
        """Get current memory statistics."""
        snap = self.snapshot()

        stats = {
            "vram_allocated_mb": snap.vram_allocated_mb,
            "vram_reserved_mb": snap.vram_reserved_mb,
            "ram_used_mb": snap.ram_used_mb,
            "ram_available_mb": snap.ram_available_mb,
            "uptime_seconds": time.time() - self._start_time,
        }

        if self._history:
            peak_vram = max(h.vram_allocated_mb for h in self._history)
            peak_ram = max(h.ram_used_mb for h in self._history)
            stats["peak_vram_mb"] = peak_vram
            stats["peak_ram_mb"] = peak_ram

        return stats

    def reset(self):
        """Reset profiler history."""
        self._history.clear()
        self._start_time = time.time()
