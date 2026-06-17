"""Concurrent async I/O utilities for prefetching model shards."""

import asyncio
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Any, Dict
from pathlib import Path
import pickle
import io


class AsyncFileReader:
    """Thread-based async file reader that overlaps disk I/O with compute.
    
    Uses a prefetch queue and worker threads to load model shards in the
    background while the main thread continues computation.
    """
    
    def __init__(self, max_workers: int = 4, max_queue_size: int = 8):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.max_queue_size = max_queue_size
        self._pending: Dict[str, asyncio.Future] = {}
        self._completed: Dict[str, Any] = {}
        self._lock = threading.RLock()
    
    def submit(self, key: str, read_fn: Callable[[], Any]) -> None:
        """Submit a read operation for a given key."""
        future = self.executor.submit(self._read_and_store, key, read_fn)
        with self._lock:
            self._pending[key] = future
    
    def _read_and_store(self, key: str, read_fn: Callable[[], Any]):
        """Internal: execute read and store result."""
        try:
            result = read_fn()
            with self._lock:
                self._completed[key] = result
                self._pending.pop(key, None)
        except Exception as e:
            with self._lock:
                self._completed[key] = e
                self._pending.pop(key, None)
    
    def get(self, key: str, timeout: float = 0.0) -> Optional[Any]:
        """Get a prefetched result if ready. Returns None if not ready."""
        with self._lock:
            if key in self._completed:
                result = self._completed.pop(key)
                if isinstance(result, Exception):
                    raise result
                return result
        return None
    
    def get_blocking(self, key: str, timeout: Optional[float] = None) -> Any:
        """Wait for and retrieve a result. Raises if the read failed."""
        future = None
        with self._lock:
            if key in self._pending:
                future = self._pending[key]
        
        if future:
            try:
                future.result(timeout=timeout)
            except Exception:
                pass
        
        with self._lock:
            if key in self._completed:
                result = self._completed.pop(key)
                if isinstance(result, Exception):
                    raise result
                return result
        raise KeyError(f"No pending or completed read for key: {key}")
    
    def is_ready(self, key: str) -> bool:
        """Check if a read has completed."""
        with self._lock:
            return key in self._completed
    
    def cancel(self, key: str) -> bool:
        """Cancel a pending read. Returns True if cancelled."""
        with self._lock:
            if key in self._pending:
                future = self._pending[key]
                cancelled = future.cancel()
                if cancelled:
                    self._pending.pop(key, None)
                return cancelled
        return False
    
    def shutdown(self, wait: bool = True):
        """Shut down the executor."""
        self.executor.shutdown(wait=wait)
        with self._lock:
            self._pending.clear()
            self._completed.clear()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)


class ShardDiskCache:
    """Disk-based cache for model shards using pickle or safetensors format.
    
    Enables spilling large shards to disk and reading them back on demand.
    """
    
    def __init__(self, cache_dir: str, max_cache_gb: float = 10.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = int(max_cache_gb * 1024**3)
        self._size_tracker: Dict[str, int] = {}
    
    def _cache_path(self, key: str) -> Path:
        """Get filesystem path for a cached shard."""
        safe_key = key.replace('/', '_').replace('\\', '_')
        return self.cache_dir / f"{safe_key}.pkl"
    
    def put(self, key: str, obj: Any, serializer: str = 'pickle') -> None:
        """Serialize and store a shard to disk."""
        path = self._cache_path(key)
        
        if serializer == 'pickle':
            with open(path, 'wb') as f:
                pickle.dump(obj, f)
        elif serializer == 'safetensors':
            try:
                from safetensors.torch import save_file
                if isinstance(obj, dict):
                    save_file(obj, path.with_suffix('.safetensors'))
            except ImportError:
                # Fallback to pickle
                with open(path, 'wb') as f:
                    pickle.dump(obj, f)
        
        self._size_tracker[key] = path.stat().st_size
    
    def get(self, key: str) -> Optional[Any]:
        """Load a shard from disk cache."""
        path = self._cache_path(key)
        if not path.exists():
            return None
        
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def has(self, key: str) -> bool:
        """Check if a shard is cached."""
        return self._cache_path(key).exists()
    
    def evict(self, key: str) -> bool:
        """Remove a shard from the cache."""
        path = self._cache_path(key)
        if path.exists():
            path.unlink()
            self._size_tracker.pop(key, None)
            return True
        return False
    
    def cleanup(self, keep_keys: Optional[set] = None):
        """Evict all cached shards except those in keep_keys."""
        keep = keep_keys or set()
        for path in self.cache_dir.glob('*.pkl'):
            key = path.stem
            if key not in keep:
                path.unlink(missing_ok=True)
                self._size_tracker.pop(key, None)
    
    def total_size(self) -> int:
        """Total bytes stored in cache."""
        return sum(self._size_tracker.values())
