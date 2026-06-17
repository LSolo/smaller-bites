"""Memory management components for Smaller Bites."""

import torch
import numpy as np
from typing import Optional, Dict, List, Tuple, Any
import psutil
import threading
from dataclasses import dataclass
from collections import OrderedDict


@dataclass
class MemoryStats:
    """Memory usage statistics."""
    vram_used_mb: float = 0.0
    vram_free_mb: float = 0.0
    ram_used_mb: float = 0.0
    ram_free_mb: float = 0.0
    swap_used_mb: float = 0.0
    
    @property
    def vram_utilization(self) -> float:
        """VRAM utilization as percentage."""
        total = self.vram_used_mb + self.vram_free_mb
        if total == 0:
            return 0.0
        return (self.vram_used_mb / total) * 100
    
    @property
    def ram_utilization(self) -> float:
        """RAM utilization as percentage."""
        total = self.ram_used_mb + self.ram_free_mb
        if total == 0:
            return 0.0
        return (self.ram_used_mb / total) * 100


class VRAMPool:
    """Manages GPU VRAM allocation for layers and tensors."""
    
    def __init__(self, total_mb: float, reserved_mb: float = 512):
        self.total_mb = total_mb
        self.reserved_mb = reserved_mb
        self.available_mb = total_mb - reserved_mb
        self.allocated_mb = 0.0
        
        # Track allocations
        self.allocations: Dict[str, float] = {}
        self._lock = threading.Lock()
        
    def allocate(self, name: str, size_mb: float) -> bool:
        """Attempt to allocate memory. Returns True if successful."""
        with self._lock:
            if self.allocated_mb + size_mb > self.available_mb:
                return False
            
            self.allocations[name] = size_mb
            self.allocated_mb += size_mb
            return True
    
    def free(self, name: str):
        """Free allocated memory by name."""
        with self._lock:
            if name in self.allocations:
                self.allocated_mb -= self.allocations[name]
                del self.allocations[name]
    
    def get_stats(self) -> MemoryStats:
        """Get current memory statistics."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / (1024**2)
            reserved = torch.cuda.memory_reserved() / (1024**2)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
            
            return MemoryStats(
                vram_used_mb=allocated,
                vram_free_mb=total - reserved,
            )
        return MemoryStats()
    
    def defragment(self):
        """Defragment VRAM by clearing cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def get_available_mb(self) -> float:
        """Get currently available VRAM in MB."""
        return self.available_mb - self.allocated_mb


class LayerOffloader:
    """Manages layer offloading between GPU, CPU, and disk."""
    
    def __init__(
        self,
        max_vram_mb: float,
        max_ram_mb: float,
        strategy: str = "layer_streaming",
        cache_dir: Optional[str] = None
    ):
        self.max_vram_mb = max_vram_mb
        self.max_ram_mb = max_ram_mb
        self.strategy = strategy
        self.cache_dir = cache_dir
        
        # Track layer locations
        self.layer_locations: Dict[int, str] = {}  # layer_idx -> "gpu"|"cpu"|"disk"
        self.layer_tensors: Dict[int, torch.nn.Module] = {}
        
        # LRU cache for recently used layers
        self._lru_cache: OrderedDict[int, None] = OrderedDict()
        self._cache_lock = threading.Lock()
        
        # Stats
        self.offload_count = 0
        self.load_count = 0
        
    def should_offload(self, layer_idx: int) -> bool:
        """Determine if a layer should be offloaded based on strategy."""
        if self.strategy == "none":
            return False
        
        # Simple strategy: if we're over VRAM limit, offload
        current_vram = self._estimate_vram_usage()
        return current_vram > self.max_vram_mb * 0.8
    
    def _estimate_vram_usage(self) -> float:
        """Estimate current VRAM usage."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**2)
        return 0.0
    
    def load_layer(self, layer_idx: int) -> torch.nn.Module:
        """Load a layer from wherever it's stored to GPU."""
        with self._cache_lock:
            self.load_count += 1
            
            if layer_idx not in self.layer_tensors:
                # Load from disk or CPU
                layer = self._load_from_storage(layer_idx)
                self.layer_tensors[layer_idx] = layer
            else:
                layer = self.layer_tensors[layer_idx]
            
            # Move to GPU
            layer = layer.to("cuda")
            
            # Update LRU
            self._lru_cache.move_to_end(layer_idx)
            self.layer_locations[layer_idx] = "gpu"
            
            return layer
    
    def unload_layer(self, layer_idx: int):
        """Unload a layer from GPU to lower storage tier."""
        with self._cache_lock:
            if layer_idx not in self.layer_tensors:
                return
            
            self.offload_count += 1
            layer = self.layer_tensors[layer_idx]
            
            # Decide where to offload
            if self._should_keep_in_ram():
                layer = layer.to("cpu")
                self.layer_locations[layer_idx] = "cpu"
            else:
                self._save_to_disk(layer_idx, layer)
                del self.layer_tensors[layer_idx]
                self.layer_locations[layer_idx] = "disk"
            
            # Update LRU
            self._lru_cache[layer_idx] = None
            
            # Clean up old layers if needed
            self._evict_if_needed()
    
    def _should_keep_in_ram(self) -> bool:
        """Check if we should keep offloaded layers in RAM vs disk."""
        vm = psutil.virtual_memory()
        return vm.available > self.max_ram_mb * 1024 * 1024 * 0.2
    
    def _evict_if_needed(self):
        """Evict oldest layers from cache if over limit."""
        max_cache_size = 10  # Keep last 10 layers
        
        while len(self._lru_cache) > max_cache_size:
            oldest_idx = next(iter(self._lru_cache))
            self._lru_cache.popitem(last=False)
            
            if oldest_idx in self.layer_tensors:
                if self.layer_locations.get(oldest_idx) == "cpu":
                    self._save_to_disk(oldest_idx, self.layer_tensors[oldest_idx])
                del self.layer_tensors[oldest_idx]
    
    def _load_from_storage(self, layer_idx: int) -> torch.nn.Module:
        """Load layer from disk cache."""
        # Implementation would load from disk
        # For now, placeholder
        raise NotImplementedError("Disk loading not yet implemented")
    
    def _save_to_disk(self, layer_idx: int, layer: torch.nn.Module):
        """Save layer to disk cache."""
        # Implementation would save to disk
        pass
    
    def clear_cache(self):
        """Clear all cached layers."""
        with self._cache_lock:
            self.layer_tensors.clear()
            self._lru_cache.clear()
            self.layer_locations.clear()


class KVCacheManager:
    """Manages KV cache with compression and eviction."""
    
    def __init__(
        self,
        compression_ratio: float = 0.1,
        quantization_bits: int = 4,
        max_length: int = 8192,
        sliding_window: int = 4096
    ):
        self.compression_ratio = compression_ratio
        self.quantization_bits = quantization_bits
        self.max_length = max_length
        self.sliding_window = sliding_window
        
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.cache_length = 0
        
    def init_cache(self, batch_size: int, num_heads: int, head_dim: int):
        """Initialize KV cache."""
        compressed_dim = int(head_dim * self.compression_ratio)
        
        self.k_cache = torch.zeros(
            batch_size, num_heads, self.max_length, compressed_dim,
            dtype=torch.float16
        )
        self.v_cache = torch.zeros(
            batch_size, num_heads, self.max_length, compressed_dim,
            dtype=torch.float16
        )
        
        # Move to device if available
        if torch.cuda.is_available():
            self.k_cache = self.k_cache.cuda()
            self.v_cache = self.v_cache.cuda()
    
    def update(self, new_k: torch.Tensor, new_v: torch.Tensor, position: int):
        """Update cache with new KV values."""
        if self.k_cache is None:
            return new_k, new_v
        
        # Quantize new values
        new_k_compressed = self._quantize(new_k, self.quantization_bits)
        new_v_compressed = self._quantize(new_v, self.quantization_bits)
        
        # Store in cache
        seq_len = new_k_compressed.shape[2]
        self.k_cache[:, :, position:position+seq_len] = new_k_compressed
        self.v_cache[:, :, position:position+seq_len] = new_v_compressed
        
        self.cache_length = max(self.cache_length, position + seq_len)
        
        # Return dequantized values for immediate use
        k_dequant = self._dequantize(new_k_compressed)
        v_dequant = self._dequantize(new_v_compressed)
        
        return k_dequant, v_dequant
    
    def get_cache(self, start_pos: int, end_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve KV cache for given position range."""
        if self.k_cache is None:
            return None, None
        
        k = self.k_cache[:, :, start_pos:end_pos]
        v = self.v_cache[:, :, start_pos:end_pos]
        
        # Dequantize
        k = self._dequantize(k)
        v = self._dequantize(v)
        
        return k, v
    
    def _quantize(self, tensor: torch.Tensor, bits: int) -> torch.Tensor:
        """Simple quantization to reduce precision."""
        # Scale to 0-2^bits range
        min_val = tensor.min()
        max_val = tensor.max()
        
        if max_val == min_val:
            return torch.zeros_like(tensor, dtype=torch.float16)
        
        scale = (2 ** bits - 1) / (max_val - min_val)
        quantized = ((tensor - min_val) * scale).round()
        
        # Store as float16 for simplicity (could use int8/int4)
        return quantized.to(torch.float16)
    
    def _dequantize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Dequantize tensor back to float."""
        # For now, just convert back
        return tensor.float()
    
    def clear(self):
        """Clear the cache."""
        self.k_cache = None
        self.v_cache = None
        self.cache_length = 0
    
    def get_memory_usage_mb(self) -> float:
        """Get memory usage in MB."""
        if self.k_cache is None:
            return 0.0
        
        total_bytes = self.k_cache.numel() * self.k_cache.element_size()
        total_bytes += self.v_cache.numel() * self.v_cache.element_size()
        return total_bytes / (1024 ** 2)


class MemoryProfiler:
    """Profiles memory usage during inference."""
    
    def __init__(self):
        self.measurements: List[Dict[str, Any]] = []
        self._peak_vram = 0.0
        self._peak_ram = 0.0
    
    def record(self, label: str):
        """Record a memory snapshot with label."""
        stats = {
            "label": label,
            "timestamp": torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None,
        }
        
        # VRAM
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            vram_used = torch.cuda.memory_allocated() / (1024**2)
            self._peak_vram = max(self._peak_vram, vram_used)
            stats["vram_mb"] = vram_used
        
        # RAM
        vm = psutil.virtual_memory()
        ram_used = (vm.total - vm.available) / (1024**2)
        self._peak_ram = max(self._peak_ram, ram_used)
        stats["ram_mb"] = ram_used
        
        self.measurements.append(stats)
    
    def get_stats(self) -> Dict[str, float]:
        """Get profiling statistics."""
        return {
            "peak_vram_mb": self._peak_vram,
            "peak_ram_mb": self._peak_ram,
            "num_measurements": len(self.measurements),
        }
    
    def print_report(self):
        """Print a formatted report."""
        print("\n=== Memory Profile ===")
        print(f"Peak VRAM: {self._peak_vram:.2f} MB")
        print(f"Peak RAM: {self._peak_ram:.2f} MB")
        print(f"Measurements: {len(self.measurements)}")
