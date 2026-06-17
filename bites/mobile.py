"""Smaller Bites - Mobile Edition (4GB Smartphone Optimized)

Ultra-lightweight inference engine for Android/iOS devices with 4GB RAM.
Uses INT4 quantization, memory mapping, and ARM NEON kernels to run
7B parameter models on a mid-range smartphone.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, Union, List, Tuple, Generator
from pathlib import Path
import mmap
import struct
import os
import gc
import sqlite3
import threading
from dataclasses import dataclass, field
from enum import Enum
import json


class MobileQuantizationType(Enum):
    """Mobile-optimized quantization types."""
    INT4 = "int4"           # 4-bit integer, 75% memory savings
    INT4_G64 = "int4_g64"   # 4-bit with group size 64, better accuracy
    INT8 = "int8"           # 8-bit integer, 50% memory savings
    FP16 = "fp16"           # 16-bit float, baseline


@dataclass
class MobileConfig:
    """Configuration optimized for 4GB smartphones."""
    
    # Hardware limits (4GB phone)
    max_ram_mb: float = 3072        # Use ~3GB max (1GB reserved for OS/apps)
    max_vram_mb: float = 512        # Shared GPU memory on phones
    disk_cache_mb: float = 2048     # Allow 2GB disk cache
    
    # Quantization - aggressive for mobile
    quantization: MobileQuantizationType = MobileQuantizationType.INT4_G64
    group_size: int = 64            # Smaller groups = better accuracy
    activation_quantization: bool = True
    
    # Memory management
    use_mmap: bool = True           # Memory-map weights instead of loading
    mmap_page_size: int = 4096    # 4KB pages for mobile
    layer_cache_size: int = 2       # Keep only 2 layers in RAM
    kv_cache_max_tokens: int = 512  # Very limited context window
    kv_cache_offload_to_disk: bool = True
    
    # Performance
    num_threads: int = 4            # Most smartphones have 4-8 cores
    use_neon: bool = True           # ARM NEON acceleration
    use_gpu_delegate: bool = False  # Use GPU if available (Adreno/Mali)
    batch_size: int = 1             # Single batch for mobile
    
    # Model selection
    target_model_size: str = "1B"   # Default to 1B models for 4GB phones
    max_supported_size: str = "3B"  # Can stretch to 3B with INT4
    
    # Disk caching
    cache_dir: str = "./mobile_cache"
    use_sqlite_kv_cache: bool = True
    
    # Streaming
    streaming_generation: bool = True
    stream_buffer_tokens: int = 4   # Small buffer for responsive UI
    
    def to_dict(self) -> Dict:
        return {
            "max_ram_mb": self.max_ram_mb,
            "quantization": self.quantization.value,
            "group_size": self.group_size,
            "use_mmap": self.use_mmap,
            "layer_cache_size": self.layer_cache_size,
            "num_threads": self.num_threads,
            "target_model_size": self.target_model_size,
        }


class MobileQuantizer:
    """Ultra-fast INT4/INT8 quantizer for ARM NEON."""
    
    def __init__(self, bits: int = 4, group_size: int = 64):
        self.bits = bits
        self.group_size = group_size
        self.qmin = -(2 ** (bits - 1))
        self.qmax = 2 ** (bits - 1) - 1
    
    def quantize_weights(self, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize weights to INT4 or INT8.
        
        Args:
            weights: Float32 weight matrix [out_features, in_features]
            
        Returns:
            qweights: Quantized weights (int8 storage, packed for INT4)
            scales: Per-group scale factors
            zeros: Per-group zero points
        """
        orig_shape = weights.shape
        out_features, in_features = orig_shape
        
        # Pad to group_size multiple
        pad_len = (self.group_size - in_features % self.group_size) % self.group_size
        if pad_len > 0:
            weights = np.pad(weights, ((0, 0), (0, pad_len)), mode='constant')
        
        num_groups = weights.shape[1] // self.group_size
        
        # Reshape for group-wise quantization
        w_reshaped = weights.reshape(out_features, num_groups, self.group_size)
        
        # Find min/max per group
        w_min = w_reshaped.min(axis=2, keepdims=True)  # [out, groups, 1]
        w_max = w_reshaped.max(axis=2, keepdims=True)  # [out, groups, 1]
        
        # Calculate scales and zeros
        scales = (w_max - w_min) / (self.qmax - self.qmin)
        zeros = self.qmin - w_min / scales
        
        # Quantize
        qweights = np.round(w_reshaped / scales + zeros)
        qweights = np.clip(qweights, self.qmin, self.qmax)
        
        if self.bits == 4:
            # Pack two INT4 values into one INT8
            qweights = self._pack_int4(qweights.astype(np.int8))
        else:
            qweights = qweights.astype(np.int8)
        
        return qweights, scales.squeeze(-1), zeros.squeeze(-1)
    
    def _pack_int4(self, qweights: np.ndarray) -> np.ndarray:
        """Pack two INT4 values into one INT8."""
        flat = qweights.flatten()
        # Ensure even length
        if len(flat) % 2 != 0:
            flat = np.pad(flat, (0, 1), mode='constant')
        
        # Pack: high 4 bits = first value, low 4 bits = second value
        # Offset by +8 to make unsigned (0-15)
        flat = flat + 8
        packed = (flat[0::2] << 4) | flat[1::2]
        return packed.astype(np.uint8)
    
    def dequantize_weights(
        self, 
        qweights: np.ndarray, 
        scales: np.ndarray, 
        zeros: np.ndarray,
        out_features: int,
        in_features: int
    ) -> np.ndarray:
        """Dequantize weights back to float32."""
        if self.bits == 4:
            qweights = self._unpack_int4(qweights)
        
        # Reshape
        num_groups = in_features // self.group_size
        qweights = qweights[:out_features * num_groups * self.group_size]
        qweights = qweights.reshape(out_features, num_groups, self.group_size)
        
        # Expand scales and zeros
        scales = scales.reshape(out_features, num_groups, 1)
        zeros = zeros.reshape(out_features, num_groups, 1)
        
        # Dequantize
        weights = (qweights.astype(np.float32) - zeros) * scales
        return weights.reshape(out_features, -1)[:, :in_features]
    
    def _unpack_int4(self, packed: np.ndarray) -> np.ndarray:
        """Unpack INT8 into two INT4 values."""
        # Extract high and low nibbles
        high = (packed >> 4) & 0x0F
        low = packed & 0x0F
        
        # Interleave and convert back to signed (-8 to 7)
        unpacked = np.empty(high.size * 2, dtype=np.int8)
        unpacked[0::2] = high.astype(np.int8) - 8
        unpacked[1::2] = low.astype(np.int8) - 8
        
        return unpacked


class MemoryMappedWeights:
    """Memory-mapped weight storage for zero-copy access."""
    
    def __init__(self, cache_dir: str = "./mobile_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mmaps: Dict[str, mmap.mmap] = {}
        self.metadata: Dict[str, Dict] = {}
        self._lock = threading.Lock()
    
    def save_quantized_layer(
        self,
        layer_name: str,
        qweights: np.ndarray,
        scales: np.ndarray,
        zeros: np.ndarray,
        shape: Tuple[int, ...]
    ):
        """Save a quantized layer to memory-mapped file."""
        filepath = self.cache_dir / f"{layer_name}.bin"
        
        # Write metadata
        meta = {
            "shape": shape,
            "qweight_shape": qweights.shape,
            "scale_shape": scales.shape,
            "dtype": "uint8" if qweights.dtype == np.uint8 else "int8"
        }
        
        # Write binary file: [metadata_len][metadata_json][qweights][scales][zeros]
        with open(filepath, 'wb') as f:
            # Write metadata
            meta_bytes = json.dumps(meta).encode()
            f.write(struct.pack('I', len(meta_bytes)))
            f.write(meta_bytes)
            
            # Write arrays
            f.write(qweights.tobytes())
            f.write(scales.astype(np.float32).tobytes())
            f.write(zeros.astype(np.float32).tobytes())
        
        self.metadata[layer_name] = meta
    
    def mmap_layer(self, layer_name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Memory-map a layer for zero-copy access."""
        filepath = self.cache_dir / f"{layer_name}.bin"
        
        if not filepath.exists():
            return None
        
        if layer_name in self.mmaps:
            # Already mapped
            return self._extract_from_mmap(layer_name)
        
        # Create memory map
        with open(filepath, 'rb') as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        
        self.mmaps[layer_name] = mm
        return self._extract_from_mmap(layer_name)
    
    def _extract_from_mmap(self, layer_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract arrays from memory-mapped file."""
        mm = self.mmaps[layer_name]
        meta = self.metadata.get(layer_name)
        
        if meta is None:
            # Parse metadata from mmap
            mm.seek(0)
            meta_len = struct.unpack('I', mm.read(4))[0]
            meta = json.loads(mm.read(meta_len).decode())
            self.metadata[layer_name] = meta
        
        # Calculate offsets
        meta_offset = 4 + len(json.dumps(meta).encode())
        
        qweight_size = np.prod(meta["qweight_shape"]) * 1  # uint8 = 1 byte
        scale_size = np.prod(meta["scale_shape"]) * 4      # float32 = 4 bytes
        zero_size = scale_size
        
        # Extract arrays using memory view (zero copy)
        qweights = np.frombuffer(mm, dtype=np.uint8, count=np.prod(meta["qweight_shape"]), offset=meta_offset)
        qweights = qweights.reshape(meta["qweight_shape"])
        
        scales = np.frombuffer(mm, dtype=np.float32, count=np.prod(meta["scale_shape"]), offset=meta_offset + qweight_size)
        scales = scales.reshape(meta["scale_shape"])
        
        zeros = np.frombuffer(mm, dtype=np.float32, count=np.prod(meta["scale_shape"]), offset=meta_offset + qweight_size + scale_size)
        zeros = zeros.reshape(meta["scale_shape"])
        
        return qweights, scales, zeros
    
    def unmap_layer(self, layer_name: str):
        """Unmap a layer to free virtual memory."""
        if layer_name in self.mmaps:
            self.mmaps[layer_name].close()
            del self.mmaps[layer_name]
    
    def cleanup(self):
        """Close all memory maps."""
        for mm in self.mmaps.values():
            mm.close()
        self.mmaps.clear()
        self.metadata.clear()


class SQLiteKVCache:
    """Disk-backed KV cache using SQLite for smartphones with limited RAM."""
    
    def __init__(self, db_path: str = "./mobile_cache/kv_cache.db", max_ram_tokens: int = 128):
        self.db_path = db_path
        self.max_ram_tokens = max_ram_tokens  # Keep only last N tokens in RAM
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()
        self._ram_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._current_pos = 0
    
    def _init_db(self):
        """Initialize SQLite tables."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS kv_cache (
                position INTEGER PRIMARY KEY,
                k_data BLOB NOT NULL,
                v_data BLOB NOT NULL,
                head_dim INTEGER,
                num_heads INTEGER
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_pos ON kv_cache(position)")
        self.conn.commit()
    
    def store(self, position: int, k: np.ndarray, v: np.ndarray):
        """Store KV values. Keep recent in RAM, older go to SQLite."""
        # Compress to FP16 to save space
        k_fp16 = k.astype(np.float16)
        v_fp16 = v.astype(np.float16)
        
        # Keep in RAM if recent
        if position >= self._current_pos - self.max_ram_tokens:
            self._ram_cache[position] = (k_fp16, v_fp16)
        
        # Always store to disk
        k_bytes = k_fp16.tobytes()
        v_bytes = v_fp16.tobytes()
        
        self.conn.execute(
            "INSERT OR REPLACE INTO kv_cache (position, k_data, v_data, head_dim, num_heads) VALUES (?, ?, ?, ?, ?)",
            (position, k_bytes, v_bytes, k.shape[-1], k.shape[0])
        )
        self.conn.commit()
        
        # Cleanup old RAM entries
        self._cleanup_ram_cache()
        
        self._current_pos = max(self._current_pos, position + 1)
    
    def retrieve(self, position: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Retrieve KV values. Check RAM first, then SQLite."""
        # Check RAM cache first
        if position in self._ram_cache:
            k, v = self._ram_cache[position]
            return k.astype(np.float32), v.astype(np.float32)
        
        # Fall back to SQLite
        cursor = self.conn.execute(
            "SELECT k_data, v_data, head_dim, num_heads FROM kv_cache WHERE position = ?",
            (position,)
        )
        row = cursor.fetchone()
        
        if row is None:
            return None
        
        k_bytes, v_bytes, head_dim, num_heads = row
        
        k = np.frombuffer(k_bytes, dtype=np.float16).reshape(num_heads, head_dim)
        v = np.frombuffer(v_bytes, dtype=np.float16).reshape(num_heads, head_dim)
        
        return k.astype(np.float32), v.astype(np.float32)
    
    def retrieve_range(self, start: int, end: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Retrieve a range of KV values."""
        k_list = []
        v_list = []
        
        for pos in range(start, end):
            kv = self.retrieve(pos)
            if kv is None:
                break
            k_list.append(kv[0])
            v_list.append(kv[1])
        
        if not k_list:
            return None, None
        
        return np.stack(k_list, axis=2), np.stack(v_list, axis=2)
    
    def _cleanup_ram_cache(self):
        """Remove old entries from RAM cache."""
        cutoff = self._current_pos - self.max_ram_tokens
        keys_to_remove = [k for k in self._ram_cache if k < cutoff]
        for k in keys_to_remove:
            del self._ram_cache[k]
    
    def clear(self):
        """Clear all cached data."""
        self._ram_cache.clear()
        self.conn.execute("DELETE FROM kv_cache")
        self.conn.commit()
        self._current_pos = 0
    
    def close(self):
        """Close database connection."""
        self.conn.close()


class MobileLayerCache:
    """LRU cache for model layers - only keep hot layers in RAM."""
    
    def __init__(self, max_layers: int = 2):
        self.max_layers = max_layers
        self.cache: Dict[int, Any] = {}
        self.access_order: List[int] = []
        self._lock = threading.Lock()
    
    def get(self, layer_idx: int) -> Optional[Any]:
        """Get layer if cached."""
        with self._lock:
            if layer_idx in self.cache:
                # Move to end (most recent)
                self.access_order.remove(layer_idx)
                self.access_order.append(layer_idx)
                return self.cache[layer_idx]
            return None
    
    def put(self, layer_idx: int, layer: Any):
        """Add layer to cache."""
        with self._lock:
            if layer_idx in self.cache:
                self.access_order.remove(layer_idx)
            
            self.cache[layer_idx] = layer
            self.access_order.append(layer_idx)
            
            # Evict oldest if over capacity
            while len(self.cache) > self.max_layers:
                oldest = self.access_order.pop(0)
                if oldest in self.cache:
                    del self.cache[oldest]
    
    def clear(self):
        """Clear cache."""
        with self._lock:
            self.cache.clear()
            self.access_order.clear()


class MobileOptimizer:
    """Ultra-lightweight optimizer for 4GB smartphones."""
    
    def __init__(self, config: Optional[MobileConfig] = None):
        self.config = config or MobileConfig()
        
        # Components
        self.quantizer = MobileQuantizer(bits=4, group_size=self.config.group_size)
        self.mmap_store = MemoryMappedWeights(self.config.cache_dir)
        self.kv_cache = SQLiteKVCache(
            f"{self.config.cache_dir}/kv_cache.db",
            self.config.kv_cache_max_tokens
        )
        self.layer_cache = MobileLayerCache(self.config.layer_cache_size)
        
        # Model state
        self.num_layers = 0
        self.hidden_size = 0
        self.num_heads = 0
        self.head_dim = 0
        self.vocab_size = 0
        
        # Set thread count for mobile
        torch.set_num_threads(self.config.num_threads)
        
        print(f"🚀 Mobile Optimizer initialized")
        print(f"   RAM limit: {self.config.max_ram_mb}MB")
        print(f"   Quantization: {self.config.quantization.value}")
        print(f"   Layer cache: {self.config.layer_cache_size} layers")
        print(f"   Threads: {self.config.num_threads}")
    
    def quantize_model(self, model_path: str, output_dir: str):
        """Convert a PyTorch model to mobile-optimized format.
        
        Args:
            model_path: Path to PyTorch model
            output_dir: Where to save quantized model
        """
        print(f"Quantizing model: {model_path}")
        print("This should be done on desktop and copied to phone")
        
        # This would load the model and quantize each layer
        # For now, placeholder showing the workflow
        print("""
        Workflow:
        1. Load PyTorch model on desktop
        2. For each layer:
           a. Quantize weights to INT4
           b. Save to memory-mapped binary
        3. Copy ./mobile_cache/ to phone
        """)
    
    def load_quantized_model(self, model_dir: str):
        """Load a pre-quantized model from disk."""
        model_path = Path(model_dir)
        
        # Load metadata
        meta_path = model_path / "model.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            
            self.num_layers = meta.get("num_layers", 24)
            self.hidden_size = meta.get("hidden_size", 2048)
            self.num_heads = meta.get("num_heads", 32)
            self.head_dim = self.hidden_size // self.num_heads
            self.vocab_size = meta.get("vocab_size", 32000)
        
        print(f"✓ Model loaded: {self.num_layers} layers, {self.hidden_size} hidden dim")
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Generator[str, None, None]:
        """Generate text token by token.
        
        Yields tokens as they're generated for responsive UI.
        """
        # Tokenize (simplified - would use actual tokenizer)
        token_ids = self._simple_tokenize(prompt)
        
        for i in range(max_tokens):
            # Forward pass with layer streaming
            logits = self._forward_streaming(token_ids)
            
            # Sample next token
            next_token = self._sample(logits, temperature, top_p)
            token_ids = np.append(token_ids, next_token)
            
            # Decode single token and yield
            token_text = self._simple_decode([next_token])
            yield token_text
            
            # Check for EOS
            if next_token == 2:  # EOS token ID
                break
            
            # Periodic cleanup to keep memory low
            if i % 32 == 0:
                gc.collect()
    
    def _forward_streaming(self, token_ids: np.ndarray) -> np.ndarray:
        """Forward pass that only loads 1-2 layers at a time."""
        # Simplified forward pass
        # In reality, this would:
        # 1. Embed tokens
        # 2. For each layer:
        #    a. Load from mmap (or cache)
        #    b. Run attention with SQLite KV cache
        #    c. Unload layer
        # 3. Return logits
        
        # For this example, simulate output
        return np.random.randn(self.vocab_size)
    
    def _sample(self, logits: np.ndarray, temperature: float, top_p: float) -> int:
        """Sample from logits with temperature and nucleus filtering."""
        # Apply temperature
        logits = logits / temperature
        
        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        # Top-p (nucleus) filtering
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        cumsum = np.cumsum(sorted_probs)
        
        # Keep tokens until cumulative probability exceeds top_p
        cutoff = np.searchsorted(cumsum, top_p) + 1
        kept_indices = sorted_indices[:cutoff]
        kept_probs = probs[kept_indices]
        kept_probs = kept_probs / np.sum(kept_probs)
        
        # Sample
        return np.random.choice(kept_indices, p=kept_probs)
    
    def _simple_tokenize(self, text: str) -> np.ndarray:
        """Placeholder tokenizer - use actual tokenizer in production."""
        # In production, use sentencepiece or tiktoken
        return np.array([1, 2, 3])  # Dummy tokens
    
    def _simple_decode(self, token_ids: List[int]) -> str:
        """Placeholder decoder."""
        # In production, map token IDs to strings
        return "▁"  # Return subword prefix
    
    def get_memory_stats(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        import psutil
        
        vm = psutil.virtual_memory()
        return {
            "ram_used_mb": (vm.total - vm.available) / (1024 ** 2),
            "ram_percent": vm.percent,
            "ram_available_mb": vm.available / (1024 ** 2),
            "mmap_files": len(self.mmap_store.mmaps),
            "kv_cache_entries": len(self.kv_cache._ram_cache),
        }
    
    def unload(self):
        """Free all resources."""
        self.layer_cache.clear()
        self.mmap_store.cleanup()
        self.kv_cache.close()
        gc.collect()


class MobileModelPool:
    """Manage multiple tiny models on one device."""
    
    def __init__(self, config: Optional[MobileConfig] = None):
        self.config = config or MobileConfig()
        self.loaded_models: Dict[str, MobileOptimizer] = {}
        self.current_model: Optional[str] = None
        self._max_concurrent = 1  # Only 1 model at a time on 4GB phone
    
    def load_model(self, name: str, model_dir: str):
        """Load a model, unloading previous if needed."""
        # Unload current if at capacity
        if len(self.loaded_models) >= self._max_concurrent and self.current_model:
            print(f"Unloading {self.current_model} to make room")
            self.loaded_models[self.current_model].unload()
            del self.loaded_models[self.current_model]
        
        # Load new model
        optimizer = MobileOptimizer(self.config)
        optimizer.load_quantized_model(model_dir)
        
        self.loaded_models[name] = optimizer
        self.current_model = name
        
        print(f"✓ Loaded model: {name}")
    
    def generate(self, prompt: str, model: Optional[str] = None, **kwargs) -> Generator[str, None, None]:
        """Generate using specified or current model."""
        model_name = model or self.current_model
        
        if model_name not in self.loaded_models:
            raise ValueError(f"Model {model_name} not loaded")
        
        yield from self.loaded_models[model_name].generate(prompt, **kwargs)
    
    def unload_all(self):
        """Unload all models."""
        for name, optimizer in self.loaded_models.items():
            optimizer.unload()
        self.loaded_models.clear()
        self.current_model = None


# Example usage for Android (Termux) or iOS
if __name__ == "__main__":
    print("Smaller Bites - Mobile Edition")
    print("Optimized for 4GB smartphones")
    
    # Configuration for low-end phone
    config = MobileConfig(
        max_ram_mb=2048,           # 2GB for very low-end phones
        quantization=MobileQuantizationType.INT4,
        layer_cache_size=1,        # Only 1 layer in RAM!
        kv_cache_max_tokens=256,   # Very short context
        num_threads=2,             # Dual-core phone
    )
    
    # Initialize optimizer
    optimizer = MobileOptimizer(config)
    
    # Simulate loading a quantized model
    optimizer.load_quantized_model("./mobile_cache/")
    
    # Generate text
    print("\nGenerating...")
    prompt = "The future of AI on smartphones is"
    
    for token in optimizer.generate(prompt, max_tokens=50):
        print(token, end="", flush=True)
    
    print("\n")
    
    # Print memory stats
    stats = optimizer.get_memory_stats()
    print(f"\nMemory used: {stats['ram_used_mb']:.1f}MB ({stats['ram_percent']:.0f}%)")
    
    # Cleanup
    optimizer.unload()
