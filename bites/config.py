"""Configuration classes for Smaller Bites."""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List


@dataclass
class OffloadConfig:
    """Configuration for layer offloading strategies."""
    
    # Layer distribution
    gpu_layers: int = 0  # Number of layers to keep on GPU
    cpu_layers: int = 0  # Number of layers in CPU RAM
    disk_layers: str = "auto"  # "auto" or specific number
    
    # Memory thresholds
    vram_threshold_mb: float = 500  # Switch to offloading when VRAM below this
    ram_threshold_mb: float = 1000  # Switch to disk when RAM below this
    
    # Prefetching
    prefetch_next_layers: int = 2  # How many future layers to preload
    prefetch_queue_size: int = 3  # Size of prefetch queue
    
    # Pinning
    pin_first_layers: int = 5  # Always keep first N layers in VRAM
    pin_last_layers: int = 2   # Always keep last N layers in VRAM
    
    # Adaptive offloading
    adaptive_offload: bool = True  # Dynamically adjust based on usage
    profile_layers: bool = True    # Profile layer compute time


@dataclass
class QuantizationConfig:
    """Configuration for quantization strategies."""
    
    # Quantization type
    type: str = "auto"  # "none", "q4_k_m", "q5_k_m", "q8_0", "gptq", "awq", "dynamic"
    
    # Dynamic quantization thresholds
    dynamic_precision: bool = True
    full_precision_layers: int = 5  # Keep first N layers at FP16/FP32
    
    # Group size for quantization
    group_size: int = 128
    
    # Activation-aware quantization
    act_quantization: bool = True
    act_group_size: int = 64


@dataclass
class KVCacheConfig:
    """Configuration for KV cache compression."""
    
    enabled: bool = True
    compression_ratio: float = 0.1  # Target 10% of original size
    quantization_bits: int = 4     # 4-bit KV cache
    
    # Sliding window for long contexts
    max_cache_length: int = 8192
    sliding_window: int = 4096
    
    # Eviction strategy
    eviction_strategy: str = "lru"  # "lru", "streaming", "attention_score"


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding."""
    
    enabled: bool = True
    draft_model: Optional[str] = None  # Auto-selected if None
    
    # Speculation parameters
    num_draft_tokens: int = 5      # Draft model generates this many ahead
    draft_temperature: float = 1.0  # Higher = more diverse, Lower = more accurate
    
    # Verification
    strict_verification: bool = False  # If True, only accept exact matches
    acceptance_threshold: float = 0.8  # Accept if confidence > threshold


@dataclass
class OptimizerConfig:
    """Main configuration class for Smaller Bites Optimizer."""
    
    # Hardware limits
    max_vram_gb: Optional[float] = None
    max_ram_gb: Optional[float] = None
    max_disk_gb: Optional[float] = None
    
    # Device selection
    device: str = "auto"  # "auto", "cuda", "cpu", "mps"
    
    # Sub-configs
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    kv_cache: KVCacheConfig = field(default_factory=KVCacheConfig)
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    
    # Performance tuning
    compile_model: bool = True  # Use torch.compile
    use_flash_attn: bool = True
    enable_fused_ops: bool = True
    
    # Memory management
    aggressive_gc: bool = True  # Aggressive garbage collection
    memory_fraction: float = 0.9  # Use 90% of available memory
    
    # Profiling
    profile_memory: bool = False
    profile_compute: bool = False
    log_level: str = "INFO"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "max_vram_gb": self.max_vram_gb,
            "max_ram_gb": self.max_ram_gb,
            "max_disk_gb": self.max_disk_gb,
            "device": self.device,
            "offload": self.offload.__dict__,
            "quantization": self.quantization.__dict__,
            "kv_cache": self.kv_cache.__dict__,
            "speculative": self.speculative.__dict__,
            "compile_model": self.compile_model,
            "use_flash_attn": self.use_flash_attn,
            "memory_fraction": self.memory_fraction,
        }
