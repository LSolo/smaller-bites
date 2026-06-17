"""Smaller Bites - Main Optimizer Module

The Optimizer is the core class that wraps any LLM and applies
memory optimization techniques automatically.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Union, List
from pathlib import Path
import psutil
import gc
from dataclasses import dataclass, field
from enum import Enum

from .config import OptimizerConfig, OffloadConfig
from .memory import VRAMPool, LayerOffloader, KVCacheManager
from .quantization import GGUFLoader, GPTQQuantizer, DynamicQuantizer
from .stream import TokenStreamer, SpeculativeDecoder
from .adapters import BaseAdapter
from .utils.profilers import MemoryProfiler


class QuantizationType(Enum):
    NONE = "none"
    Q2_K = "q2_k"
    Q3_K_S = "q3_k_s"
    Q3_K_M = "q3_k_m"
    Q3_K_L = "q3_k_l"
    Q4_0 = "q4_0"
    Q4_1 = "q4_1"
    Q4_K_M = "q4_k_m"
    Q5_0 = "q5_0"
    Q5_1 = "q5_1"
    Q5_K_M = "q5_k_m"
    Q6_K = "q6_k"
    Q8_0 = "q8_0"
    GPTQ = "gptq"
    AWQ = "awq"
    DYNAMIC = "dynamic"
    IQ2_XXS = "iq2_xxs"
    IQ3_XXS = "iq3_xxs"
    IQ4_NL = "iq4_nl"
    MIXED = "mixed"


class OffloadStrategy(Enum):
    NONE = "none"
    CPU_FALLBACK = "cpu_fallback"
    LAYER_STREAMING = "layer_streaming"
    DISK_CACHE = "disk_cache"
    ADAPTIVE = "adaptive"


@dataclass
class OptimizationState:
    """Tracks current optimization state."""
    current_layer: int = 0
    total_layers: int = 0
    vram_used_mb: float = 0.0
    ram_used_mb: float = 0.0
    quantization_applied: bool = False
    offloading_active: bool = False
    speculative_active: bool = False
    kv_cache_compressed: bool = False


class Optimizer:
    """Main optimizer class for running large LLMs on small hardware.
    
    Usage:
        optimizer = Optimizer(
            model_name="meta-llama/Llama-3-70B",
            max_vram_gb=4,
            max_ram_gb=8,
            quantization="auto"
        )
        output = optimizer.generate("Hello world", max_new_tokens=100)
    """
    
    def __init__(
        self,
        model_name: str,
        max_vram_gb: Optional[float] = None,
        max_ram_gb: Optional[float] = None,
        quantization: Union[str, QuantizationType] = "auto",
        offload_strategy: Union[str, OffloadStrategy] = "layer_streaming",
        kv_cache_compression: bool = True,
        speculative_decoding: bool = True,
        draft_model: Optional[str] = None,
        config: Optional[OptimizerConfig] = None,
        device: str = "auto",
        backend: Optional[str] = None,  # "transformers", "llamacpp", "onnx", "ollama"
        **kwargs
    ):
        self.model_name = model_name
        self.backend = backend
        self.config = config or OptimizerConfig()
        
        # Auto-detect hardware limits
        self.max_vram = max_vram_gb or self._detect_vram()
        self.max_ram = max_ram_gb or self._detect_ram()
        self.device = self._resolve_device(device)
        
        # Parse quantization setting
        self.quantization = self._parse_quantization(quantization)
        self.offload_strategy = self._parse_offload(offload_strategy)
        
        # Feature flags
        self.kv_cache_compression = kv_cache_compression
        self.speculative_decoding = speculative_decoding
        self.draft_model_name = draft_model
        
        # Internal components
        self._model = None
        self._adapter: Optional[BaseAdapter] = None
        self._vram_pool: Optional[VRAMPool] = None
        self._offloader: Optional[LayerOffloader] = None
        self._kv_manager: Optional[KVCacheManager] = None
        self._speculative: Optional[SpeculativeDecoder] = None
        self._streamer: Optional[TokenStreamer] = None
        
        # State tracking
        self.state = OptimizationState()
        self._profiler = MemoryProfiler()
        
        # Load the model with optimizations
        self._load_model()
    
    def _detect_vram(self) -> float:
        """Detect available VRAM in GB."""
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return 0.0
    
    def _detect_ram(self) -> float:
        """Detect available RAM in GB."""
        return psutil.virtual_memory().available / (1024**3)
    
    def _resolve_device(self, device: str) -> str:
        """Resolve device string to actual device."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device
    
    def _parse_quantization(self, quant: Union[str, QuantizationType]) -> QuantizationType:
        """Parse quantization setting."""
        if isinstance(quant, QuantizationType):
            return quant
        if quant == "auto":
            # Auto-select based on available memory
            return self._auto_select_quantization()
        try:
            return QuantizationType(quant.lower())
        except ValueError:
            raise ValueError(f"Unknown quantization type: {quant}")
    
    def _auto_select_quantization(self) -> QuantizationType:
        """Automatically select best quantization for hardware."""
        total_memory = self.max_vram + self.max_ram * 0.5  # RAM is slower
        
        if total_memory < 4:
            return QuantizationType.Q4_K_M
        elif total_memory < 8:
            return QuantizationType.Q5_K_M
        elif total_memory < 16:
            return QuantizationType.Q8_0
        elif total_memory < 32:
            return QuantizationType.GPTQ
        return QuantizationType.DYNAMIC
    
    def _parse_offload(self, offload: Union[str, OffloadStrategy]) -> OffloadStrategy:
        """Parse offload strategy."""
        if isinstance(offload, OffloadStrategy):
            return offload
        try:
            return OffloadStrategy(offload.lower())
        except ValueError:
            raise ValueError(f"Unknown offload strategy: {offload}")
    
    def _load_model(self):
        """Load and optimize the model."""
        print(f"[SB] Loading {self.model_name}")
        print(f"   Hardware: {self.max_vram:.1f}GB VRAM, {self.max_ram:.1f}GB RAM")
        print(f"   Device: {self.device}")
        print(f"   Quantization: {self.quantization.value}")
        print(f"   Offload: {self.offload_strategy.value}")
        
        # Determine backend
        backend = (self.backend or "auto").lower()
        if backend == "auto":
            if self.model_name.startswith("ollama://") or self.model_name.startswith("ollama:"):
                backend = "ollama"
            elif self.model_name.endswith(".gguf"):
                backend = "llamacpp"
            elif self.model_name.endswith(".onnx"):
                backend = "onnx"
            else:
                backend = "transformers"
        
        # Route to correct adapter
        if backend == "ollama":
            from .adapters import OllamaAdapter
            # Strip prefix if present
            model_name = self.model_name.replace("ollama://", "").replace("ollama:", "")
            self._adapter = OllamaAdapter(
                model_name=model_name,
                device=self.device,
            )
            # Disable unsupported optimizations for Ollama
            print(f"   WARNING  Ollama backend: disabling layer offloading, KV compression, speculative decoding")
            self._offloader = None
            self._vram_pool = None
            self._kv_manager = None
            self._speculative = None
            
        elif backend == "llamacpp":
            from .adapters import LlamaCppAdapter
            self._adapter = LlamaCppAdapter(
                model_path=self.model_name,
                device=self.device,
                n_gpu_layers=0 if self.device == "cpu" else 999,
            )
            
        elif backend == "onnx":
            from .adapters import ONNXAdapter
            self._adapter = ONNXAdapter(
                model_path=self.model_name,
                device=self.device,
            )
            
        else:
            # Default: Transformers
            from .adapters import TransformersAdapter
            self._adapter = TransformersAdapter(
                model_name=self.model_name,
                device=self.device,
                quantization=self.quantization.value,
            )
            
            # Initialize memory management
            if self.device == "cuda":
                self._vram_pool = VRAMPool(
                    total_mb=self.max_vram * 1024,
                    reserved_mb=512
                )
            
            # Initialize layer offloader
            if self.offload_strategy != OffloadStrategy.NONE:
                self._offloader = LayerOffloader(
                    max_vram_mb=self.max_vram * 1024,
                    max_ram_mb=self.max_ram * 1024,
                    strategy=self.offload_strategy.value
                )
            
            # Initialize KV cache manager
            if self.kv_cache_compression:
                self._kv_manager = KVCacheManager(
                    compression_ratio=0.1,
                    quantization_bits=4
                )
            
            # Initialize speculative decoder
            if self.speculative_decoding:
                draft_name = self.draft_model_name or "HuggingFaceTB/SmolLM-360M"
                self._speculative = SpeculativeDecoder(
                    draft_model_name=draft_name,
                    target_adapter=self._adapter,
                    device=self.device
                )
        
        # Load the actual model
        self._adapter.load()
        try:
            self.state.total_layers = self._adapter.get_num_layers()
        except NotImplementedError:
            self.state.total_layers = 0
        
        print(f"   OK Model loaded: {self.state.total_layers} layers")
        print(f"   OK Optimizations active")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        stream: bool = False,
        **kwargs
    ) -> Union[str, Any]:
        """Generate text with optimized inference.
        
        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            repetition_penalty: Penalty for repeated tokens
            stream: If True, return a generator that yields tokens
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text string, or generator if stream=True
        """
        if stream:
            return self._generate_stream(
                prompt, max_new_tokens, temperature, top_p, top_k, repetition_penalty, **kwargs
            )
        
        # Ollama backend: delegate to adapter's generate directly (skip tokenize)
        if self.backend == "ollama" and hasattr(self._adapter, 'generate'):
            return self._adapter.generate(
                prompt=prompt,
                input_ids=None,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
        
        # Tokenize input
        input_ids = self._adapter.tokenize(prompt)
        
        # Use speculative decoding if available
        if self._speculative and self.speculative_decoding:
            return self._speculative.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        
        # Standard generation with layer streaming
        return self._generate_standard(
            input_ids, max_new_tokens, temperature, top_p, top_k, repetition_penalty, **kwargs
        )
    
    def _generate_stream(self, prompt, max_new_tokens, temperature, top_p, top_k, repetition_penalty, **kwargs):
        """Stream generation yielding tokens one at a time."""
        input_ids = self._adapter.tokenize(prompt)
        
        if self._streamer is None:
            self._streamer = TokenStreamer(
                adapter=self._adapter,
                offloader=self._offloader,
                kv_manager=self._kv_manager
            )
        
        yield from self._streamer.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
    
    def _generate_standard(self, input_ids, max_new_tokens, temperature, top_p, top_k, repetition_penalty, **kwargs):
        """Standard non-streaming generation."""
        generated = input_ids.clone()
        
        for i in range(max_new_tokens):
            # Forward pass with layer streaming
            logits = self._forward_with_offload(generated)
            
            # Sample next token
            next_token = self._sample_token(
                logits[:, -1, :],
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            
            # Append to sequence
            generated = torch.cat([generated, next_token.unsqueeze(-1)], dim=-1)
            
            # Check for EOS
            if next_token.item() == self._adapter.eos_token_id:
                break
        
        # Decode and return
        return self._adapter.decode(generated[0])
    
    def _forward_with_offload(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional layer offloading or progressive streaming."""
        if self._offloader is None or self.offload_strategy == OffloadStrategy.NONE:
            return self._adapter.forward(input_ids)
        
        # Detect if we should use progressive sub-layer streaming
        model_size_estimate = self._estimate_model_size_gb()
        ram_limit = self.max_ram * 0.75
        
        if model_size_estimate > ram_limit and self.state.total_layers > 0:
            # Activate progressive streaming for oversized models
            return self._forward_progressive(input_ids)
        
        # Standard layer-by-layer streaming
        hidden_states = self._adapter.embed(input_ids)
        
        for layer_idx in range(self.state.total_layers):
            self.state.current_layer = layer_idx
            
            # Ensure layer is on correct device
            if self._offloader.should_offload(layer_idx):
                layer = self._offloader.load_layer(layer_idx)
            else:
                layer = self._adapter.get_layer(layer_idx)
            
            # Forward through layer
            hidden_states = layer(hidden_states)
            
            # Offload if needed
            if self._offloader.should_offload(layer_idx):
                self._offloader.unload_layer(layer_idx)
        
        # Final LM head
        logits = self._adapter.lm_head(hidden_states)
        return logits
    
    def _estimate_model_size_gb(self) -> float:
        """Estimate current model size in GB from loaded weights."""
        try:
            if self._adapter and hasattr(self._adapter, '_model') and self._adapter._model:
                total_params = sum(p.numel() for p in self._adapter._model.parameters())
                # Rough estimate assuming fp16 for loaded params
                return (total_params * 2) / (1024**3)
        except:
            pass
        # Fallback: parameter_size heuristic
        if '70B' in str(self.model_name):
            return 140.0  # ~70B params at fp16
        if '13B' in str(self.model_name):
            return 26.0
        if '7B' in str(self.model_name):
            return 14.0
        return 0.0
    
    def _forward_progressive(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass with progressive sub-layer streaming for very large models."""
        try:
            from .stream.layer_streamer import ProgressiveLayerStreamer
        except ImportError:
            print("WARNING: ProgressiveLayerStreamer not available, falling back")
            return self._adapter.forward(input_ids)
        
        # Simple fallback progressive: split each layer into attention + ffn chunks
        hidden_states = self._adapter.embed(input_ids)
        num_layers = self.state.total_layers
        
        for layer_idx in range(num_layers):
            self.state.current_layer = layer_idx
            layer = self._adapter.get_layer(layer_idx)
            
            # Check if we should chunk this layer
            layer_params = sum(p.numel() for p in layer.parameters())
            param_threshold = (self.max_ram * 0.75 * 1024**3) / (num_layers * 2)
            
            if layer_params * 2 > param_threshold:
                # Chunk processing: run attention and ffn separately with intermediate unload
                try:
                    hidden_states = self._run_layer_chunked(layer, hidden_states, layer_idx)
                except AttributeError:
                    hidden_states = layer(hidden_states)
            else:
                hidden_states = layer(hidden_states)
            
            # Offload if needed
            if self._offloader and self._offloader.should_offload(layer_idx):
                self._offloader.unload_layer(layer_idx)
        
        return self._adapter.lm_head(hidden_states)
    
    def _run_layer_chunked(self, layer: nn.Module, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Run a single layer in chunks, unloading intermediates."""
        # Try to extract attention and ffn submodules
        attn_output = hidden_states
        ffn_output = hidden_states
        
        # Common transformer layer patterns
        if hasattr(layer, 'self_attn'):
            attn_output = layer.self_attn(hidden_states, hidden_states, hidden_states)[0]
            if hasattr(layer, 'mlp'):
                ffn_output = layer.mlp(attn_output)
            elif hasattr(layer, 'fc1') and hasattr(layer, 'fc2'):
                ffn_output = layer.fc2(layer.activation_fn(layer.fc1(attn_output)))
            else:
                ffn_output = attn_output
        elif hasattr(layer, 'attn'):
            attn_output = layer.attn(hidden_states)
            if hasattr(layer, 'ff'):
                ffn_output = layer.ff(attn_output)
            else:
                ffn_output = attn_output
        else:
            # Cannot chunk, run normally
            return layer(hidden_states)
        
        # Apply residual if present (simplified)
        return ffn_output
    
    def _sample_token(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int
    ) -> torch.Tensor:
        """Sample next token from logits."""
        # Apply temperature
        logits = logits / temperature
        
        # Top-k filtering
        if top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')
        
        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
        
        # Sample
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        return next_token.squeeze(-1)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current optimization statistics."""
        stats = {
            "model_name": self.model_name,
            "device": self.device,
            "quantization": self.quantization.value,
            "offload_strategy": self.offload_strategy.value,
            "total_layers": self.state.total_layers,
            "current_layer": self.state.current_layer,
            "max_vram_gb": self.max_vram,
            "max_ram_gb": self.max_ram,
        }
        
        if self._profiler:
            stats["memory"] = self._profiler.get_stats()
        
        return stats
    
    def unload(self):
        """Unload model and free memory."""
        if self._adapter:
            self._adapter.unload()
        
        if self._offloader:
            self._offloader.clear_cache()
        
        if self._kv_manager:
            self._kv_manager.clear()
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("OK Model unloaded, memory freed")
    
    def __del__(self):
        """Cleanup on destruction."""
        try:
            self.unload()
        except:
            pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()
        return False


class ProgressiveOptimizer(Optimizer):
    """Optimizer with aggressive quantization and progressive streaming enabled by default.
    
    Automatically activates extreme quantization (down to 2-bit) and sub-layer
    progressive streaming when hardware constraints are detected.
    """
    
    def __init__(
        self,
        model_name: str,
        max_vram_gb: Optional[float] = None,
        max_ram_gb: Optional[float] = None,
        quantization: Union[str, QuantizationType] = "auto",
        **kwargs
    ):
        # Force progressive behavior if hardware looks constrained
        auto_detected_vram = max_vram_gb or (torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0)
        auto_detected_ram = max_ram_gb or (psutil.virtual_memory().total / (1024**3))
        total_memory = auto_detected_vram + auto_detected_ram * 0.5
        
        if total_memory < 4 and quantization == "auto":
            quantization = QuantizationType.IQ2_XXS
            kwargs.setdefault("offload_strategy", "layer_streaming")
            kwargs.setdefault("kv_cache_compression", True)
            kwargs.setdefault("speculative_decoding", False)
            print(f"[ProgressiveOptimizer] Hardware constrained ({total_memory:.1f}GB). Activating IQ2_XXS + progressive streaming.")
        elif total_memory < 8 and quantization == "auto":
            quantization = QuantizationType.Q3_K_M
            kwargs.setdefault("offload_strategy", "layer_streaming")
            print(f"[ProgressiveOptimizer] Moderate memory ({total_memory:.1f}GB). Activating Q3_K_M + streaming.")
        
        super().__init__(
            model_name=model_name,
            max_vram_gb=max_vram_gb,
            max_ram_gb=max_ram_gb,
            quantization=quantization,
            **kwargs
        )
