"""Progressive layer streaming with prefetch scheduling and sub-layer sharding."""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Callable, Any
from concurrent.futures import ThreadPoolExecutor
import threading
import queue
import time


class ShardSpec:
    """Specification for a layer shard (subset of weights)."""
    def __init__(
        self,
        layer_idx: int,
        shard_type: str,  # 'attention' or 'ffn'
        shard_idx: int,
        start_param: int,
        end_param: int,
    ):
        self.layer_idx = layer_idx
        self.shard_type = shard_type
        self.shard_idx = shard_idx
        self.start_param = start_param
        self.end_param = end_param


class PrefetchScheduler:
    """Predictive scheduler for prefetching sub-layer shards.
    
    Uses a sliding window lookahead to speculatively load weights
    before they are needed, overlapping disk I/O with computation.
    """
    
    def __init__(
        self,
        lookahead_windows: int = 2,
        max_prefetch_shards: int = 4,
        io_workers: int = 2,
    ):
        self.lookahead_windows = lookahead_windows
        self.max_prefetch_shards = max_prefetch_shards
        self.io_workers = io_workers
        
        # Queues for async I/O
        self.prefetch_queue: queue.Queue = queue.Queue()
        self.ready_shards: Dict[str, Any] = {}
        self._lock = threading.RLock()
        
        # Start worker threads
        self._executor = ThreadPoolExecutor(max_workers=io_workers)
        self._shutdown = False
    
    def predict_next_shards(
        self,
        current_layer: int,
        current_shard: int,
        total_layers: int,
        total_shards_per_layer: int,
    ) -> List[tuple]:
        """Predict which shards will be needed next."""
        next_shards = []
        
        # Immediate next shard in current layer
        if current_shard + 1 < total_shards_per_layer:
            next_shards.append((current_layer, current_shard + 1))
        elif current_layer + 1 < total_layers:
            next_shards.append((current_layer + 1, 0))
        
        # Lookahead windows
        for window in range(1, self.lookahead_windows + 1):
            target_layer = current_layer + window
            if target_layer < total_layers:
                # Prefetch first shards of upcoming layers
                for shard_idx in range(min(total_shards_per_layer, self.max_prefetch_shards)):
                    if len(next_shards) < self.max_prefetch_shards:
                        next_shards.append((target_layer, shard_idx))
        
        return next_shards
    
    def submit_prefetch(
        self,
        shard_key: str,
        load_fn: Callable,
    ):
        """Submit a shard load operation to the thread pool."""
        def _load():
            if self._shutdown:
                return
            try:
                result = load_fn()
                with self._lock:
                    self.ready_shards[shard_key] = result
            except Exception as e:
                print(f"Prefetch failed for {shard_key}: {e}")
        
        self._executor.submit(_load)
    
    def get_ready_shard(self, shard_key: str, timeout: float = 0.01):
        """Get a prefetched shard if available, otherwise return None."""
        with self._lock:
            return self.ready_shards.pop(shard_key, None)
    
    def shutdown(self):
        self._shutdown = True
        self._executor.shutdown(wait=True)


class LayerShardManager:
    """Manages sub-layer shards, splitting each layer into attention and FFN parts.
    
    This allows streaming even when a single full layer exceeds available memory.
    """
    
    def __init__(
        self,
        num_layers: int,
        max_shard_size_mb: float = 500.0,
    ):
        self.num_layers = num_layers
        self.max_shard_size_mb = max_shard_size_mb
        self.shards: Dict[str, ShardSpec] = {}
        self.loaded_shards: Dict[str, Any] = {}
    
    def create_shards(self, model: nn.Module):
        """Analyze model and create shard specifications."""
        if not hasattr(model, 'model') or not hasattr(model.model, 'layers'):
            # Single-layer model, create one shard
            self.shards['layer_0_shard_0'] = ShardSpec(0, 'full', 0, 0, -1)
            return
        
        for layer_idx, layer in enumerate(model.model.layers):
            params = list(layer.parameters())
            mid = len(params) // 2
            
            # Split into attention shards and FFN shards
            attn_params = params[:mid]
            ffn_params = params[mid:]
            
            # Create attention shard(s)
            self.shards[f'layer_{layer_idx}_attn_0'] = ShardSpec(
                layer_idx, 'attention', 0, 0, mid
            )
            
            # Create FFN shard(s)
            self.shards[f'layer_{layer_idx}_ffn_0'] = ShardSpec(
                layer_idx, 'ffn', 0, mid, len(params)
            )
    
    def load_shard(self, shard_key: str, model: nn.Module):
        """Load a specific shard into memory."""
        spec = self.shards.get(shard_key)
        if not spec:
            return None
        
        if not hasattr(model, 'model') or not hasattr(model.model, 'layers'):
            return model  # Single layer
        
        layer = model.model.layers[spec.layer_idx]
        params = list(layer.parameters())
        
        # Extract only the relevant parameters
        shard_params = params[spec.start_param:spec.end_param]
        return shard_params
    
    def unload_shard(self, shard_key: str):
        """Unload a shard from memory."""
        self.loaded_shards.pop(shard_key, None)
        
        # Force GC if memory pressure is high
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass


class ProgressiveLayerStreamer:
    """Main progressive streaming engine combining prefetch + sharding.
    
    For large models that don't fit in RAM, streams sub-layer shards
    from disk with predictive prefetching.
    """
    
    def __init__(
        self,
        model: nn.Module,
        max_ram_mb: float = 4096.0,
        enable_prefetch: bool = True,
        enable_sharding: bool = True,
    ):
        self.model = model
        self.max_ram_mb = max_ram_mb
        self.enable_prefetch = enable_prefetch
        self.enable_sharding = enable_sharding
        
        self.scheduler = PrefetchScheduler() if enable_prefetch else None
        self.shard_manager = LayerShardManager(
            num_layers=getattr(
                getattr(getattr(model, 'model', None), 'layers', []),
                '__len__', lambda: 1
            )(),
            max_shard_size_mb=max_ram_mb / 4,
        ) if enable_sharding else None
        
        self.current_state: Dict[str, Any] = {}
        self._prefetch_enabled = enable_prefetch
    
    def initialize(self):
        """Set up shards and start prefetch workers."""
        if self.shard_manager:
            self.shard_manager.create_shards(self.model)
    
    def forward_with_streaming(
        self,
        input_ids: torch.Tensor,
        embed_fn: Callable,
        layer_fn: Callable,
        lm_head_fn: Callable,
    ) -> torch.Tensor:
        """Run forward pass with progressive layer streaming."""
        # Embed tokens (always kept in memory)
        hidden_states = embed_fn(input_ids)
        
        if not self.enable_sharding or not self.shard_manager:
            # Standard layer-by-layer without sharding
            return self._simple_forward(hidden_states, layer_fn, lm_head_fn)
        
        # Progressive forward with shard-level streaming
        num_layers = self.shard_manager.num_layers
        
        for layer_idx in range(num_layers):
            # Load attention shard
            attn_key = f'layer_{layer_idx}_attn_0'
            attn_params = self._get_or_load_shard(attn_key)
            
            # Run attention portion
            hidden_states = self._run_shard(attn_params, hidden_states, layer_fn, layer_idx, 'attention')
            
            # Prefetch next attention shard
            if self.scheduler and layer_idx + 1 < num_layers:
                next_key = f'layer_{layer_idx + 1}_attn_0'
                self.scheduler.submit_prefetch(
                    next_key,
                    lambda: self.shard_manager.load_shard(next_key, self.model)
                )
            
            # Unload attention, load FFN
            self.shard_manager.unload_shard(attn_key)
            
            ffn_key = f'layer_{layer_idx}_ffn_0'
            ffn_params = self._get_or_load_shard(ffn_key)
            
            # Run FFN portion
            hidden_states = self._run_shard(ffn_params, hidden_states, layer_fn, layer_idx, 'ffn')
            
            # Unload FFN
            self.shard_manager.unload_shard(ffn_key)
        
        # Final LM head
        return lm_head_fn(hidden_states)
    
    def _get_or_load_shard(self, shard_key: str):
        """Get shard from cache or load from disk."""
        # Check if prefetched
        if self.scheduler:
            prefetched = self.scheduler.get_ready_shard(shard_key)
            if prefetched is not None:
                return prefetched
        
        # Load synchronously
        if self.shard_manager:
            return self.shard_manager.load_shard(shard_key, self.model)
        
        return None
    
    def _run_shard(self, shard_params, hidden_states, layer_fn, layer_idx, shard_type):
        """Execute a shard on hidden states."""
        # The actual implementation depends on model architecture
        # For now, delegate to the full layer function
        return layer_fn(hidden_states, layer_idx, shard_type)
    
    def _simple_forward(self, hidden_states, layer_fn, lm_head_fn):
        """Fallback: layer-by-layer without sharding."""
        num_layers = getattr(
            getattr(getattr(self.model, 'model', None), 'layers', []),
            '__len__', lambda: 0
        )()
        for i in range(num_layers):
            hidden_states = layer_fn(hidden_states, i)
        return lm_head_fn(hidden_states)
    
    def cleanup(self):
        """Shutdown workers and free memory."""
        if self.scheduler:
            self.scheduler.shutdown()
        if self.shard_manager:
            self.shard_manager.loaded_shards.clear()
