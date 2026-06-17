"""Streaming inference components for Smaller Bites."""

import torch
from typing import Iterator, Optional, List, Tuple, Callable
import threading
import queue
from dataclasses import dataclass
from collections import deque


@dataclass
class TokenBuffer:
    """Buffer for generated tokens with metadata."""
    token_id: int
    text: str
    confidence: float
    is_draft: bool = False
    verified: bool = False


class TokenStreamer:
    """Streams tokens one at a time with minimal latency."""
    
    def __init__(
        self,
        adapter,
        offloader=None,
        kv_manager=None,
        max_latency_ms: float = 100.0
    ):
        self.adapter = adapter
        self.offloader = offloader
        self.kv_manager = kv_manager
        self.max_latency_ms = max_latency_ms
        
        # Buffer management
        self._token_queue = queue.Queue()
        self._stop_event = threading.Event()
        self._generation_thread: Optional[threading.Thread] = None
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> Iterator[str]:
        """Generate tokens as a stream."""
        # Start generation in background thread
        self._generation_thread = threading.Thread(
            target=self._generate_worker,
            args=(input_ids, max_new_tokens, temperature, top_p, top_k)
        )
        self._generation_thread.start()
        
        # Yield tokens as they're produced
        generated_count = 0
        while generated_count < max_new_tokens:
            try:
                token = self._token_queue.get(timeout=0.1)
                if token is None:  # Sentinel
                    break
                yield token
                generated_count += 1
            except queue.Empty:
                if self._stop_event.is_set():
                    break
        
        # Clean up
        if self._generation_thread.is_alive():
            self._stop_event.set()
            self._generation_thread.join(timeout=1.0)
    
    def _generate_worker(self, input_ids, max_new_tokens, temperature, top_p, top_k):
        """Background worker for token generation."""
        current_ids = input_ids.clone()
        
        for _ in range(max_new_tokens):
            if self._stop_event.is_set():
                break
            
            # Forward pass with layer streaming
            logits = self._forward_streaming(current_ids)
            
            # Sample next token
            next_token = self._sample(logits[:, -1, :], temperature, top_p, top_k)
            
            # Decode single token
            token_text = self.adapter.decode(next_token.unsqueeze(0))
            
            # Put in queue
            self._token_queue.put(token_text)
            
            # Update sequence
            current_ids = torch.cat([current_ids, next_token.unsqueeze(-1)], dim=-1)
            
            # Check for EOS
            if next_token.item() == self.adapter.eos_token_id:
                break
        
        # Signal completion
        self._token_queue.put(None)
    
    def _forward_streaming(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass optimized for streaming."""
        if self.offloader is None:
            return self.adapter.forward(input_ids)
        
        # Only process necessary layers
        # In streaming mode, we may cache previous layer outputs
        return self.adapter.forward(input_ids)
    
    def _sample(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int
    ) -> torch.Tensor:
        """Sample next token."""
        # Temperature
        logits = logits / temperature
        
        # Top-k
        if top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')
        
        # Top-p
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
        
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


class SpeculativeDecoder:
    """Uses small draft model to predict tokens ahead for faster generation."""
    
    def __init__(
        self,
        draft_model_name: str,
        target_adapter,
        device: str = "auto",
        num_draft_tokens: int = 5,
        acceptance_threshold: float = 0.8
    ):
        self.draft_model_name = draft_model_name
        self.target_adapter = target_adapter
        self.device = device
        self.num_draft_tokens = num_draft_tokens
        self.acceptance_threshold = acceptance_threshold
        
        # Load draft model
        self._load_draft_model()
    
    def _load_draft_model(self):
        """Load the small draft model."""
        # Would load smaller model here
        # For example: SmolLM-360M, TinyLlama-1.1B, etc.
        print(f"Loading draft model: {self.draft_model_name}")
        # Placeholder - real implementation would load actual model
        self.draft_adapter = None  # Would be set to loaded model
    
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        **kwargs
    ) -> str:
        """Generate with speculative decoding."""
        if self.draft_adapter is None:
            # Fallback to standard generation
            return self.target_adapter.generate(input_ids, max_new_tokens=max_new_tokens, **kwargs)
        
        current_ids = input_ids.clone()
        generated_count = 0
        
        while generated_count < max_new_tokens:
            # 1. Draft model generates N tokens
            draft_tokens = self._draft_generate(current_ids, self.num_draft_tokens)
            
            # 2. Target model verifies in parallel
            accepted = self._verify_tokens(current_ids, draft_tokens)
            
            # 3. Accept verified tokens, reject from first mismatch
            num_accepted = sum(1 for a in accepted if a)
            
            # Append accepted tokens
            if num_accepted > 0:
                accepted_tokens = draft_tokens[:num_accepted]
                current_ids = torch.cat([current_ids, accepted_tokens.unsqueeze(0)], dim=-1)
                generated_count += num_accepted
            else:
                # Reject all, generate one token with target
                next_token = self.target_adapter.generate(
                    current_ids, max_new_tokens=1, **kwargs
                )
                # Parse token from output
                break
            
            if generated_count >= max_new_tokens:
                break
        
        return self.target_adapter.decode(current_ids[0])
    
    def _draft_generate(self, input_ids: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Generate draft tokens with small model."""
        # Draft model generates quickly
        with torch.no_grad():
            current = input_ids.clone()
            draft_tokens = []
            
            for _ in range(num_tokens):
                logits = self.draft_adapter.forward(current)
                next_token = torch.argmax(logits[:, -1, :], dim=-1)
                draft_tokens.append(next_token.item())
                current = torch.cat([current, next_token.unsqueeze(-1)], dim=-1)
            
            return torch.tensor(draft_tokens, device=input_ids.device)
    
    def _verify_tokens(self, input_ids: torch.Tensor, draft_tokens: torch.Tensor) -> List[bool]:
        """Verify draft tokens with target model."""
        # Run target model on [input + draft_tokens]
        full_input = torch.cat([input_ids, draft_tokens.unsqueeze(0)], dim=-1)
        
        with torch.no_grad():
            logits = self.target_adapter.forward(full_input)
        
        # Check if draft tokens match target distribution
        accepted = []
        for i, draft_token in enumerate(draft_tokens):
            # Get target distribution at position i
            target_logits = logits[0, input_ids.shape[1] + i - 1, :]
            target_probs = torch.softmax(target_logits, dim=-1)
            
            # Check if draft token is acceptable
            if target_probs[draft_token] > self.acceptance_threshold:
                accepted.append(True)
            else:
                accepted.append(False)
                break  # Stop at first rejection
        
        return accepted


class BatchBatcher:
    """Batches multiple small requests for efficient inference."""
    
    def __init__(self, max_batch_size: int = 4, max_wait_ms: float = 50.0):
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self._request_queue = deque()
        self._result_futures = {}
    
    def submit(self, input_ids: torch.Tensor, request_id: str) -> "Future":
        """Submit a request to be batched."""
        import concurrent.futures
        future = concurrent.futures.Future()
        
        self._request_queue.append((request_id, input_ids))
        self._result_futures[request_id] = future
        
        return future
    
    def get_batch(self) -> Optional[List[Tuple[str, torch.Tensor]]]:
        """Get a batch of requests ready for processing."""
        if len(self._request_queue) == 0:
            return None
        
        batch = []
        while len(batch) < self.max_batch_size and self._request_queue:
            batch.append(self._request_queue.popleft())
        
        return batch
    
    def deliver_results(self, results: Dict[str, str]):
        """Deliver results to waiting futures."""
        for request_id, result in results.items():
            if request_id in self._result_futures:
                self._result_futures[request_id].set_result(result)
                del self._result_futures[request_id]
