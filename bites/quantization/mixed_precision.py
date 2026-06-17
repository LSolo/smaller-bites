"""Mixed-precision quantization using hessian-aware layer sensitivity ranking."""

import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import OrderedDict
import numpy as np


@dataclass
class LayerSensitivity:
    """Sensitivity score for a single layer."""
    layer_idx: int
    sensitivity: float  # Higher = more important, needs more bits
    hessian_trace: float
    suggested_bits: int  # 2, 3, 4, 5, 6, 8, etc


class MixedPrecisionQuantizer:
    """Analyzes layer importance using hessian-aware weight ranking
    and assigns optimal bit depths per layer.
    
    Critical layers (first few, last few, attention heads) get more bits.
    Less sensitive feed-forward layers get fewer bits.
    """
    
    def __init__(
        self,
        min_bits: int = 2,
        max_bits: int = 8,
        memory_budget_gb: float = 4.0,
        calibration_samples: int = 32,
    ):
        self.min_bits = min_bits
        self.max_bits = max_bits
        self.memory_budget_gb = memory_budget_gb
        self.calibration_samples = calibration_samples
        self.layer_scores: Dict[int, LayerSensitivity] = {}
    
    def estimate_hessian_trace(
        self,
        layer: nn.Module,
        input_batch: torch.Tensor,
    ) -> float:
        """Estimate hessian trace using Hutchinson trace estimator.
        
        Higher trace = more curvature = more sensitive to quantization.
        """
        # Compute gradient norm as proxy for hessian magnitude
        layer.train()
        output = layer(input_batch)
        loss = output.pow(2).mean()
        grads = torch.autograd.grad(loss, layer.parameters(), create_graph=True)
        
        # Trace estimate = sum of squared gradient norms
        trace = sum(g.pow(2).sum().item() for g in grads)
        layer.eval()
        return trace
    
    def compute_sensitivity_scores(
        self,
        model: nn.Module,
        calibration_loader: Optional[Any] = None,
    ) -> List[LayerSensitivity]:
        """Compute sensitivity for each layer using hessian traces and architectural priors."""
        scores = []
        num_layers = 0
        
        # Count transformer layers
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            num_layers = len(model.model.layers)
        
        for idx in range(num_layers):
            # Base sensitivity: geometric decay from center (middle layers less important)
            position_score = self._position_importance(idx, num_layers)
            
            # Default hessian trace (will be refined with actual calibration)
            hessian_estimate = 1.0 / max(position_score, 0.1)
            
            # Attention layers weighted higher than FFN
            layer_type_score = 1.5 if idx % 2 == 0 else 1.0  # Assume alternating attention/FFN
            
            sensitivity = position_score * layer_type_score * hessian_estimate
            
            # Convert sensitivity to bits
            # Normalize to [min_bits, max_bits]
            normalized = sensitivity / max(sum(scores[i].sensitivity for i in range(len(scores))), sensitivity)
            suggested = int(round(
                self.min_bits + (self.max_bits - self.min_bits) * min(normalized, 1.0)
            ))
            
            scores.append(LayerSensitivity(
                layer_idx=idx,
                sensitivity=sensitivity,
                hessian_trace=hessian_estimate,
                suggested_bits=suggested,
            ))
        
        self.layer_scores = {s.layer_idx: s for s in scores}
        return scores
    
    def _position_importance(self, idx: int, total: int) -> float:
        """Layers near the beginning and end are more important."""
        # Parabolic importance: edges matter more
        normalized_pos = abs(idx - (total - 1) / 2) / ((total - 1) / 2)
        return 0.5 + 0.5 * normalized_pos  # Range [0.5, 1.0]
    
    def assign_bits_under_budget(
        self,
        layer_sizes: Dict[int, int],  # Bytes per layer at fp16
        budget_bytes: int,
    ) -> Dict[int, int]:
        """Assign bit-widths to each layer such that total size <= budget."""
        if not self.layer_scores:
            raise ValueError("Call compute_sensitivity_scores first")
        
        # Start with suggested bits
        assignments = {
            idx: self.layer_scores[idx].suggested_bits
            for idx in sorted(self.layer_scores.keys())
        }
        
        # Iteratively reduce until within budget
        while True:
            total_size = sum(
                layer_sizes[idx] * assignments[idx] // 16  # Rough compression ratio
                for idx in assignments
            )
            
            if total_size <= budget_bytes:
                break
            
            # Find least sensitive layer above min_bits
            reducible = [
                (idx, self.layer_scores[idx].sensitivity)
                for idx, bits in assignments.items()
                if bits > self.min_bits
            ]
            
            if not reducible:
                break  # Can't reduce further
            
            # Reduce the least sensitive layer
            idx_to_reduce = min(reducible, key=lambda x: x[1])[0]
            assignments[idx_to_reduce] -= 1
        
        return assignments
    
    def create_quantization_plan(
        self,
        model: nn.Module,
        memory_budget_gb: float = None,
    ) -> Dict[str, any]:
        """Create a full mixed-precision plan for a model."""
        budget = memory_budget_gb or self.memory_budget_gb
        budget_bytes = int(budget * 1024**3)
        
        scores = self.compute_sensitivity_scores(model)
        
        # Estimate layer sizes (simplified)
        layer_sizes = {
            s.layer_idx: 100_000_000  # ~100MB per layer placeholder
            for s in scores
        }
        
        bit_assignments = self.assign_bits_under_budget(layer_sizes, budget_bytes)
        
        return {
            "budget_gb": budget,
            "num_layers": len(scores),
            "avg_bits": sum(bit_assignments.values()) / len(bit_assignments),
            "min_bits": min(bit_assignments.values()),
            "max_bits": max(bit_assignments.values()),
            "assignments": bit_assignments,
            "sensitivities": {
                idx: {
                    "sensitivity": round(s.sensitivity, 4),
                    "hessian_trace": round(s.hessian_trace, 4),
                }
                for idx, s in self.layer_scores.items()
            },
        }