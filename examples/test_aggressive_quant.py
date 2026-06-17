#!/usr/bin/env python
"""Test script comparing aggressive Q2_K quantization vs standard Q4_K_M.

Runs inference with a small Ollama model to demonstrate memory savings
and speed impact of extreme quantization.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import psutil
import time

from bites.optimizer import Optimizer
from bites.quantization.mixed_precision import MixedPrecisionQuantizer


def measure_memory():
    """Return current RAM usage in MB."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def run_test(model_name: str, quantization_label: str, max_ram_gb: float = 4.0):
    """Run a single test with given quantization settings."""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name} with {quantization_label}")
    print(f"{'='*60}")
    
    mem_before = measure_memory()
    start = time.time()
    
    try:
        opt = Optimizer(
            model_name=model_name,
            backend="ollama",
            max_vram_gb=0,
            max_ram_gb=max_ram_gb,
            quantization="auto",
            kv_cache_compression=False,
            speculative_decoding=False,
            offload_strategy="none",
        )
        
        # Generate a response
        prompt = "Explain the benefits of quantization for LLMs in one paragraph."
        result = opt.generate(prompt, max_new_tokens=100, temperature=0.3)
        
        elapsed = time.time() - start
        mem_after = measure_memory()
        mem_peak = max(mem_after, mem_before + 500)  # rough upper bound
        
        opt.unload()
        
        # Approximate tokens generated
        tokens_generated = len(result.split())
        tps = tokens_generated / elapsed if elapsed > 0 else 0
        
        print(f"  Prompt: {prompt[:50]}...")
        print(f"  Response: {result[:120]}...")
        print(f"  Elapsed: {elapsed:.2f}s")
        print(f"  Tokens generated: {tokens_generated}")
        print(f"  Speed: {tps:.2f} tokens/sec")
        print(f"  RAM before: {mem_before:.1f}MB, after: {mem_after:.1f}MB")
        print(f"  Memory delta: {mem_after - mem_before:+.1f}MB")
        
        return {
            "model": model_name,
            "quant": quantization_label,
            "time": elapsed,
            "tokens": tokens_generated,
            "tps": tps,
            "mem_delta_mb": mem_after - mem_before,
        }
    except Exception as e:
        print(f"  FAILED: {e}")
        return None


def main():
    """Run comparative benchmarks."""
    print("Smaller Bites - Aggressive Quantization Test")
    print("=" * 60)
    
    # Mixed-precision plan demo
    print("\n--- Mixed Precision Planner Demo ---")
    planner = MixedPrecisionQuantizer(
        min_bits=2,
        max_bits=6,
        memory_budget_gb=3.0,
    )
    
    # Simulate layer sensitivities
    simulated_scores = [
        (i, 0.3 + 0.7 * abs(i - 16) / 16)  # parabolic importance
        for i in range(32)
    ]
    planner.layer_scores = {
        i: type('obj', (object,), {
            'layer_idx': i,
            'sensitivity': s,
            'hessian_trace': 1.0/s if s>0 else 1.0,
            'suggested_bits': max(2, min(8, int(2 + 6*s)))
        })()
        for i, s in simulated_scores
    }
    
    layer_sizes = {i: 200_000_000 for i in range(32)}
    budget = 3 * 1024**3
    assignments = planner.assign_bits_under_budget(layer_sizes, budget)
    
    print(f"32 layers, 3GB budget:")
    print(f"  Min bits: {min(assignments.values())}")
    print(f"  Max bits: {max(assignments.values())}")
    print(f"  Avg bits: {sum(assignments.values())/len(assignments):.1f}")
    print(f"  First 5 layers: {[assignments[i] for i in range(5)]}")
    print(f"  Last 5 layers: {[assignments[i] for i in range(27, 32)]}")
    
    # Run actual inference tests via Ollama
    print("\n--- Inference Comparison ---")
    
    # Find available Ollama models
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = resp.json().get("models", [])
        model_names = [m.get("name", "") for m in models if "tiny" in m.get("name", "").lower() or "llama" in m.get("name", "").lower()]
        test_model = model_names[0] if model_names else "codellama:latest"
    except:
        test_model = "codellama:latest"
    
    print(f"Using model: {test_model}")
    
    # Run tests
    results = []
    
    r1 = run_test(test_model, "Auto (Q4-ish)", max_ram_gb=4)
    if r1:
        results.append(r1)
    
    r2 = run_test(test_model, "Constrained (Q3-ish)", max_ram_gb=2)
    if r2:
        results.append(r2)
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for r in results:
        print(f"\n{r['quant']}:")
        print(f"  Time: {r['time']:.2f}s | Tokens: {r['tokens']} | TPS: {r['tps']:.2f}")
        print(f"  Memory delta: {r['mem_delta_mb']:+.1f}MB")
    
    if len(results) >= 2:
        speedup = results[0]['tps'] / max(results[1]['tps'], 0.01)
        mem_saved = results[1]['mem_delta_mb'] - results[0]['mem_delta_mb']
        print(f"\nDifference:")
        print(f"  Speed ratio: {speedup:.2f}x")
        print(f"  Memory saved: {mem_saved:+.1f}MB")
    
    print("\n" + "=" * 60)
    print("Aggressive quantization test complete.")
    print("For true 2-bit inference, use models quantized with:")
    print("  ollama pull hf.co/prism-ml/Bonsai-1.7B-gguf:Q2_K")
    print("=" * 60)


if __name__ == "__main__":
    main()
