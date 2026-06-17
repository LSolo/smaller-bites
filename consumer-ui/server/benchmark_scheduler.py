#!/usr/bin/env python
"""Periodic benchmark scheduler for Smaller Bites.

Runs benchmarks across all installed models periodically and maintains
a leaderboard with historical trends.

Usage:
    python benchmark_scheduler.py --interval 3600 --models codellama,dolphin-llama3
"""

import argparse
import json
import time
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

from bites.optimizer import Optimizer


LEADERBOARD_PATH = Path(__file__).parent.parent / "data" / "leaderboard.json"
LEADERBOARD_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_leaderboard() -> List[Dict]:
    if LEADERBOARD_PATH.exists():
        return json.loads(LEADERBOARD_PATH.read_text())
    return []


def save_leaderboard(entries: List[Dict]):
    LEADERBOARD_PATH.write_text(json.dumps(entries, indent=2))


def run_benchmark(model_name: str) -> Dict:
    """Run a single benchmark and return result."""
    print(f"[{datetime.now().isoformat()}] Benchmarking {model_name}...")
    
    import psutil
    mem_before = psutil.Process().memory_info().rss
    start = time.time()
    
    try:
        opt = Optimizer(
            model_name=model_name,
            backend="ollama",
            max_vram_gb=0,
            max_ram_gb=8,
            kv_cache_compression=False,
            speculative_decoding=False,
            offload_strategy="none",
        )
        result = opt.generate(
            "Explain the concept of machine learning in one sentence.",
            max_new_tokens=50,
            temperature=0.7,
        )
        opt.unload()
        
        elapsed = time.time() - start
        mem_after = psutil.Process().memory_info().rss
        tokens = len(result.split())
        tps = tokens / elapsed if elapsed > 0 else 0
        peak_mem = abs(mem_after - mem_before) / (1024 * 1024)
        score = min(int(tps * 10) + int((1000 / max(peak_mem, 1)) * 5), 100)
        
        return {
            "model_name": model_name,
            "backend": "ollama",
            "tokens_per_second": round(tps, 2),
            "peak_memory_mb": round(peak_mem, 2),
            "avg_latency_ms": round((elapsed / max(tokens, 1)) * 1000, 2),
            "score": score,
            "timestamp": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        print(f"  FAILED: {e}")
        return None


def run_all(models: List[str]) -> List[Dict]:
    results = []
    for model in models:
        result = run_benchmark(model)
        if result:
            results.append(result)
        time.sleep(5)  # Cool down between runs
    return results


def main():
    parser = argparse.ArgumentParser(description="Automated benchmark scheduler")
    parser.add_argument("--interval", type=int, default=3600, help="Seconds between runs")
    parser.add_argument("--models", type=str, default="codellama:latest,dolphin-llama3:latest,gemma3:4b", help="Comma-separated model list")
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    args = parser.parse_args()
    
    models = [m.strip() for m in args.models.split(",")]
    print(f"Scheduler starting. Interval: {args.interval}s, Models: {models}")
    
    while True:
        results = run_all(models)
        
        leaderboard = load_leaderboard()
        leaderboard.extend(results)
        leaderboard = leaderboard[-100:]  # Keep last 100
        save_leaderboard(leaderboard)
        
        print(f"Saved {len(results)} results. Leaderboard has {len(leaderboard)} entries.")
        
        if args.once:
            break
        
        print(f"Sleeping {args.interval}s...")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
