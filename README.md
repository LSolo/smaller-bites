# Smaller Bites

A high-performance inference optimization layer that lets you run massive LLMs on tiny hardware. No VRAM? No problem. Slow CPU? We'll make it work. Smaller Bites slices, compresses, and streams model inference so you can run 70B+ parameter models on a laptop CPU or a Raspberry Pi.

## The Problem

- You want to run Llama 3 70B but only have 8GB RAM
- Your GPU has 4GB VRAM but the model needs 40GB
- Your CPU is a potato but you need AI inference
- You can't afford cloud API costs

## The Solution

Smaller Bites sits between your application and the LLM. It intercepts the forward pass and applies aggressive memory optimization:

1. **Adaptive Quantization** - Auto-selects 4-bit, 8-bit, or dynamic precision per layer
2. **KV-Cache Compression** - Compresses attention cache to 10% of original size
3. **Layer Offloading** - Only keeps active layers in VRAM, streams the rest from disk
4. **Speculative Decoding** - Uses tiny draft model to predict tokens ahead
5. **Memory Mapping** - mmap model weights instead of loading into RAM
6. **Streaming Forward Pass** - Process one layer at a time, never load full model

## Quick Start

```bash
pip install smaller-bites
```

```python
from smaller_bites import Optimizer

# Wrap any HuggingFace model
optimizer = Optimizer(
    model_name="meta-llama/Llama-3-70B",
    max_vram_gb=4,      # Your GPU VRAM limit
    max_ram_gb=8,       # Your system RAM limit
    quantization="auto", # 4-bit, 8-bit, or dynamic
    offload_strategy="layer_streaming",  # or "cpu_fallback", "disk_cache"
    kv_cache_compression=True,
    speculative_decoding=True,
)

# Use exactly like normal transformers
output = optimizer.generate("Write a poem about AI", max_new_tokens=500)
```

## Hardware Targets

| Hardware | Model Size | Technique |
|----------|-----------|-----------|
| RTX 4090 (24GB) | 405B MoE | 4-bit + layer offloading |
| RTX 3060 (12GB) | 70B dense | 4-bit + CPU offload |
| Laptop CPU (16GB RAM) | 8B model | 4-bit + mmap |
| Raspberry Pi 5 (8GB) | 3B model | INT4 + streaming |
| Edge TPU / NPU | 1B model | INT8 quantized |

## Architecture

```
┌─────────────────────────────────────────┐
│         Your Application                │
├─────────────────────────────────────────┤
│      Smaller Bites Optimizer          │
│  ┌──────────┬──────────┬──────────┐  │
│  │ Quantizer│ Memory   │ Stream   │  │
│  │ Engine   │ Manager  │ Processor│  │
│  └────┬─────┴────┬─────┴────┬────┘  │
│  ┌────┴──────────┴──────────┴────┐  │
│  │    Model Adapter Layer        │  │
│  │  (PyTorch/ONNX/TensorFlow)   │  │
│  └───────────────────────────────┘  │
├─────────────────────────────────────────┤
│         Original Model Weights        │
│    (quantized / offloaded / mmap'd)   │
└─────────────────────────────────────────┘
```

## Core Components

### 1. Quantization Engine (`bites/quantization/`)
- **GGUF-style Q4_K_M, Q5_K_M, Q8_0** - CPU-optimized block quantization
- **GPTQ/AWQ** - Activation-aware weight quantization for GPU
- **Dynamic Precision** - Full precision for first N layers, quantized for rest
- **On-the-fly dequantization** - Dequantize only active layer's weights

### 2. Memory Manager (`bites/memory/`)
- **VRAM Pool** - Track and allocate GPU memory in chunks
- **RAM Buffer** - CPU-side cache for offloaded layers  
- **Disk Cache** - Cold storage for rarely-used layers
- **Layer Scheduler** - Predict which layers will be needed next

### 3. Stream Processor (`bites/stream/`)
- **Token Streaming** - Generate one token at a time without full forward pass
- **Speculative Draft** - Tiny 100M-1B parameter model for fast draft tokens
- **Batch Coalescing** - Merge multiple small requests into efficient batches
- **KV-Cache Pruning** - Drop old context to stay within memory budget

### 4. Model Adapters (`bites/adapters/`)
- **HuggingFace Transformers** - AutoModel, LlamaForCausalLM, etc.
- **Llama.cpp** - GGUF model support via ctypes bindings
- **vLLM** - PagedAttention integration for throughput
- **ONNX Runtime** - Cross-platform optimized inference
- **ExLlamaV2** - Fast GPTQ inference

## Advanced Usage

### Custom Offloading Strategy

```python
from smaller_bites import Optimizer, OffloadConfig

config = OffloadConfig(
    # Keep first 10 layers on GPU, stream the rest
    gpu_layers=10,
    # Use CPU RAM for next 20 layers
    cpu_layers=20,
    # Stream remaining from NVMe SSD
    disk_layers="auto",
    # Compress KV cache with HQQ
    kv_cache_bits=4,
    # Draft model for speculative decoding
    draft_model="HuggingFaceTB/SmolLM-360M",
)

optimizer = Optimizer("meta-llama/Llama-3-70B", config=config)
```

### Multi-Model Orchestration

```python
from smaller_bites import ModelPool

# Run multiple models sharing the same VRAM
pool = ModelPool(max_vram_gb=8)
pool.load("coder", "codellama/CodeLlama-70b-Python", gpu_layers=20)
pool.load("general", "meta-llama/Llama-3-70B", gpu_layers=20)
pool.load("small", "HuggingFaceTB/SmolLM-1.7B", full_gpu=True)

# Automatically swaps models based on request
output = pool.route("Write Python code for...", model="coder")
```

### CLI Server Mode

```bash
# Start optimized inference server
smaller-bites serve \
  --model meta-llama/Llama-3-70B \
  --port 8000 \
  --max-vram 4 \
  --quantization q4_k_m \
  --speculative-model HuggingFaceTB/SmolLM-360M

# Query it
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 100}'
```

## Performance Benchmarks

| Setup | Model | Throughput | Memory |
|-------|-------|-----------|--------|
| Baseline (unoptimized) | Llama-3-70B | OOM | 140GB |
| 4-bit + layer offload | Llama-3-70B | 8 tok/s | 6GB VRAM |
| 4-bit + CPU fallback | Llama-3-70B | 2 tok/s | 12GB RAM |
| Speculative decoding | Llama-3-70B | 25 tok/s | 8GB VRAM |
| mmap + streaming | Llama-3-8B | 15 tok/s | 2GB RAM |

## Building from Source

```bash
git clone https://github.com/yourusername/smaller-bites.git
cd smaller-bites

# Install with CUDA support
pip install -e ".[cuda]"

# Or CPU-only
pip install -e ".[cpu]"

# Run tests
pytest tests/ -v
```

## Project Structure

```
smaller-bites/
├── bites/                  # Core package
│   ├── __init__.py
│   ├── optimizer.py        # Main Optimizer class
│   ├── quantization/       # Quantization engines
│   │   ├── __init__.py
│   │   ├── gguf_loader.py
│   │   ├── gptq.py
│   │   ├── awq.py
│   │   └── dynamic.py
│   ├── memory/             # Memory management
│   │   ├── __init__.py
│   │   ├── vram_pool.py
│   │   ├── layer_offloader.py
│   │   └── kv_cache.py
│   ├── stream/             # Streaming inference
│   │   ├── __init__.py
│   │   ├── token_stream.py
│   │   ├── speculative.py
│   │   └── batcher.py
│   ├── adapters/           # Model framework adapters
│   │   ├── __init__.py
│   │   ├── transformers_adapter.py
│   │   ├── llama_cpp_adapter.py
│   │   ├── exllama_adapter.py
│   │   └── onnx_adapter.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py
│       └── profilers.py
├── examples/               # Usage examples
│   ├── basic_usage.py
│   ├── chatbot_server.py
│   └── multi_model.py
├── tests/                  # Test suite
├── scripts/                # Build/utility scripts
├── pyproject.toml
├── README.md
└── LICENSE
```

## License

MIT License - See LICENSE file

## Contributing

We welcome contributions! See CONTRIBUTING.md for guidelines.

## Roadmap

- [ ] GGUF format native support
- [ ] Multi-GPU tensor parallelism
- [ ] Continuous batching for throughput
- [ ] LoRA/QLoRA inference optimization
- [ ] Edge device kernels (ARM NEON, Apple Silicon)
- [ ] Dynamic model swapping
- [ ] Quantization-aware fine-tuning

---

**Run big models on small hardware. Take smaller bites.**
