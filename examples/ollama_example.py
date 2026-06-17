#!/usr/bin/env python
"""Example: Using Ollama models with Smaller Bites."""

from bites import Optimizer

# Option 1: Use explicit backend flag
optimizer = Optimizer(
    model_name="llama3.2",       # Any Ollama model name
    backend="ollama",            # Force Ollama adapter
    max_vram_gb=0,               # Ollama manages memory
    max_ram_gb=4,
    # Disable unsupported optimizations
    kv_cache_compression=False,
    speculative_decoding=False,
    offload_strategy="none",
)

# Generate text — delegates to Ollama
output = optimizer.generate(
    "Explain quantum computing in simple terms:",
    max_new_tokens=200,
    temperature=0.7,
)
print(output)

# Option 2: Use ollama:// prefix (auto-detected)
# optimizer = Optimizer(model_name="ollama://llama3.2", ...)

# Option 3: Chat-style messages
if hasattr(optimizer._adapter, 'chat'):
    response = optimizer._adapter.chat([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ])
    print(response)
