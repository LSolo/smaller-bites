"""Example: Running Smaller Bites on a 4GB Android Phone

This example shows how to deploy and run a quantized LLM on an Android
device with only 4GB RAM using Termux or similar environment.
"""

from bites.mobile import MobileOptimizer, MobileConfig, MobileQuantizationType


def main():
    # Step 1: Configure for 4GB smartphone
    config = MobileConfig(
        max_ram_mb=3072,              # Use 3GB max (1GB for Android OS)
        quantization=MobileQuantizationType.INT4_G64,
        layer_cache_size=2,           # Keep 2 layers in RAM
        kv_cache_max_tokens=512,        # 512 token context window
        num_threads=4,                  # Use 4 CPU cores
        use_mmap=True,                  # Memory-map weights from storage
        use_sqlite_kv_cache=True,       # Store KV cache on disk
    )
    
    # Step 2: Initialize optimizer
    print("🚀 Initializing Smaller Bites Mobile...")
    optimizer = MobileOptimizer(config)
    
    # Step 3: Load quantized model
    # NOTE: Model must be pre-quantized on desktop and copied to phone
    print("📱 Loading quantized model...")
    optimizer.load_quantized_model("/sdcard/ai_models/llama-3b-int4/")
    
    # Step 4: Generate text
    print("📝 Generating...")
    prompt = "Write a haiku about artificial intelligence:"
    
    # Stream tokens one at a time for responsive UI
    print(f"\nPrompt: {prompt}")
    print("Response: ", end="", flush=True)
    
    for token in optimizer.generate(
        prompt,
        max_tokens=100,
        temperature=0.8,
        top_p=0.95,
    ):
        print(token, end="", flush=True)
    
    print("\n")
    
    # Step 5: Check memory usage
    stats = optimizer.get_memory_stats()
    print(f"\n📊 Memory Stats:")
    print(f"   RAM Used: {stats['ram_used_mb']:.0f}MB ({stats['ram_percent']:.0f}%)")
    print(f"   Available: {stats['ram_available_mb']:.0f}MB")
    
    # Cleanup
    optimizer.unload()
    print("✅ Done!")


def setup_android():
    """Setup instructions for Android (Termux)."""
    print("""
    📱 Android Setup Guide (Termux)
    
    1. Install Termux from F-Droid (NOT Play Store)
    
    2. Install Python and dependencies:
       $ pkg update
       $ pkg install python numpy clang
       $ pip install torch --index-url https://download.pytorch.org/whl/cpu
       $ pip install sentencepiece
    
    3. Copy quantized model to phone:
       $ mkdir -p /sdcard/ai_models/
       # Copy from PC via USB or adb
    
    4. Run the example:
       $ python example_mobile.py
    
    💡 Performance Tips:
    - Use INT4 for 3B+ models
    - Use INT8 for 1-2B models (better quality)
    - Close other apps before running
    - Keep phone cool (throttling kills performance)
    - Use external power (inference is CPU-intensive)
    """)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        setup_android()
    else:
        main()
