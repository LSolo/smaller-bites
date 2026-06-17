"""Command-line interface for Smaller Bites.

Usage:
    smaller-bites serve              Start the LLM holding server
    smaller-bites discover           Discover all LLMs on this PC
    smaller-bites list               List discovered models
    smaller-bites chat <model>       Chat with a model
    smaller-bites generate <prompt>  Generate text from a prompt
"""

import sys
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smaller-bites")


def cmd_serve(args):
    """Start the LLM holding server."""
    from .server import LLMServer

    server = LLMServer(
        host=args.host,
        port=args.port if args.port > 0 else None,
        extra_model_paths=args.model_paths.split(",") if args.model_paths else None,
        auto_discover=not args.no_discover,
    )

    print(f"""
╔══════════════════════════════════════════════════════════╗
║           🍕 Smaller Bites LLM Server                    ║
║                                                          ║
║  Server:    http://{server.host}:{server.port}                  ║
║  API Docs:  http://{server.host}:{server.port}/docs             ║
║  Status:    http://{server.host}:{server.port}/status           ║
║  Models:    http://{server.host}:{server.port}/models           ║
║  Config:    http://{server.host}:{server.port}/config           ║
║                                                          ║
║  OpenAI-compatible endpoints:                            ║
║    POST /v1/chat/completions                             ║
║    POST /v1/completions                                  ║
╚══════════════════════════════════════════════════════════╝
""")

    server.run()


def cmd_discover(args):
    """Discover all LLMs on the system."""
    from .server import ModelDiscovery

    discovery = ModelDiscovery(
        extra_paths=args.model_paths.split(",") if args.model_paths else None
    )

    print("\n🔍 Scanning for LLMs on this system...\n")
    models = discovery.discover_all()

    if not models:
        print("  No LLMs found. Try specifying extra paths with --model-paths")
        return

    print(f"  Found {len(models)} model(s):\n")
    for i, model in enumerate(models, 1):
        print(f"  {i}. {model.name}")
        print(f"     Type: {model.model_type}")
        print(f"     Size: {model.size_gb:.1f} GB")
        print(f"     Path: {model.path}")
        print()


def cmd_list(args):
    """List discovered models (alias for discover)."""
    cmd_discover(args)


def cmd_chat(args):
    """Chat with a model interactively."""
    from .server import ModelDiscovery
    from .optimizer import Optimizer

    # Discover models
    discovery = ModelDiscovery(
        extra_paths=args.model_paths.split(",") if args.model_paths else None
    )
    models = discovery.discover_all()

    # Find the requested model
    model = discovery.get_by_name(args.model)
    if model is None:
        print(f"\n❌ Model '{args.model}' not found.")
        print(f"   Available models: {[m.name for m in models]}")
        return

    print(f"\n🚀 Loading {model.name}...")
    optimizer = Optimizer(
        model_name=model.path if model.model_type == "gguf" else model.name,
        quantization=args.quantization,
    )

    print(f"✓ Model loaded. Type 'exit' to quit, 'clear' to clear context.\n")

    history = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break
        if user_input.lower() == "clear":
            history.clear()
            print("🧹 Context cleared.\n")
            continue

        history.append(f"<|user|>\n{user_input}</s>")
        prompt = "\n".join(history) + "\n<|assistant|>\n"

        print("Assistant: ", end="", flush=True)
        try:
            output = optimizer.generate(
                prompt=prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                stream=True,
            )
            full_response = ""
            for token in output:
                print(token, end="", flush=True)
                full_response += token
            print("\n")
            history.append(f"<|assistant|>\n{full_response}</s>")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")

    optimizer.unload()


def cmd_generate(args):
    """Generate text from a prompt."""
    from .server import ModelDiscovery
    from .optimizer import Optimizer

    discovery = ModelDiscovery(
        extra_paths=args.model_paths.split(",") if args.model_paths else None
    )
    models = discovery.discover_all()

    model = discovery.get_by_name(args.model) if args.model else (models[0] if models else None)
    if model is None:
        print("❌ No model found. Specify one with --model")
        return

    print(f"🚀 Loading {model.name}...")
    optimizer = Optimizer(
        model_name=model.path if model.model_type == "gguf" else model.name,
        quantization=args.quantization,
    )

    output = optimizer.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    print(output)
    optimizer.unload()


def main():
    parser = argparse.ArgumentParser(
        prog="smaller-bites",
        description="🍕 Smaller Bites - Run massive LLMs on tiny hardware",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── serve ──
    serve_parser = subparsers.add_parser("serve", help="Start the LLM holding server")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    serve_parser.add_argument("--port", type=int, default=0, help="Port (0 = auto)")
    serve_parser.add_argument("--model-paths", default="", help="Extra model paths (comma-separated)")
    serve_parser.add_argument("--no-discover", action="store_true", help="Skip auto-discovery")

    # ── discover ──
    discover_parser = subparsers.add_parser("discover", help="Discover all LLMs on this PC")
    discover_parser.add_argument("--model-paths", default="", help="Extra model paths (comma-separated)")

    # ── list ──
    list_parser = subparsers.add_parser("list", help="List discovered models")
    list_parser.add_argument("--model-paths", default="", help="Extra model paths (comma-separated)")

    # ── chat ──
    chat_parser = subparsers.add_parser("chat", help="Chat with a model interactively")
    chat_parser.add_argument("model", help="Model name to chat with")
    chat_parser.add_argument("--model-paths", default="", help="Extra model paths (comma-separated)")
    chat_parser.add_argument("--quantization", default="auto", help="Quantization type")
    chat_parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens per response")
    chat_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    chat_parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    chat_parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")

    # ── generate ──
    gen_parser = subparsers.add_parser("generate", help="Generate text from a prompt")
    gen_parser.add_argument("prompt", help="Input prompt")
    gen_parser.add_argument("--model", default="", help="Model name (uses first found if omitted)")
    gen_parser.add_argument("--model-paths", default="", help="Extra model paths (comma-separated)")
    gen_parser.add_argument("--quantization", default="auto", help="Quantization type")
    gen_parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens to generate")
    gen_parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    gen_parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    gen_parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "serve": cmd_serve,
        "discover": cmd_discover,
        "list": cmd_list,
        "chat": cmd_chat,
        "generate": cmd_generate,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
