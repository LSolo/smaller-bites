"""REST API server for the LLM Holding Server.

Provides a FastAPI-based server that:
- Auto-discovers all LLMs on the system
- Loads models on demand with the Smaller Bites optimizer
- Exposes OpenAI-compatible chat and completion endpoints
- Streams responses via Server-Sent Events
- Auto-finds a free port
"""

import os
import sys
import json
import time
import socket
import threading
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from pydantic import BaseModel, Field

from .discovery import ModelDiscovery, DiscoveredModel

logger = logging.getLogger("smaller-bites.server")


# ─── Pydantic Models ───────────────────────────────────────────────

class ModelInfo(BaseModel):
    name: str
    path: str
    model_type: str
    size_gb: float
    loadable: bool
    loaded: bool = False
    metadata: Dict = {}

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = ""
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0, le=200)
    stream: bool = False

class CompletionRequest(BaseModel):
    model: str = ""
    prompt: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0, le=200)
    stream: bool = False

class ChatResponse(BaseModel):
    model: str
    message: ChatMessage
    usage: Dict = {}

class ModelLoadRequest(BaseModel):
    model_name: str
    quantization: str = "auto"
    max_vram_gb: Optional[float] = None
    max_ram_gb: Optional[float] = None

class ServerStatus(BaseModel):
    running: bool
    uptime_seconds: float
    models_discovered: int
    models_loaded: int
    port: int
    host: str


# ─── Server Application ────────────────────────────────────────────

class LLMServer:
    """Main LLM Holding Server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        extra_model_paths: Optional[List[str]] = None,
        auto_discover: bool = True,
    ):
        self.host = host
        self.port = port or self._find_free_port()
        self.extra_model_paths = extra_model_paths or []
        self.auto_discover = auto_discover

        # Model management
        self.discovery = ModelDiscovery(extra_paths=self.extra_model_paths)
        self.discovered_models: Dict[str, DiscoveredModel] = {}
        self.loaded_models: Dict[str, Any] = {}  # name -> Optimizer instance
        self._start_time = time.time()

        # Create FastAPI app
        self.app = FastAPI(
            title="Smaller Bites LLM Server",
            description="Local LLM holding server - discover and serve all LLMs on your PC",
            version="0.1.0",
            lifespan=self._lifespan,
        )

        # CORS - allow all origins for local development
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Register routes
        self._register_routes()

    def _find_free_port(self) -> int:
        """Find a free TCP port on the system."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            s.listen(1)
            port = s.getsockname()[1]
        return port

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        """Application lifespan - discover models on startup."""
        if self.auto_discover:
            logger.info("Discovering LLMs on this system...")
            self.discovered_models = {
                m.name: m for m in self.discovery.discover_all()
            }
            logger.info(f"Found {len(self.discovered_models)} model(s)")

            for name, model in self.discovered_models.items():
                logger.info(f"  • {name} ({model.model_type}) - {model.size_gb:.1f}GB")

        yield

        # Shutdown: unload all models
        for name, optimizer in list(self.loaded_models.items()):
            try:
                optimizer.unload()
            except Exception:
                pass
        self.loaded_models.clear()

    def _register_routes(self):
        """Register all API routes."""

        @self.app.get("/", response_model=Dict[str, str])
        async def root():
            return {
                "service": "Smaller Bites LLM Server",
                "version": "0.1.0",
                "docs": f"http://{self.host}:{self.port}/docs",
                "status": f"http://{self.host}:{self.port}/status",
                "config": f"http://{self.host}:{self.port}/config",
            }

        @self.app.get("/config", response_class=HTMLResponse)
        async def config_ui():
            """Serve the configuration guide UI."""
            template_path = Path(__file__).parent.parent / "templates" / "config.html"
            if template_path.exists():
                return HTMLResponse(content=template_path.read_text())
            return HTMLResponse(content="<h1>Config UI not found</h1>", status_code=404)

        @self.app.get("/status", response_model=ServerStatus)
        async def status():
            return ServerStatus(
                running=True,
                uptime_seconds=time.time() - self._start_time,
                models_discovered=len(self.discovered_models),
                models_loaded=len(self.loaded_models),
                port=self.port,
                host=self.host,
            )

        @self.app.get("/models", response_model=List[ModelInfo])
        async def list_models():
            """List all discovered models and their status."""
            models = []
            for name, model in self.discovered_models.items():
                models.append(ModelInfo(
                    name=model.name,
                    path=model.path,
                    model_type=model.model_type,
                    size_gb=model.size_gb,
                    loadable=model.loadable,
                    loaded=name in self.loaded_models,
                    metadata=model.metadata,
                ))
            return models

        @self.app.post("/models/load", response_model=Dict[str, Any])
        async def load_model(request: ModelLoadRequest):
            """Load a model into memory."""
            model = self.discovery.get_by_name(request.model_name)
            if model is None:
                # Try to re-discover
                self.discovered_models = {
                    m.name: m for m in self.discovery.discover_all()
                }
                model = self.discovery.get_by_name(request.model_name)

            if model is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Model '{request.model_name}' not found. "
                           f"Available: {list(self.discovered_models.keys())}"
                )

            if model.name in self.loaded_models:
                return {"status": "already_loaded", "model": model.name}

            try:
                from bites import Optimizer

                optimizer = Optimizer(
                    model_name=model.path if model.model_type == "gguf" else model.name,
                    max_vram_gb=request.max_vram_gb,
                    max_ram_gb=request.max_ram_gb,
                    quantization=request.quantization,
                )
                self.loaded_models[model.name] = optimizer
                return {"status": "loaded", "model": model.name, "type": model.model_type}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

        @self.app.post("/models/unload", response_model=Dict[str, str])
        async def unload_model(model_name: str = Query(...)):
            """Unload a model from memory."""
            if model_name not in self.loaded_models:
                raise HTTPException(status_code=404, detail=f"Model '{model_name}' not loaded")

            try:
                self.loaded_models[model_name].unload()
                del self.loaded_models[model_name]
                return {"status": "unloaded", "model": model_name}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to unload: {str(e)}")

        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: ChatRequest):
            """OpenAI-compatible chat completions endpoint."""
            model_name = request.model or self._get_default_model()
            optimizer = self._get_optimizer(model_name)

            # Build prompt from messages
            prompt = self._build_chat_prompt(request.messages)

            if request.stream:
                return StreamingResponse(
                    self._stream_chat(optimizer, prompt, request, model_name),
                    media_type="text/event-stream",
                )

            output = optimizer.generate(
                prompt=prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )

            return ChatResponse(
                model=model_name,
                message=ChatMessage(role="assistant", content=output),
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )

        @self.app.post("/v1/completions")
        async def completions(request: CompletionRequest):
            """OpenAI-compatible text completions endpoint."""
            model_name = request.model or self._get_default_model()
            optimizer = self._get_optimizer(model_name)

            if request.stream:
                return StreamingResponse(
                    self._stream_completion(optimizer, request, model_name),
                    media_type="text/event-stream",
                )

            output = optimizer.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )

            return {
                "id": f"cmpl-{int(time.time())}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{
                    "text": output,
                    "index": 0,
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        @self.app.get("/health")
        async def health():
            return {"status": "healthy"}

        @self.app.post("/discover")
        async def rediscover():
            """Re-scan the system for models."""
            self.discovered_models = {
                m.name: m for m in self.discovery.discover_all()
            }
            return {
                "status": "discovery_complete",
                "models_found": len(self.discovered_models),
                "models": list(self.discovered_models.keys()),
            }

    def _get_default_model(self) -> str:
        """Get the first available model name."""
        if self.loaded_models:
            return next(iter(self.loaded_models))
        if self.discovered_models:
            return next(iter(self.discovered_models))
        raise HTTPException(status_code=400, detail="No models available. Load a model first.")

    def _get_optimizer(self, model_name: str):
        """Get optimizer for a model, loading if necessary."""
        # Try exact match first
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]

        # Try fuzzy match
        for name, opt in self.loaded_models.items():
            if model_name.lower() in name.lower():
                return opt

        # Try to load the model
        model = self.discovery.get_by_name(model_name)
        if model is None:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found. Load it first via POST /models/load"
            )

        from bites import Optimizer
        optimizer = Optimizer(model_name=model.name)
        self.loaded_models[model.name] = optimizer
        return optimizer

    def _build_chat_prompt(self, messages: List[ChatMessage]) -> str:
        """Build a prompt string from chat messages."""
        prompt_parts = []
        for msg in messages:
            if msg.role == "system":
                prompt_parts.append(f"<|system|>\n{msg.content}</s>")
            elif msg.role == "user":
                prompt_parts.append(f"<|user|>\n{msg.content}</s>")
            elif msg.role == "assistant":
                prompt_parts.append(f"<|assistant|>\n{msg.content}</s>")
        prompt_parts.append("<|assistant|>\n")
        return "\n".join(prompt_parts)

    async def _stream_chat(self, optimizer, prompt: str, request: ChatRequest, model_name: str):
        """Stream chat completion as SSE."""
        try:
            output = optimizer.generate(
                prompt=prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stream=True,
            )

            for token in output:
                chunk = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{
                        "delta": {"content": token},
                        "index": 0,
                        "finish_reason": None,
                    }],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

            # Send done signal
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    async def _stream_completion(self, optimizer, request: CompletionRequest, model_name: str):
        """Stream text completion as SSE."""
        try:
            output = optimizer.generate(
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                stream=True,
            )

            for token in output:
                chunk = {
                    "id": f"cmpl-{int(time.time())}",
                    "object": "text_completion.chunk",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{
                        "text": token,
                        "index": 0,
                        "finish_reason": None,
                    }],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    def run(self):
        """Start the server (blocking)."""
        logger.info(f"🚀 Starting Smaller Bites LLM Server on http://{self.host}:{self.port}")
        logger.info(f"📚 API docs: http://{self.host}:{self.port}/docs")
        uvicorn.run(self.app, host=self.host, port=self.port, log_level="info")

    def run_in_thread(self) -> threading.Thread:
        """Start the server in a background thread."""
        thread = threading.Thread(target=self.run, daemon=True)
        thread.start()
        return thread
