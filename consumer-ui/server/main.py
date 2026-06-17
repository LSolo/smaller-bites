from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import asyncio
import json
import psutil
import time
import threading
from datetime import datetime
from pathlib import Path
import sys

# Add parent dir to path so we can import smaller-bites
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from bites.optimizer import Optimizer
from bites.adapters import OllamaAdapter

app = FastAPI(title="Smaller Bites - Consumer UI", version="2.0.0")

# ============ MODELS ============

from enum import Enum

class HardwarePreset(str, Enum):
    LAPTOP_8GB = "laptop_8gb"
    GAMING_PC_16GB = "gaming_pc_16gb"
    RASPBERRY_PI_4GB = "raspberry_pi_4gb"
    CUSTOM = "custom"

class GenerateRequest(BaseModel):
    prompt: str
    model_name: str = "codellama:latest"
    max_new_tokens: int = 200
    temperature: float = 0.7
    top_p: float = 0.9
    backend: str = "ollama"

class HardwareConfig(BaseModel):
    preset: str
    max_vram_gb: Optional[float] = None
    max_ram_gb: Optional[float] = None
    device: str = "auto"
    quantization: str = "auto"
    offload_strategy: str = "layer_streaming"

class ModelInfo(BaseModel):
    name: str
    size: int
    family: str
    parameter_size: str
    quantization_level: str
    capabilities: List[str]
    installed: bool = False

class BenchmarkResult(BaseModel):
    model_name: str
    backend: str
    tokens_per_second: float
    peak_memory_mb: float
    avg_latency_ms: float
    score: int
    timestamp: str

class Preset(BaseModel):
    id: str
    name: str
    description: str
    hardware_preset: str
    model_name: str
    config: Dict[str, Any]
    author: str
    stars: int = 0
    created_at: str

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model_name: str = "codellama:latest"
    max_new_tokens: int = 500
    temperature: float = 0.7

# ============ STATE ============

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def broadcast(self, message: dict):
        disconnected = []
        for conn in self.active_connections:
            try:
                await conn.send_json(message)
            except:
                disconnected.append(conn)
        for conn in disconnected:
            if conn in self.active_connections:
                self.active_connections.remove(conn)

manager = ConnectionManager()

# Active optimizer instance
active_optimizer: Optional[Optimizer] = None
monitoring = False

# In-memory stores
presets_db: List[Preset] = [
    Preset(
        id="1",
        name="Budget Laptop Setup",
        description="Optimized for 8GB RAM laptops using Q4 quantization",
        hardware_preset="laptop_8gb",
        model_name="codellama:latest",
        config={"quantization": "q4_k_m", "offload_strategy": "layer_streaming"},
        author="smallerbites_team",
        stars=142,
        created_at="2026-06-01T00:00:00Z"
    ),
    Preset(
        id="2",
        name="Gaming Beast Mode",
        description="Max performance on 16GB+ gaming rigs",
        hardware_preset="gaming_pc_16gb",
        model_name="dolphin-llama3:latest",
        config={"quantization": "q8_0", "offload_strategy": "none"},
        author="gamer_ai",
        stars=89,
        created_at="2026-06-05T00:00:00Z"
    ),
    Preset(
        id="3",
        name="Pi Minimal",
        description="Ultra-lightweight config for Raspberry Pi 4",
        hardware_preset="raspberry_pi_4gb",
        model_name="hf.co/afrideva/TinyLlama-1.1B-Chat-v0.4-GGUF:Q4_K_M",
        config={"quantization": "q4_k_m", "offload_strategy": "disk_cache"},
        author="pi_enthusiast",
        stars=234,
        created_at="2026-06-08T00:00:00Z"
    ),
    Preset(
        id="4",
        name="Phone 4GB Lite",
        description="Barely-there config for 4GB smartphones. Runs 1.7B Q3 with minimal overhead.",
        hardware_preset="phone_4gb",
        model_name="hf.co/prism-ml/Bonsai-1.7B-gguf:latest",
        config={"quantization": "q3_k_m", "offload_strategy": "layer_streaming", "kv_cache_compression": True, "speculative_decoding": False},
        author="mobile_ai",
        stars=312,
        created_at="2026-06-12T00:00:00Z"
    ),
    Preset(
        id="5",
        name="Phone 4GB Extreme",
        description="Maximum compression for 4GB phones. 1.1B Q2_K with chunked streaming.",
        hardware_preset="phone_4gb_extreme",
        model_name="hf.co/afrideva/TinyLlama-1.1B-Chat-v0.4-GGUF:Q2_K",
        config={"quantization": "q2_k", "offload_strategy": "layer_streaming", "kv_cache_compression": True, "speculative_decoding": False},
        author="mobile_ai",
        stars=198,
        created_at="2026-06-15T00:00:00Z"
    ),
    Preset(
        id="6",
        name="Android 4GB Standard",
        description="Balanced quality-speed tradeoff for mid-range Android with 4GB.",
        hardware_preset="android_4gb",
        model_name="gemma3:4b",
        config={"quantization": "q4_k_m", "offload_strategy": "layer_streaming", "kv_cache_compression": True, "speculative_decoding": False},
        author="droid_builder",
        stars=445,
        created_at="2026-06-15T00:00:00Z"
    ),
]

benchmark_history: List[BenchmarkResult] = []

# ============ MEMORY MONITOR ============

async def memory_monitor_loop():
    """Broadcast memory usage every second."""
    global monitoring
    while monitoring:
        mem = psutil.virtual_memory()
        vram = 0.0
        try:
            import torch
            if torch.cuda.is_available():
                vram = torch.cuda.memory_allocated() / (1024**3)
        except:
            pass
        
        payload = {
            "type": "memory_update",
            "timestamp": datetime.utcnow().isoformat(),
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_percent": mem.percent,
            "vram_used_gb": round(vram, 2),
        }
        await manager.broadcast(payload)
        await asyncio.sleep(1)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            if msg.get("action") == "start_monitoring":
                global monitoring
                monitoring = True
                asyncio.create_task(memory_monitor_loop())
            elif msg.get("action") == "stop_monitoring":
                monitoring = False
    except WebSocketDisconnect:
        manager.disconnect(websocket)

# ============ HARDWARE PRESETS ============

PRESET_CONFIGS = {
    "laptop_8gb": {
        "max_vram_gb": 0,
        "max_ram_gb": 6,
        "device": "cpu",
        "quantization": "q4_k_m",
        "offload_strategy": "layer_streaming",
        "kv_cache_compression": True,
        "speculative_decoding": True,
    },
    "gaming_pc_16gb": {
        "max_vram_gb": 8,
        "max_ram_gb": 12,
        "device": "cuda",
        "quantization": "q8_0",
        "offload_strategy": "none",
        "kv_cache_compression": True,
        "speculative_decoding": True,
    },
    "raspberry_pi_4gb": {
        "max_vram_gb": 0,
        "max_ram_gb": 3,
        "device": "cpu",
        "quantization": "q4_k_m",
        "offload_strategy": "disk_cache",
        "kv_cache_compression": True,
        "speculative_decoding": False,
    },
    "phone_4gb": {
        "max_vram_gb": 0,
        "max_ram_gb": 2.5,
        "device": "cpu",
        "quantization": "q3_k_m",
        "offload_strategy": "layer_streaming",
        "kv_cache_compression": True,
        "speculative_decoding": False,
    },
    "phone_4gb_extreme": {
        "max_vram_gb": 0,
        "max_ram_gb": 2.0,
        "device": "cpu",
        "quantization": "q2_k",
        "offload_strategy": "layer_streaming",
        "kv_cache_compression": True,
        "speculative_decoding": False,
    },
    "android_4gb": {
        "max_vram_gb": 0,
        "max_ram_gb": 3,
        "device": "cpu",
        "quantization": "q4_k_m",
        "offload_strategy": "layer_streaming",
        "kv_cache_compression": True,
        "speculative_decoding": False,
    },
    "custom": {
        "max_vram_gb": None,
        "max_ram_gb": None,
        "device": "auto",
        "quantization": "auto",
        "offload_strategy": "adaptive",
        "kv_cache_compression": True,
        "speculative_decoding": True,
    },
}

@app.get("/api/hardware/presets")
def get_hardware_presets():
    return {
        "presets": [
            {"id": "laptop_8gb", "name": "Laptop (8GB RAM)", "icon": "💻", "description": "Optimized for laptops with limited memory"},
            {"id": "gaming_pc_16gb", "name": "Gaming PC (16GB+)", "icon": "🎮", "description": "High performance on gaming rigs"},
            {"id": "raspberry_pi_4gb", "name": "Raspberry Pi (4GB)", "icon": "🥧", "description": "Ultra-lightweight for embedded devices"},
            {"id": "phone_4gb", "name": "Phone 4GB Lite", "icon": "📱", "description": "Minimal overhead for 4GB smartphones"},
            {"id": "phone_4gb_extreme", "name": "Phone 4GB Extreme", "icon": "📴", "description": "Maximum compression for 4GB phones"},
            {"id": "android_4gb", "name": "Android 4GB Standard", "icon": "🤖", "description": "Balanced quality-speed for mid-range Android"},
            {"id": "custom", "name": "Custom", "icon": "⚙️", "description": "Configure your own settings"},
        ]
    }

@app.post("/api/hardware/apply")
def apply_hardware_preset(config: HardwareConfig):
    preset = PRESET_CONFIGS.get(config.preset, PRESET_CONFIGS["custom"])
    if config.preset == "custom":
        preset["max_vram_gb"] = config.max_vram_gb
        preset["max_ram_gb"] = config.max_ram_gb
    return {"applied": True, "config": preset}

# ============ MODEL BROWSER ============

@app.get("/api/models")
def list_models():
    """List available models from Ollama."""
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        data = resp.json()
        models = []
        for m in data.get("models", []):
            details = m.get("details", {})
            models.append(ModelInfo(
                name=m.get("name", ""),
                size=m.get("size", 0),
                family=details.get("family", ""),
                parameter_size=details.get("parameter_size", ""),
                quantization_level=details.get("quantization_level", ""),
                capabilities=m.get("capabilities", ["completion"]),
                installed=True,
            ).dict())
        return {"models": models}
    except Exception as e:
        # Fallback with popular models if Ollama isn't reachable
        return {"models": [
            {"name": "llama3.2", "size": 2097152000, "family": "llama", "parameter_size": "3B", "quantization_level": "Q4_K_M", "capabilities": ["completion"], "installed": False},
            {"name": "codellama:latest", "size": 3825910662, "family": "llama", "parameter_size": "7B", "quantization_level": "Q4_0", "capabilities": ["completion"], "installed": True},
            {"name": "dolphin-llama3:latest", "size": 4661235994, "family": "llama", "parameter_size": "8B", "quantization_level": "Q4_0", "capabilities": ["completion"], "installed": True},
            {"name": "gemma3:4b", "size": 3338801804, "family": "gemma3", "parameter_size": "4.3B", "quantization_level": "Q4_K_M", "capabilities": ["completion"], "installed": True},
        ]}

@app.post("/api/models/download")
def download_model(model_name: str, background_tasks: BackgroundTasks):
    """Queue a model download via Ollama."""
    def do_download():
        import subprocess
        subprocess.run(["ollama", "pull", model_name], capture_output=True)
    background_tasks.add_task(do_download)
    return {"status": "queued", "model": model_name}

# ============ GENERATION ============

@app.post("/api/generate")
def generate(req: GenerateRequest):
    global active_optimizer
    try:
        if req.backend == "ollama":
            opt = Optimizer(
                model_name=req.model_name,
                backend="ollama",
                max_vram_gb=0,
                max_ram_gb=8,
                kv_cache_compression=False,
                speculative_decoding=False,
                offload_strategy="none",
            )
            result = opt.generate(req.prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
            opt.unload()
            return {"text": result, "tokens_generated": len(result.split())}
        else:
            opt = Optimizer(
                model_name=req.model_name,
                max_ram_gb=8,
                quantization="auto",
            )
            result = opt.generate(req.prompt, max_new_tokens=req.max_new_tokens, temperature=req.temperature, top_p=req.top_p)
            opt.unload()
            return {"text": result, "tokens_generated": len(result.split())}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============ CHAT ============

@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        adapter = OllamaAdapter(req.model_name)
        adapter.load()
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        result = adapter.chat(
            messages=messages,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
        adapter.unload()
        return {"message": {"role": "assistant", "content": result}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============ BENCHMARK ============

@app.post("/api/benchmark/run")
def run_benchmark(req: GenerateRequest):
    import time
    start = time.time()
    mem_before = psutil.virtual_memory().used
    
    try:
        opt = Optimizer(
            model_name=req.model_name,
            backend=req.backend,
            max_vram_gb=0,
            max_ram_gb=8,
            kv_cache_compression=False,
            speculative_decoding=False,
            offload_strategy="none",
        )
        result = opt.generate("Explain artificial intelligence in simple terms.", max_new_tokens=50, temperature=0.7)
        opt.unload()
        
        elapsed = time.time() - start
        tokens = len(result.split())
        tps = tokens / elapsed if elapsed > 0 else 0
        mem_after = psutil.virtual_memory().used
        peak_mem = abs(mem_after - mem_before) / (1024**2)
        
        score = min(int(tps * 10) + int((1000 / max(peak_mem, 1)) * 5), 100)
        
        bench = BenchmarkResult(
            model_name=req.model_name,
            backend=req.backend,
            tokens_per_second=round(tps, 2),
            peak_memory_mb=round(peak_mem, 2),
            avg_latency_ms=round((elapsed / max(tokens, 1)) * 1000, 2),
            score=score,
            timestamp=datetime.utcnow().isoformat(),
        )
        benchmark_history.append(bench)
        return bench.dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/benchmark/history")
def get_benchmark_history():
    return {"history": [b.dict() for b in benchmark_history[-20:]]}

# ============ PRESETS GALLERY ============

@app.get("/api/presets")
def list_presets():
    return {"presets": [p.dict() for p in presets_db]}

@app.post("/api/presets")
def create_preset(preset: Preset):
    preset.id = str(len(presets_db) + 1)
    preset.created_at = datetime.utcnow().isoformat()
    presets_db.append(preset)
    return {"created": True, "preset": preset.dict()}

@app.post("/api/presets/{preset_id}/star")
def star_preset(preset_id: str):
    for p in presets_db:
        if p.id == preset_id:
            p.stars += 1
            return {"stars": p.stars}
    raise HTTPException(status_code=404, detail="Preset not found")

# ============ STATIC FILES & SPA ============

# Serve React build files
build_dir = Path(__file__).parent / "dist"
if build_dir.exists():
    app.mount("/", StaticFiles(directory=str(build_dir), html=True), name="static")

@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    index = build_dir / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Smaller Bites API is running. Build the frontend with npm run build."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
