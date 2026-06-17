# Smaller Bites — Consumer UI

Run massive LLMs on tiny hardware. A modern web dashboard for the Smaller Bites inference optimizer, powered by Ollama.

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Backend](https://img.shields.io/badge/backend-FastAPI-009688)
![Frontend](https://img.shields.io/badge/frontend-React+TypeScript-61dafb)

---

## Features

| Feature | Description |
|---------|-------------|
| 🔧 **Hardware Presets** | One-click configs for Laptop, Gaming PC, Raspberry Pi, Android, and phones |
| 📊 **Live Memory Charts** | Real-time SVG sparklines for RAM and VRAM usage via WebSocket |
| 🧠 **Model Browser** | Browse, search, filter, and download models from Ollama |
| 💬 **Chat Interface** | Full chat with message persistence, model selector, and voice input |
| ⚡ **Benchmark Mode** | Run speed tests, track scores, and maintain a performance leaderboard |
| ⚙️ **Community Presets** | Share and discover optimized configurations |
| 🌍 **Multi-Language** | English, Español, 中文, Deutsch, Français, 日本語 |
| 🌗 **Themes** | Dark, Light, System, and High Contrast modes |
| 📱 **PWA Ready** | Install to home screen, offline fallback, service worker |
| 🖥️ **Desktop App** | Tauri configuration for native Windows/Mac/Linux builds |
| 🗑️ **Model Management** | Download and delete models with confirmation |
| ⌨️ **Keyboard Shortcuts** | `Ctrl+1-6` for tabs, `Esc` to close panels |
| 🐳 **Docker Support** | Multi-stage Dockerfile + docker-compose for easy deployment |
| 🔗 **Multi-Instance** | Connect to remote Ollama servers via configurable URL |

---

## Quick Start

### Prerequisites

- Node.js 22+
- Python 3.11+
- Ollama running locally or remotely

### Backend

```bash
cd consumer-ui/server
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### Frontend (Development)

```bash
cd consumer-ui/frontend
npm install
npm run dev
```

The app will be available at `http://localhost:5173` with the API at `http://localhost:8000`.

### Production Build

```bash
cd consumer-ui/frontend
npm run build
```

Static files are emitted to `consumer-ui/frontend/dist/`.

### Docker

```bash
docker-compose up --build
```

Access the app at `http://localhost`.

---

## Architecture

```
smaller-bites/
├── bites/              # Core inference optimizer library
│   ├── adapters/       # Ollama, Transformers, ONNX adapters
│   ├── quantization/   # Q2_K through Q8_0, mixed-precision
│   ├── stream/         # Progressive layer streaming
│   └── utils/          # Async I/O, profilers
│
├── consumer-ui/        # Full-stack consumer application
│   ├── server/         # FastAPI backend
│   │   ├── main.py     # REST + WebSocket endpoints
│   │   ├── benchmark_scheduler.py  # Automated benchmarks
│   │   └── requirements.txt
│   └── frontend/       # React + TypeScript frontend
│       ├── src/
│       │   ├── pages/  # Dashboard, Models, Chat, Benchmark, Presets, Settings
│       │   ├── App.tsx # Main router with keyboard shortcuts
│       │   └── minimal.css
│       └── dist/       # Production build output
│
├── Dockerfile          # Multi-stage production build
├── docker-compose.yml  # Orchestrated deployment
└── tauri/              # Desktop app configuration
```

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl + 1` | Dashboard |
| `Ctrl + 2` | Models |
| `Ctrl + 3` | Chat |
| `Ctrl + 4` | Benchmark |
| `Ctrl + 5` | Presets |
| `Ctrl + 6` | Settings |
| `Esc` | Close panels / Back |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/hardware/presets` | List hardware configurations |
| POST | `/api/hardware/apply` | Apply a preset |
| GET | `/api/models` | List installed/downloadable models |
| POST | `/api/models/download` | Queue model download |
| POST | `/api/generate` | Generate text |
| POST | `/api/chat` | Chat completion |
| POST | `/api/benchmark/run` | Run benchmark |
| GET | `/api/benchmark/history` | Get benchmark history |
| GET | `/api/presets` | List community presets |
| WS | `/ws` | Real-time memory monitoring |

---

## Hardware Presets

| Preset | Target Hardware | Quantization |
|--------|-----------------|--------------|
| Laptop (8GB) | Intel i5, 8GB RAM | Q4_K_M |
| Gaming PC (16GB+) | RTX-class GPU | Q8_0 |
| Raspberry Pi (4GB) | ARM SBC | Q4_K_M + disk cache |
| Phone 4GB Lite | Mid-range smartphone | Q3_K_M |
| Phone 4GB Extreme | Budget smartphone | Q2_K |
| Android 4GB Standard | Mid-range Android | Q4_K_M |

---

## Roadmap

- [ ] Automatic model pruning based on usage
- [ ] Federated model sharing between instances
- [ ] Advanced prompt templates and system roles
- [ ] GPU temperature monitoring
- [ ] Distributed inference across multiple devices

---

## License

MIT © 2026 Smaller Bites Contributors
