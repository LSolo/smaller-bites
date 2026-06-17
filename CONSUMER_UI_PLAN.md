# Consumer UI Enhancement Plan for Smaller-Bites

## Goal
Transform `smaller-bites` from a developer library into a consumer-friendly application with a modern web dashboard.

## Features to Implement

### 1. Web Dashboard with One-Click Start Screen
- Hardware presets: Laptop 8GB, Gaming PC 16GB, Raspberry Pi 4GB, Custom
- Auto-configures quantization/offloading based on selection
- Clean onboarding wizard for first-time users

### 2. Visual Memory Monitoring
- Real-time charts for RAM and VRAM usage
- Tokens-per-second display
- Memory savings comparison (before/after optimization)
- Historical timeline of resource usage

### 3. Model Browser with One-Click Download
- Grid of popular models with cards showing specs
- Filter by size, capability, popularity
- Memory requirement preview with optimization estimates
- One-click download/install via Ollama integration
- Progress bars for downloads

### 4. Benchmark Mode
- Before/after speed test
- Compare native vs optimized inference
- Score/rating system with visual badge
- Export/shareable results

### 5. Responsive Mobile-First Design
- PWA-ready (service worker, manifest)
- Works on phones, tablets, desktops
- Queue jobs from phone while desktop processes

### 6. Community Presets Gallery
- Save/load configuration profiles
- Share presets publicly
- Search/filter by hardware+model combination
- Star/favorite system

### 7. Simplified Chat Interface
- Clean distraction-free chat window
- Theme support (light/dark/solarized)
- Export conversations (PDF, Markdown, JSON)
- Chat history browser

### 8. Automatic Update & Model Management
- Check for app updates
- Background model downloads
- Storage usage breakdown with cleanup suggestions
- Auto-remove unused model files

### 9. Multi-Language & Accessibility
- i18n support (English, Spanish, Chinese, German, French, Japanese)
- Screen reader compatible markup
- Keyboard navigation shortcuts
- High contrast mode

## Tech Stack
- React + TypeScript + Tailwind CSS
- Next.js or Vite for bundling
- shadcn/ui components
- Recharts for memory graphs
- react-i18next for localization
- zustand for state management
- Socket.io or SSE for real-time updates
- Integration with existing smaller-bites Python backend via FastAPI wrapper

## Architecture
- `/consumer-ui/` - React frontend
- `/consumer-ui/server/` - FastAPI Python backend that wraps smaller-bites
- Communication via WebSocket for real-time metrics
- The Python backend exposes endpoints:
  - POST /api/generate
  - GET /api/models (list available)
  - POST /api/models/download
  - GET /api/memory (stream SSE for real-time)
  - POST /api/benchmark/run
  - GET /api/presets
  - POST /api/presets

## Implementation Priority
1. FastAPI backend skeleton + WebSocket memory streaming
2. Dashboard shell + hardware preset selector
3. Model browser + download integration
4. Chat interface
5. Benchmark mode
6. Presets gallery
7. Auto-update + model management
8. Responsive/mobile polish
9. i18n + accessibility
