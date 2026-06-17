import { create } from 'zustand'

export interface HardwareConfig {
  preset: string
  max_vram_gb: number | null
  max_ram_gb: number | null
  device: string
  quantization: string
  offload_strategy: string
}

export interface MemorySnapshot {
  timestamp: string
  ram_used_gb: number
  ram_total_gb: number
  ram_percent: number
  vram_used_gb: number
}

export interface ModelInfo {
  name: string
  size: number
  family: string
  parameter_size: string
  quantization_level: string
  capabilities: string[]
  installed: boolean
}

export interface BenchmarkResult {
  model_name: string
  backend: string
  tokens_per_second: number
  peak_memory_mb: number
  avg_latency_ms: number
  score: number
  timestamp: string
}

export interface Preset {
  id: string
  name: string
  description: string
  hardware_preset: string
  model_name: string
  config: Record<string, any>
  author: string
  stars: number
  created_at: string
}

interface AppState {
  theme: 'dark' | 'light'
  highContrast: boolean
  lang: string
  ws: WebSocket | null
  memoryHistory: MemorySnapshot[]
  isMonitoring: boolean
  activeModel: string
  hardwareConfig: HardwareConfig | null
  models: ModelInfo[]
  presets: Preset[]
  benchmarks: BenchmarkResult[]
  chatMessages: { role: string; content: string }[]
  isGenerating: boolean

  setTheme: (t: 'dark' | 'light') => void
  setHighContrast: (v: boolean) => void
  setLang: (l: string) => void
  setWs: (ws: WebSocket | null) => void
  addMemorySnapshot: (s: MemorySnapshot) => void
  setMonitoring: (v: boolean) => void
  setActiveModel: (m: string) => void
  setHardwareConfig: (c: HardwareConfig | null) => void
  setModels: (m: ModelInfo[]) => void
  setPresets: (p: Preset[]) => void
  setBenchmarks: (b: BenchmarkResult[]) => void
  addChatMessage: (msg: { role: string; content: string }) => void
  clearChat: () => void
  setGenerating: (v: boolean) => void
}

export const useStore = create<AppState>((set) => ({
  theme: 'dark',
  highContrast: false,
  lang: 'en',
  ws: null,
  memoryHistory: [],
  isMonitoring: false,
  activeModel: '',
  hardwareConfig: null,
  models: [],
  presets: [],
  benchmarks: [],
  chatMessages: [],
  isGenerating: false,

  setTheme: (t) => set({ theme: t }),
  setHighContrast: (v) => set({ highContrast: v }),
  setLang: (l) => set({ lang: l }),
  setWs: (ws) => set({ ws }),
  addMemorySnapshot: (s) =>
    set((state) => ({
      memoryHistory: [...state.memoryHistory.slice(-60), s],
    })),
  setMonitoring: (v) => set({ isMonitoring: v }),
  setActiveModel: (m) => set({ activeModel: m }),
  setHardwareConfig: (c) => set({ hardwareConfig: c }),
  setModels: (m) => set({ models: m }),
  setPresets: (p) => set({ presets: p }),
  setBenchmarks: (b) => set({ benchmarks: b }),
  addChatMessage: (msg) =>
    set((state) => ({ chatMessages: [...state.chatMessages, msg] })),
  clearChat: () => set({ chatMessages: [] }),
  setGenerating: (v) => set({ isGenerating: v }),
}))
