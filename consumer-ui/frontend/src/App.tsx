import { useState, useEffect } from 'react'
import './minimal.css'
import Dashboard from './pages/Dashboard'
import ModelsPage from './pages/ModelsPage'
import ChatPage from './pages/ChatPage'
import BenchmarkPage from './pages/BenchmarkPage'
import PresetsPage from './pages/PresetsPage'
import SettingsPage from './pages/SettingsPage'

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard')
  const [mobileOpen, setMobileOpen] = useState(false)

  useEffect(() => {
    console.log('[SB] App mounted, active tab:', activeTab)
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('/sw.js').catch(console.error)
    }
    try {
      const saved = localStorage.getItem('sb_chat_messages')
      if (saved) { (window as any).__persistedChat = JSON.parse(saved) }
    } catch {}
  }, [])

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey) {
        if (e.key === '1') { e.preventDefault(); setActiveTab('dashboard') }
        if (e.key === '2') { e.preventDefault(); setActiveTab('models') }
        if (e.key === '3') { e.preventDefault(); setActiveTab('chat') }
        if (e.key === '4') { e.preventDefault(); setActiveTab('benchmark') }
        if (e.key === '5') { e.preventDefault(); setActiveTab('presets') }
        if (e.key === '6') { e.preventDefault(); setActiveTab('settings') }
      }
      if (e.key === 'Escape') { setMobileOpen(false) }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [])

  const tabs = [
    { id: 'dashboard', label: 'Dashboard', icon: '📊' },
    { id: 'models', label: 'Models', icon: '🧠' },
    { id: 'chat', label: 'Chat', icon: '💬' },
    { id: 'benchmark', label: 'Benchmark', icon: '⚡' },
    { id: 'presets', label: 'Presets', icon: '⚙️' },
    { id: 'settings', label: 'Settings', icon: '🔧' },
  ]

  let PageComponent = Dashboard
  if (activeTab === 'models') PageComponent = ModelsPage
  else if (activeTab === 'benchmark') PageComponent = BenchmarkPage
  else if (activeTab === 'presets') PageComponent = PresetsPage
  else if (activeTab === 'chat') PageComponent = ChatPage
  else if (activeTab === 'settings') PageComponent = SettingsPage

  return (
    <div style={{ display: 'flex', height: '100vh', width: '100vw', overflow: 'hidden', backgroundColor: '#030712', color: '#f8fafc' }}>
      {mobileOpen && <div style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)', zIndex: 40 }} onClick={() => setMobileOpen(false)} />}

      <aside
        style={{
          width: '220px',
          flexShrink: 0,
          display: 'flex',
          flexDirection: 'column',
          background: 'linear-gradient(180deg, #0f172a 0%, #020617 100%)',
          borderRight: '1px solid #1e3a5f',
          boxShadow: '4px 0 24px rgba(0,0,0,0.4)',
          position: 'relative',
          zIndex: 50,
        }}
      >
        <div style={{ padding: '20px 16px', borderBottom: '1px solid #1e3a5f', display: 'flex', alignItems: 'center', gap: '10px' }}>
          <div style={{ width: '36px', height: '36px', borderRadius: '10px', background: 'linear-gradient(135deg, #6366f1, #8b5cf6)', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '18px', boxShadow: '0 2px 8px rgba(99,102,241,0.4)' }}>🦷</div>
          <div>
            <h1 style={{ fontSize: '16px', fontWeight: 700, color: '#e2e8f0', letterSpacing: '-0.02em' }}>Smaller Bites</h1>
            <p style={{ fontSize: '10px', color: '#64748b', marginTop: '2px' }}>Run massive LLMs on tiny hardware</p>
          </div>
        </div>

        <nav style={{ flex: 1, padding: '12px 8px', display: 'flex', flexDirection: 'column', gap: '2px' }}>
          {tabs.map((t) => {
            const active = activeTab === t.id
            return (
              <button
                key={t.id}
                onClick={() => { setActiveTab(t.id); setMobileOpen(false) }}
                style={{
                  width: '100%',
                  textAlign: 'left',
                  padding: '10px 14px',
                  borderRadius: '10px',
                  fontSize: '14px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '10px',
                  transition: 'all 0.2s ease',
                  border: 'none',
                  cursor: 'pointer',
                  background: active ? 'linear-gradient(90deg, rgba(99,102,241,0.15), rgba(139,92,246,0.05))' : 'transparent',
                  color: active ? '#c7d2fe' : '#94a3b8',
                  boxShadow: active ? 'inset 2px 0 0 #6366f1' : 'none',
                }}
              >
                <span>{t.icon}</span>
                <span style={{ fontWeight: active ? 600 : 500 }}>{t.label}</span>
              </button>
            )
          })}
        </nav>

        <div style={{ padding: '12px 16px', borderTop: '1px solid #1e3a5f' }}>
          <div style={{ fontSize: '11px', color: '#475569' }}>v2.0.0 · Powered by Ollama</div>
        </div>
      </aside>

      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px', padding: '12px 20px', background: 'linear-gradient(90deg, #0f172a, #020617)', borderBottom: '1px solid #1e3a5f' }}>
          <button onClick={() => setMobileOpen(true)} style={{ background: 'none', border: 'none', color: '#e2e8f0', fontSize: '20px', cursor: 'pointer' }}>☰</button>
          <span style={{ fontSize: '15px', fontWeight: 600, color: '#e2e8f0' }}>Smaller Bites</span>
        </div>
        <main style={{ flex: 1, overflow: 'auto', backgroundColor: '#030712' }}>
          <PageComponent />
        </main>
      </div>
    </div>
  )
}
