import { useState, useEffect } from 'react'

const ICONS: Record<string, string> = {
  laptop_8gb: '💻',
  gaming_pc_16gb: '🎮',
  raspberry_pi_4gb: '🥧',
  phone_4gb: '📱',
  phone_4gb_extreme: '📴',
  android_4gb: '🤖',
  custom: '⚙️',
}

const GRADIENTS: Record<string, string> = {
  laptop_8gb: 'linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%)',
  gaming_pc_16gb: 'linear-gradient(135deg, #8b5cf6 0%, #6d28d9 100%)',
  raspberry_pi_4gb: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
  phone_4gb: 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)',
  phone_4gb_extreme: 'linear-gradient(135deg, #ef4444 0%, #b91c1c 100%)',
  android_4gb: 'linear-gradient(135deg, #06b6d4 0%, #0891b2 100%)',
  custom: 'linear-gradient(135deg, #64748b 0%, #475569 100%)',
}

function Sparkline({ data, color }: { data: number[]; color: string }) {
  if (data.length < 2) return <div style={{ height: '80px', color: '#475569', fontSize: '12px', display: 'flex', alignItems: 'center' }}>Collecting data...</div>
  const max = Math.max(...data, 1)
  const min = Math.min(...data, 0)
  const range = max - min || 1
  const w = 300
  const h = 80
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1)) * w
    const y = h - ((v - min) / range) * h
    return `${x},${y}`
  }).join(' ')
  return (
    <svg width="100%" height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
      <polygon points={`0,${h} ${pts} ${w},${h}`} fill={`${color}10`} />
      <polyline points={pts} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export default function Dashboard() {
  const [presets, setPresets] = useState<any[]>([])
  const [memory, setMemory] = useState({ ram_used: 0, ram_total: 0, vram_used: 0 })
  const [ramHistory, setRamHistory] = useState<number[]>([])
  const [vramHistory, setVramHistory] = useState<number[]>([])
  const [wsConnected, setWsConnected] = useState(false)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/hardware/presets')
      .then(r => r.json())
      .then(data => {
        setPresets(data.presets || [])
        setLoading(false)
      })
      .catch(() => setLoading(false))

    const ws = new WebSocket('ws://localhost:8000/ws')
    ws.onopen = () => {
      ws.send(JSON.stringify({ action: 'start_monitoring' }))
      setWsConnected(true)
    }
    ws.onmessage = (ev) => {
      try {
        const d = JSON.parse(ev.data)
        if (d.type === 'memory_update') {
          setMemory({
            ram_used: d.ram_used_gb || 0,
            ram_total: d.ram_total_gb || 0,
            vram_used: d.vram_used_gb || 0,
          })
          setRamHistory(prev => [...prev.slice(-59), d.ram_used_gb || 0])
          setVramHistory(prev => [...prev.slice(-59), d.vram_used_gb || 0])
        }
      } catch {}
    }
    ws.onclose = () => setWsConnected(false)

    return () => { ws.close() }
  }, [])

  const applyPreset = async (id: string) => {
    try {
      await fetch('/api/hardware/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset: id }),
      })
    } catch {}
  }

  return (
    <div style={{ padding: '28px', maxWidth: '1200px' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 700, color: '#f1f5f9', marginBottom: '4px' }}>Dashboard</h2>
        <p style={{ fontSize: '14px', color: '#64748b' }}>Choose your hardware preset to get started</p>
      </div>

      <div style={{ marginBottom: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
          <div style={{ width: '4px', height: '20px', background: 'linear-gradient(180deg, #6366f1, #8b5cf6)', borderRadius: '2px' }} />
          <h3 style={{ fontSize: '14px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Hardware Presets</h3>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: '14px', marginBottom: '32px' }}>
        {loading && (
          <div style={{ color: '#64748b', fontSize: '14px' }}>Loading presets...</div>
        )}
        {presets.map((p: any) => (
          <button
            key={p.id}
            onClick={() => applyPreset(p.id)}
            style={{
              position: 'relative',
              padding: '20px',
              borderRadius: '16px',
              border: '1px solid rgba(255,255,255,0.06)',
              background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)',
              cursor: 'pointer',
              textAlign: 'left',
              transition: 'all 0.2s ease',
              overflow: 'hidden',
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.transform = 'translateY(-2px)'
              e.currentTarget.style.boxShadow = '0 12px 32px rgba(0,0,0,0.3)'
              e.currentTarget.style.borderColor = 'rgba(99,102,241,0.2)'
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.transform = 'translateY(0)'
              e.currentTarget.style.boxShadow = '0 4px 12px rgba(0,0,0,0.2)'
              e.currentTarget.style.borderColor = 'rgba(255,255,255,0.06)'
            }}
          >
            <div
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                right: 0,
                height: '3px',
                background: GRADIENTS[p.id] || GRADIENTS.custom,
                borderRadius: '16px 16px 0 0',
              }}
            />
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '10px' }}>
              <div
                style={{
                  width: '40px',
                  height: '40px',
                  borderRadius: '12px',
                  background: GRADIENTS[p.id] || GRADIENTS.custom,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: '20px',
                  boxShadow: '0 4px 12px rgba(0,0,0,0.3)',
                }}
              >
                {ICONS[p.id] || ICONS.custom}
              </div>
              <div style={{ fontSize: '13px', fontWeight: 600, color: '#e2e8f0' }}>{p.name}</div>
            </div>
            <div style={{ fontSize: '12px', color: '#64748b', lineHeight: 1.5 }}>{p.description}</div>
          </button>
        ))}
      </div>

      <div style={{ marginBottom: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
          <div style={{ width: '4px', height: '20px', background: 'linear-gradient(180deg, #10b981, #059669)', borderRadius: '2px' }} />
          <h3 style={{ fontSize: '14px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Memory Monitor</h3>
          <div style={{ display: 'flex', alignItems: 'center', gap: '4px', marginLeft: 'auto' }}>
            <div style={{ width: '8px', height: '8px', borderRadius: '50%', background: wsConnected ? '#10b981' : '#ef4444' }} />
            <span style={{ fontSize: '12px', color: '#64748b' }}>{wsConnected ? 'Live' : 'Disconnected'}</span>
          </div>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '14px', marginBottom: '32px' }}>
        <div
          style={{
            background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)',
            border: '1px solid rgba(255,255,255,0.06)',
            borderRadius: '16px',
            padding: '20px',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#e2e8f0' }}>RAM Usage</span>
            <span style={{ fontSize: '13px', color: '#94a3b8' }}>{memory.ram_used.toFixed(2)} / {memory.ram_total.toFixed(1)} GB</span>
          </div>
          <Sparkline data={ramHistory} color="#10b981" />
          <div style={{ width: '100%', background: '#1e293b', borderRadius: '6px', height: '6px', marginTop: '12px' }}>
            <div style={{ height: '6px', borderRadius: '6px', background: 'linear-gradient(90deg, #10b981, #059669)', width: `${Math.min((memory.ram_used / Math.max(memory.ram_total, 1)) * 100, 100)}%`, transition: 'width 0.5s' }} />
          </div>
        </div>

        <div
          style={{
            background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)',
            border: '1px solid rgba(255,255,255,0.06)',
            borderRadius: '16px',
            padding: '20px',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#e2e8f0' }}>VRAM Usage</span>
            <span style={{ fontSize: '13px', color: '#94a3b8' }}>{memory.vram_used.toFixed(2)} GB</span>
          </div>
          <Sparkline data={vramHistory} color="#6366f1" />
          <div style={{ width: '100%', background: '#1e293b', borderRadius: '6px', height: '6px', marginTop: '12px' }}>
            <div style={{ height: '6px', borderRadius: '6px', background: 'linear-gradient(90deg, #6366f1, #8b5cf6)', width: `${Math.min(memory.vram_used * 10, 100)}%`, transition: 'width 0.5s' }} />
          </div>
        </div>
      </div>

      <div style={{ background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)', border: '1px solid rgba(255,255,255,0.06)', borderRadius: '16px', padding: '20px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
          <div style={{ width: '4px', height: '20px', background: 'linear-gradient(180deg, #a855f7, #7c3aed)', borderRadius: '2px' }} />
          <h3 style={{ fontSize: '14px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Quick Actions</h3>
        </div>
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          {[
            { label: 'Open Chat', icon: '💬' },
            { label: 'Browse Models', icon: '🧠' },
            { label: 'Run Speed Test', icon: '⚡' },
          ].map(a => (
            <button
              key={a.label}
              style={{
                padding: '10px 18px',
                borderRadius: '10px',
                border: 'none',
                background: '#6366f1',
                color: '#fff',
                fontSize: '13px',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                transition: 'all 0.2s',
              }}
              onMouseEnter={e => e.currentTarget.style.background = '#818cf8'}
              onMouseLeave={e => e.currentTarget.style.background = '#6366f1'}
            >
              <span>{a.icon}</span>
              {a.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
