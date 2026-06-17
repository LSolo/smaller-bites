import { useState, useEffect } from 'react'

export default function PresetsPage() {
  const [presets, setPresets] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/presets')
      .then(r => r.json())
      .then(data => {
        setPresets(data.presets || [])
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  const applyPreset = async (id: string) => {
    try {
      await fetch('/api/presets/' + id + '/star', { method: 'POST' })
      setPresets(prev => prev.map(p => p.id === id ? { ...p, stars: p.stars + 1 } : p))
    } catch {}
  }

  return (
    <div style={{ padding: '24px' }}>
      <h2 style={{ fontSize: '1.5rem', fontWeight: 'bold', marginBottom: '16px' }}>Presets Gallery</h2>
      {loading && <div style={{ color: '#94a3b8' }}>Loading presets...</div>}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))', gap: '16px' }}>
        {presets.map((p: any) => (
          <div
            key={p.id}
            style={{
              backgroundColor: '#1e293b',
              border: '1px solid #334155',
              borderRadius: '12px',
              padding: '16px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
              <span style={{ fontWeight: 600, color: '#f8fafc' }}>{p.name}</span>
              <button
                onClick={() => applyPreset(p.id)}
                style={{ fontSize: '12px', backgroundColor: '#334155', color: '#94a3b8', border: 'none', padding: '4px 8px', borderRadius: '6px', cursor: 'pointer' }}
              >
                Star {p.stars}
              </button>
            </div>
            <div style={{ fontSize: '13px', color: '#94a3b8', marginBottom: '8px' }}>{p.description}</div>
            <div style={{ fontSize: '12px', color: '#64748b', marginBottom: '8px' }}>
              By {p.author} | Model: {p.model_name} | HW: {p.hardware_preset}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
