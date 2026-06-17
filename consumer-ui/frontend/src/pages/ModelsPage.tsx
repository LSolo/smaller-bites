import { useState, useEffect } from 'react'

export default function ModelsPage() {
  const [models, setModels] = useState<any[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [downloading, setDownloading] = useState<Set<string>>(new Set())

  useEffect(() => {
    fetch('/api/models')
      .then(r => r.json())
      .then(data => {
        setModels(data.models || [])
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  const filtered = models.filter((m: any) =>
    m.name.toLowerCase().includes(search.toLowerCase())
  )

  const handleDelete = async (name: string) => {
    if (!confirm(`Delete model "${name}"? This cannot be undone.`)) return
    try {
      await fetch(`/api/models/delete?model_name=${encodeURIComponent(name)}`, { method: 'DELETE' })
      setModels(prev => prev.map((m: any) => m.name === name ? { ...m, installed: false } : m))
    } catch {}
  }

  const fmtBytes = (b: number) => {
    if (b < 1024 * 1024) return b + ' B'
    if (b < 1024 * 1024 * 1024) return (b / (1024 * 1024)).toFixed(1) + ' MB'
    return (b / (1024 * 1024 * 1024)).toFixed(1) + ' GB'
  }

  const handleDownload = async (name: string) => {
    setDownloading(prev => new Set(prev).add(name))
    try {
      await fetch(`/api/models/download?model_name=${encodeURIComponent(name)}`, { method: 'POST' })
      setModels(prev => prev.map((m: any) => m.name === name ? { ...m, installed: true } : m))
    } catch {}
    setDownloading(prev => { const n = new Set(prev); n.delete(name); return n })
  }

  return (
    <div style={{ padding: '28px', maxWidth: '1200px' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 700, color: '#f1f5f9', marginBottom: '4px' }}>Models</h2>
        <p style={{ fontSize: '14px', color: '#64748b' }}>Browse, install, and manage your local models</p>
      </div>

      <div style={{ marginBottom: '20px' }}>
        <input
          type="text"
          placeholder="Search models..."
          value={search}
          onChange={e => setSearch(e.target.value)}
          style={{
            width: '100%',
            maxWidth: '400px',
            padding: '10px 16px',
            borderRadius: '10px',
            border: '1px solid #334155',
            backgroundColor: '#0f172a',
            color: '#f1f5f9',
            fontSize: '14px',
            outline: 'none',
          }}
        />
      </div>

      {loading && <div style={{ color: '#64748b' }}>Loading models...</div>}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: '14px' }}>
        {filtered.map((m: any) => (
          <div
            key={m.name}
            style={{
              background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)',
              border: '1px solid rgba(255,255,255,0.06)',
              borderRadius: '16px',
              padding: '20px',
              transition: 'all 0.2s ease',
            }}
            onMouseEnter={e => {
              e.currentTarget.style.borderColor = 'rgba(99,102,241,0.2)'
              e.currentTarget.style.transform = 'translateY(-2px)'
              e.currentTarget.style.boxShadow = '0 12px 32px rgba(0,0,0,0.3)'
            }}
            onMouseLeave={e => {
              e.currentTarget.style.borderColor = 'rgba(255,255,255,0.06)'
              e.currentTarget.style.transform = 'translateY(0)'
              e.currentTarget.style.boxShadow = 'none'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
              <span style={{ fontWeight: 600, color: '#e2e8f0', fontSize: '15px', wordBreak: 'break-all' }}>{m.name}</span>
              {m.installed ? (
                <span style={{ fontSize: '11px', color: '#4ade80', backgroundColor: '#4ade8010', padding: '3px 10px', borderRadius: '20px', whiteSpace: 'nowrap' }}>Installed</span>
              ) : (
                <span style={{ fontSize: '11px', color: '#94a3b8', backgroundColor: '#334155', padding: '3px 10px', borderRadius: '20px', whiteSpace: 'nowrap' }}>Not Installed</span>
              )}
            </div>

            <div style={{ fontSize: '13px', color: '#64748b', lineHeight: 1.8, marginBottom: '12px' }}>
              <div>Size: <span style={{ color: '#94a3b8' }}>{fmtBytes(m.size)}</span></div>
              <div>Family: <span style={{ color: '#94a3b8' }}>{m.family || 'Unknown'}</span></div>
              <div>Params: <span style={{ color: '#94a3b8' }}>{m.parameter_size || '?'}</span></div>
              <div>Quant: <span style={{ color: '#94a3b8' }}>{m.quantization_level || '?'}</span></div>
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '12px' }}>
              {(m.capabilities || []).map((c: string) => (
                <span
                  key={c}
                  style={{ fontSize: '11px', textTransform: 'uppercase', backgroundColor: '#6366f110', color: '#818cf8', padding: '3px 8px', borderRadius: '6px' }}
                >
                  {c}
                </span>
              ))}
            </div>

            <div style={{ display: 'flex', gap: '8px' }}>
              {!m.installed && (
                <button
                  onClick={() => handleDownload(m.name)}
                  disabled={downloading.has(m.name)}
                  style={{
                    flex: 1,
                    padding: '8px',
                    borderRadius: '10px',
                    border: 'none',
                    background: downloading.has(m.name) ? '#475569' : '#6366f1',
                    color: '#fff',
                    fontSize: '13px',
                    cursor: downloading.has(m.name) ? 'not-allowed' : 'pointer',
                    transition: 'all 0.2s',
                  }}
                >
                  {downloading.has(m.name) ? 'Downloading...' : 'Download'}
                </button>
              )}
              {m.installed && (
                <button
                  onClick={() => handleDelete(m.name)}
                  style={{
                    flex: 1,
                    padding: '8px',
                    borderRadius: '10px',
                    border: '1px solid #ef4444',
                    background: '#ef444410',
                    color: '#f87171',
                    fontSize: '13px',
                    cursor: 'pointer',
                    transition: 'all 0.2s',
                  }}
                >
                  🗑️ Delete
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
