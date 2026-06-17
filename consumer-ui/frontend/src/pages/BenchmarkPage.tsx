import { useState, useEffect } from 'react'

interface BenchResult {
  model_name: string
  tokens_per_second: number
  peak_memory_mb: number
  score: number
  timestamp: string
}

export default function BenchmarkPage() {
  const [history, setHistory] = useState<BenchResult[]>([])
  const [running, setRunning] = useState(false)
  const [latest, setLatest] = useState<BenchResult | null>(null)

  useEffect(() => {
    fetch('/api/benchmark/history')
      .then(r => r.json())
      .then(data => setHistory(data.history || []))
      .catch(() => {})
  }, [])

  const run = async () => {
    setRunning(true)
    try {
      const res = await fetch('/api/benchmark/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_name: 'codellama:latest',
          backend: 'ollama',
          prompt: 'Explain quantum computing',
          max_new_tokens: 50,
        }),
      })
      const data = await res.json()
      setLatest(data)
      setHistory(prev => [...prev, data])
    } catch (e) {}
    setRunning(false)
  }

  return (
    <div style={{ padding: '24px' }}>
      <h2 style={{ fontSize: '1.5rem', fontWeight: 'bold', marginBottom: '16px' }}>Benchmark</h2>

      <div style={{ marginBottom: '24px', display: 'flex', gap: '12px' }}>
        <button
          onClick={run}
          disabled={running}
          style={{
            padding: '8px 20px',
            backgroundColor: running ? '#475569' : '#6366f1',
            color: '#fff',
            border: 'none',
            borderRadius: '8px',
            cursor: running ? 'not-allowed' : 'pointer',
          }}
        >
          {running ? 'Running...' : 'Run Benchmark'}
        </button>
      </div>

      {latest && (
        <div style={{ marginBottom: '24px', backgroundColor: '#1e293b', border: '1px solid #059669', borderRadius: '12px', padding: '16px' }}>
          <h3 style={{ fontWeight: 600, marginBottom: '12px' }}>Latest Result</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px' }}>
            <div style={{ backgroundColor: '#0f172a', borderRadius: '8px', padding: '12px' }}>
              <div style={{ fontSize: '12px', color: '#94a3b8' }}>Tokens/s</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 'bold' }}>{latest.tokens_per_second}</div>
            </div>
            <div style={{ backgroundColor: '#0f172a', borderRadius: '8px', padding: '12px' }}>
              <div style={{ fontSize: '12px', color: '#94a3b8' }}>Peak Memory</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 'bold' }}>{latest.peak_memory_mb} MB</div>
            </div>
            <div style={{ backgroundColor: '#0f172a', borderRadius: '8px', padding: '12px' }}>
              <div style={{ fontSize: '12px', color: '#94a3b8' }}>Score</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 'bold' }}>{latest.score}</div>
            </div>
            <div style={{ backgroundColor: '#0f172a', borderRadius: '8px', padding: '12px' }}>
              <div style={{ fontSize: '12px', color: '#94a3b8' }}>Model</div>
              <div style={{ fontSize: '0.875rem', fontWeight: 'bold' }}>{latest.model_name}</div>
            </div>
          </div>
        </div>
      )}

      <div style={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: '12px', overflow: 'hidden' }}>
        <table style={{ width: '100%', fontSize: '14px', borderCollapse: 'collapse' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid #334155', backgroundColor: '#0f172a' }}>
              {['Model', 'Tokens/s', 'Memory', 'Score', 'Time'].map(h => (
                <th key={h} style={{ textAlign: 'left', padding: '8px 16px', fontWeight: 600 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {history.map((b, i) => (
              <tr key={i} style={{ borderBottom: '1px solid #33415550' }}>
                <td style={{ padding: '8px 16px' }}>{b.model_name}</td>
                <td style={{ padding: '8px 16px' }}>{b.tokens_per_second}</td>
                <td style={{ padding: '8px 16px' }}>{b.peak_memory_mb} MB</td>
                <td style={{ padding: '8px 16px' }}>
                  <span style={{
                    fontSize: '12px',
                    padding: '2px 8px',
                    borderRadius: '9999px',
                    backgroundColor: b.score >= 80 ? '#22c55e20' : b.score >= 50 ? '#eab30820' : '#ef444420',
                    color: b.score >= 80 ? '#4ade80' : b.score >= 50 ? '#fde047' : '#f87171',
                  }}>
                    {b.score}
                  </span>
                </td>
                <td style={{ padding: '8px 16px', color: '#94a3b8' }}>{new Date(b.timestamp).toLocaleTimeString()}</td>
              </tr>
            ))}
            {history.length === 0 && (
              <tr><td colSpan={5} style={{ padding: '12px 16px', color: '#94a3b8' }}>No benchmarks yet. Click Run Benchmark.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
