import { useState } from 'react'

const LANGUAGES = [
  { code: 'en', name: 'English', flag: '🇺🇸' },
  { code: 'es', name: 'Español', flag: '🇪🇸' },
  { code: 'zh', name: '中文', flag: '🇨🇳' },
  { code: 'de', name: 'Deutsch', flag: '🇩🇪' },
  { code: 'fr', name: 'Français', flag: '🇫🇷' },
  { code: 'ja', name: '日本語', flag: '🇯🇵' },
]

const THEMES = [
  { id: 'dark', label: 'Dark', icon: '🌙' },
  { id: 'light', label: 'Light', icon: '☀️' },
  { id: 'system', label: 'System', icon: '🖥️' },
]

export default function SettingsPage() {
  const [theme, setTheme] = useState('dark')
  const [highContrast, setHighContrast] = useState(false)
  const [lang, setLang] = useState('en')
  const [notifications, setNotifications] = useState(true)
  const [autoUpdate, setAutoUpdate] = useState(true)
  const [ollamaUrl, setOllamaUrl] = useState(() => {
    try { return localStorage.getItem('sb_ollama_url') || 'http://localhost:11434' } catch { return 'http://localhost:11434' }
  })

  const saveOllamaUrl = (url: string) => {
    setOllamaUrl(url)
    try { localStorage.setItem('sb_ollama_url', url) } catch {}
  }

  return (
    <div style={{ padding: '28px', maxWidth: '800px' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 700, color: '#f1f5f9', marginBottom: '4px' }}>Settings</h2>
        <p style={{ fontSize: '14px', color: '#64748b' }}>Customize your experience</p>
      </div>

      <Section icon="🎨" title="Appearance">
        <div style={{ marginBottom: '16px' }}>
          <label style={{ fontSize: '13px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '10px' }}>Theme</label>
          <div style={{ display: 'flex', gap: '10px' }}>
            {THEMES.map(t => (
              <button
                key={t.id}
                onClick={() => setTheme(t.id)}
                style={{
                  flex: 1,
                  padding: '12px',
                  borderRadius: '12px',
                  border: theme === t.id ? '1px solid #6366f1' : '1px solid #334155',
                  background: theme === t.id ? 'linear-gradient(135deg, #6366f115, #8b5cf610)' : '#0f172a',
                  color: theme === t.id ? '#c7d2fe' : '#94a3b8',
                  cursor: 'pointer',
                  transition: 'all 0.2s',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  gap: '8px',
                }}
              >
                <span>{t.icon}</span>
                <span style={{ fontSize: '14px', fontWeight: 500 }}>{t.label}</span>
              </button>
            ))}
          </div>
        </div>
        <Toggle label="High Contrast Mode" description="Increase contrast for better visibility" checked={highContrast} onChange={setHighContrast} />
      </Section>

      <Section icon="🌍" title="Language">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '10px' }}>
          {LANGUAGES.map(l => (
            <button
              key={l.code}
              onClick={() => setLang(l.code)}
              style={{
                padding: '12px',
                borderRadius: '10px',
                border: lang === l.code ? '1px solid #6366f1' : '1px solid #334155',
                background: lang === l.code ? 'linear-gradient(135deg, #6366f115, #8b5cf610)' : '#0f172a',
                color: lang === l.code ? '#c7d2fe' : '#94a3b8',
                cursor: 'pointer',
                transition: 'all 0.2s',
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
              }}
            >
              <span style={{ fontSize: '20px' }}>{l.flag}</span>
              <span style={{ fontSize: '14px' }}>{l.name}</span>
            </button>
          ))}
        </div>
      </Section>

      <Section icon="🔗" title="Ollama Instance">
        <label style={{ fontSize: '13px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '10px' }}>Server URL</label>
        <div style={{ display: 'flex', gap: '10px' }}>
          <input
            type="text"
            value={ollamaUrl}
            onChange={e => saveOllamaUrl(e.target.value)}
            placeholder="http://localhost:11434"
            style={{
              flex: 1,
              padding: '10px 14px',
              borderRadius: '10px',
              border: '1px solid #334155',
              background: '#0f172a',
              color: '#f1f5f9',
              fontSize: '14px',
              outline: 'none',
            }}
          />
          <button
            style={{
              padding: '10px 16px',
              borderRadius: '10px',
              border: 'none',
              background: '#6366f1',
              color: '#fff',
              fontSize: '13px',
              cursor: 'pointer',
            }}
            onClick={() => alert(`Will attempt to connect to: ${ollamaUrl}`)}
          >
            Test Connection
          </button>
        </div>
        <p style={{ fontSize: '12px', color: '#64748b', marginTop: '8px' }}>Point to a remote Ollama instance on your network (e.g. http://192.168.1.50:11434)</p>
      </Section>

      <Section icon="🔔" title="Notifications">
        <Toggle label="Enable Notifications" description="Show desktop alerts for completed tasks" checked={notifications} onChange={setNotifications} />
        <Toggle label="Auto-Update Models" description="Automatically check for and download model updates" checked={autoUpdate} onChange={setAutoUpdate} />
      </Section>

      <Section icon="💾" title="Storage Management">
        <div style={{ background: '#0f172a', borderRadius: '12px', padding: '16px', border: '1px solid #334155' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
            <div>
              <div style={{ fontSize: '14px', fontWeight: 500, color: '#e2e8f0' }}>Cache Size</div>
              <div style={{ fontSize: '12px', color: '#64748b' }}>Temporary files from model downloads</div>
            </div>
            <div style={{ fontSize: '14px', color: '#94a3b8' }}>~245 MB</div>
          </div>
          <button
            style={{
              padding: '8px 16px',
              borderRadius: '8px',
              border: '1px solid #ef4444',
              background: '#ef444410',
              color: '#f87171',
              fontSize: '13px',
              cursor: 'pointer',
              transition: 'all 0.2s',
            }}
            onMouseEnter={e => e.currentTarget.style.background = '#ef444420'}
            onMouseLeave={e => e.currentTarget.style.background = '#ef444410'}
          >
            🗑️ Clear Cache
          </button>
        </div>
      </Section>

      <Section icon="ℹ️" title="About">
        <div style={{ fontSize: '14px', color: '#94a3b8', lineHeight: 2 }}>
          <div><span style={{ color: '#64748b' }}>Version:</span> 2.0.0</div>
          <div><span style={{ color: '#64748b' }}>Backend:</span> Ollama + Transformers</div>
          <div><span style={{ color: '#64748b' }}>License:</span> MIT</div>
          <div><span style={{ color: '#64748b' }}>Built with:</span> React + FastAPI + Ollama</div>
        </div>
      </Section>
    </div>
  )
}

function Section({ icon, title, children }: { icon: string; title: string; children: React.ReactNode }) {
  return (
    <div
      style={{
        background: 'linear-gradient(145deg, #0f172a 0%, #1e293b 100%)',
        border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: '16px',
        padding: '20px',
        marginBottom: '16px',
        transition: 'all 0.2s',
      }}
      onMouseEnter={e => {
        e.currentTarget.style.borderColor = 'rgba(99,102,241,0.15)'
        e.currentTarget.style.boxShadow = '0 8px 24px rgba(0,0,0,0.2)'
      }}
      onMouseLeave={e => {
        e.currentTarget.style.borderColor = 'rgba(255,255,255,0.06)'
        e.currentTarget.style.boxShadow = 'none'
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '16px' }}>
        <span style={{ fontSize: '20px' }}>{icon}</span>
        <h3 style={{ fontSize: '16px', fontWeight: 600, color: '#e2e8f0' }}>{title}</h3>
      </div>
      {children}
    </div>
  )
}

function Toggle({ label, description, checked, onChange }: { label: string; description: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 0' }}>
      <div>
        <div style={{ fontSize: '14px', fontWeight: 500, color: '#e2e8f0' }}>{label}</div>
        <div style={{ fontSize: '12px', color: '#64748b', marginTop: '2px' }}>{description}</div>
      </div>
      <button
        onClick={() => onChange(!checked)}
        style={{
          width: '44px',
          height: '24px',
          borderRadius: '12px',
          border: 'none',
          cursor: 'pointer',
          background: checked ? '#6366f1' : '#334155',
          position: 'relative',
          transition: 'all 0.2s',
        }}
      >
        <div
          style={{
            position: 'absolute',
            top: '2px',
            left: checked ? '22px' : '2px',
            width: '20px',
            height: '20px',
            borderRadius: '50%',
            background: '#fff',
            transition: 'all 0.2s',
            boxShadow: '0 2px 4px rgba(0,0,0,0.2)',
          }}
        />
      </button>
    </div>
  )
}
