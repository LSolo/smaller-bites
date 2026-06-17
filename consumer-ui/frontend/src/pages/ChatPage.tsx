import { useState, useRef, useEffect } from 'react'

interface Msg { role: 'user' | 'assistant'; content: string }

export default function ChatPage() {
  const [messages, setMessages] = useState<Msg[]>(() => {
    try {
      const saved = localStorage.getItem('sb_chat_messages')
      return saved ? JSON.parse(saved) : []
    } catch { return [] }
  })
  const [input, setInput] = useState('')
  const [generating, setGenerating] = useState(false)
  const [model, setModel] = useState(localStorage.getItem('sb_chat_model') || 'codellama:latest')
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [messages, generating])

  useEffect(() => {
    localStorage.setItem('sb_chat_messages', JSON.stringify(messages))
  }, [messages])

  useEffect(() => {
    localStorage.setItem('sb_chat_model', model)
  }, [model])

  const send = async () => {
    if (!input.trim() || generating) return
    const userMsg = input.trim()
    setInput('')
    setMessages(prev => [...prev, { role: 'user', content: userMsg }])
    setGenerating(true)

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: [...messages, { role: 'user', content: userMsg }].map(m => ({ role: m.role, content: m.content })),
          model_name: model,
          max_new_tokens: 300,
          temperature: 0.7,
        }),
      })
      const data = await res.json()
      if (data.message) {
        setMessages(prev => [...prev, { role: 'assistant', content: data.message.content }])
      } else {
        setMessages(prev => [...prev, { role: 'assistant', content: 'Error: No response.' }])
      }
    } catch {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Error: Could not reach the model.' }])
    }
    setGenerating(false)
  }

  const exportChat = () => {
    const md = messages.map(m => `**${m.role}**: ${m.content}`).join('\n\n')
    const blob = new Blob([md], { type: 'text/markdown' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `chat-${new Date().toISOString().slice(0, 10)}.md`
    a.click()
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <div style={{ padding: '16px 28px', borderBottom: '1px solid #1e3a5f', display: 'flex', justifyContent: 'space-between', alignItems: 'center', background: 'linear-gradient(90deg, #0f172a, #020617)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span style={{ fontSize: '20px' }}>💬</span>
          <span style={{ fontWeight: 600, fontSize: '16px' }}>Chat</span>
        </div>
        <div style={{ display: 'flex', gap: '10px' }}>
          <select
            value={model}
            onChange={e => setModel(e.target.value)}
            style={{ padding: '6px 12px', borderRadius: '8px', border: '1px solid #334155', background: '#0f172a', color: '#f1f5f9', fontSize: '13px' }}
          >
            <option value="codellama:latest">codellama</option>
            <option value="dolphin-llama3:latest">dolphin-llama3</option>
            <option value="gemma3:4b">gemma3:4b</option>
          </select>
          <button
            onClick={exportChat}
            disabled={messages.length === 0}
            style={{ padding: '6px 12px', borderRadius: '8px', border: '1px solid #334155', background: '#1e293b', color: '#94a3b8', fontSize: '13px', cursor: 'pointer' }}
          >Export</button>
          <button
            onClick={() => setMessages([])}
            style={{ padding: '6px 12px', borderRadius: '8px', border: '1px solid #334155', background: '#1e293b', color: '#94a3b8', fontSize: '13px', cursor: 'pointer' }}
          >Clear</button>
        </div>
      </div>

      <div ref={scrollRef} style={{ flex: 1, overflowY: 'auto', padding: '28px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
        {messages.length === 0 && (
          <div style={{ textAlign: 'center', color: '#475569', marginTop: '40px' }}>
            <div style={{ fontSize: '48px', marginBottom: '16px', opacity: 0.3 }}>🤖</div>
            <p>Start a new conversation</p>
          </div>
        )}
        {messages.map((msg, i) => (
          <div
            key={i}
            style={{
              display: 'flex',
              justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start',
              gap: '10px',
            }}
          >
            {msg.role !== 'user' && (
              <div style={{ width: '28px', height: '28px', borderRadius: '50%', background: '#6366f120', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, marginTop: '4px' }}>
                🤖
              </div>
            )}
            <div
              style={{
                maxWidth: '70%',
                padding: '12px 16px',
                borderRadius: msg.role === 'user' ? '16px 16px 4px 16px' : '16px 16px 16px 4px',
                background: msg.role === 'user' ? '#6366f1' : '#1e293b',
                color: '#f1f5f9',
                fontSize: '14px',
                lineHeight: 1.5,
                border: msg.role === 'user' ? 'none' : '1px solid #334155',
              }}
            >
              {msg.content}
            </div>
            {msg.role === 'user' && (
              <div style={{ width: '28px', height: '28px', borderRadius: '50%', background: '#10b98120', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, marginTop: '4px' }}>
                👤
              </div>
            )}
          </div>
        ))}
        {generating && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#64748b', fontSize: '14px' }}>
            <span>⏳</span> Typing...
          </div>
        )}
      </div>

      <div style={{ padding: '16px 28px', borderTop: '1px solid #1e3a5f' }}>
        <div style={{ display: 'flex', gap: '10px' }}>
          <input
            type="text"
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && send()}
            placeholder="Type your message..."
            style={{
              flex: 1,
              padding: '12px 16px',
              borderRadius: '12px',
              border: '1px solid #334155',
              background: '#0f172a',
              color: '#f1f5f9',
              fontSize: '14px',
              outline: 'none',
            }}
          />
          <button
            onClick={send}
            disabled={!input.trim() || generating}
            style={{
              padding: '12px 20px',
              borderRadius: '12px',
              border: 'none',
              background: input.trim() && !generating ? '#6366f1' : '#475569',
              color: '#fff',
              fontSize: '14px',
              cursor: input.trim() && !generating ? 'pointer' : 'not-allowed',
              transition: 'all 0.2s',
            }}
          >
            Send
          </button>
        </div>
      </div>
    </div>
  )
}
