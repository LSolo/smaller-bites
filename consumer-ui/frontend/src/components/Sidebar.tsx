import { useTranslation } from 'react-i18next'
import {
  LayoutDashboard,
  Box,
  MessageSquare,
  BarChart3,
  SlidersHorizontal,
  Settings,
} from 'lucide-react'

interface SidebarProps {
  activeTab: string
  onTabChange: (tab: string) => void
}

const navItems = [
  { id: 'dashboard', icon: LayoutDashboard, labelKey: 'dashboard' },
  { id: 'models', icon: Box, labelKey: 'models' },
  { id: 'chat', icon: MessageSquare, labelKey: 'chat' },
  { id: 'benchmark', icon: BarChart3, labelKey: 'benchmark' },
  { id: 'presets', icon: SlidersHorizontal, labelKey: 'presets' },
  { id: 'settings', icon: Settings, labelKey: 'settings' },
]

export default function Sidebar({ activeTab, onTabChange }: SidebarProps) {
  const { t } = useTranslation()

  return (
    <aside className="w-16 md:w-56 flex-shrink-0 bg-[var(--color-surface)] border-r border-[var(--color-border)] flex flex-col transition-all duration-200" role="navigation" aria-label="Main navigation">
      <div className="p-3 md:p-4 border-b border-[var(--color-border)]">
        <div className="hidden md:block">
          <h1 className="text-lg font-bold text-[var(--color-primary)] truncate" title={t('appTitle')}>{t('appTitle')}</h1>
          <p className="text-xs text-[var(--color-text-muted)] mt-0.5 truncate">{t('tagline')}</p>
        </div>
        <div className="md:hidden text-center font-bold text-[var(--color-primary)] text-xl" aria-hidden="true">SB</div>
      </div>
      <nav className="flex-1 py-2 space-y-0.5" role="menu">
        {navItems.map((item) => {
          const Icon = item.icon
          const active = activeTab === item.id
          return (
            <button
              key={item.id}
              onClick={() => onTabChange(item.id)}
              role="menuitem"
              aria-current={active ? 'page' : undefined}
              className={`w-full flex items-center gap-3 px-3 py-2.5 md:px-4 text-sm transition-colors outline-none focus-visible:ring-2 focus-visible:ring-[var(--color-primary)] ${
                active
                  ? 'bg-[var(--color-primary)]/10 text-[var(--color-primary)] border-r-2 border-[var(--color-primary)]'
                  : 'text-[var(--color-text-muted)] hover:bg-[var(--color-surface-hover)] hover:text-[var(--color-text)]'
              }`}
              title={t(item.labelKey)}
            >
              <Icon size={18} aria-hidden="true" />
              <span className="hidden md:inline truncate">{t(item.labelKey)}</span>
            </button>
          )
        })}
      </nav>
    </aside>
  )
}
