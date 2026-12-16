import { Boxes, Clapperboard, Coins } from 'lucide-react'
import { cx } from '../lib/cx'

export type TabId = 'lab' | 'budget' | 'evidence'

export const TABS: Array<{
  id: TabId
  label: string
  hint: string
  icon: typeof Boxes
}> = [
  { id: 'lab', label: '佩戴实验室', hint: '3D 选位 · 随时点开', icon: Boxes },
  { id: 'budget', label: '预算与防偏', hint: '买几颗 · 会漂多少', icon: Coins },
  { id: 'evidence', label: '真实动作证据', hint: '回放 · 论文复现', icon: Clapperboard },
]

export function TabBar({
  tab,
  onChange,
}: {
  tab: TabId
  onChange: (tab: TabId) => void
}) {
  return (
    <div className="sticky top-0 z-30 border-b border-hairline bg-canvas/92 backdrop-blur-md">
      <div
        className="mx-auto flex max-w-[1440px] items-center gap-2 overflow-x-auto px-5 py-3 md:px-8"
        role="tablist"
        aria-label="实验台视图"
      >
        {TABS.map(({ id, label, hint, icon: Icon }) => {
          const active = id === tab
          return (
            <button
              key={id}
              role="tab"
              aria-selected={active}
              aria-controls={`panel-${id}`}
              id={`tab-${id}`}
              type="button"
              onClick={() => onChange(id)}
              className={cx(
                'inline-flex shrink-0 items-center gap-2 rounded-full border px-3 py-2 text-left transition-colors sm:gap-2.5 sm:px-4',
                active
                  ? 'border-ink bg-ink text-white'
                  : 'border-hairline bg-surface text-stone hover:border-stone/30',
              )}
            >
              <Icon size={16} strokeWidth={1.7} aria-hidden="true" className="hidden sm:block" />
              <span className="leading-tight">
                <span className="block text-[13px] font-semibold">{label}</span>
                <span
                  className={cx(
                    'hidden text-[10.5px] sm:block',
                    active ? 'text-white/55' : 'text-ash',
                  )}
                >
                  {hint}
                </span>
              </span>
            </button>
          )
        })}
        <div className="ml-auto hidden shrink-0 items-center gap-2 text-[11px] text-ash lg:flex">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald" aria-hidden="true" />
          18 个候选点位 · 24 关节 · 完全离线
        </div>
      </div>
    </div>
  )
}
