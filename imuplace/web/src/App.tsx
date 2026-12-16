import { useMemo, useState, type ReactNode } from 'react'
import { Boxes, FileCode2, WifiOff } from 'lucide-react'
import { loadPayload } from './data/payload'
import type { Dominant, Payload } from './data/types'
import { Header } from './components/Header'
import { TabBar, type TabId } from './components/TabBar'
import { GlossaryDrawer } from './components/GlossaryDrawer'
import { PlacementLab } from './tabs/PlacementLab'
import { BudgetTab } from './tabs/BudgetTab'
import { EvidenceTab } from './tabs/EvidenceTab'
import { EmptyState } from './components/ui'
import {
  coverageScore,
  deviceList,
  jointReadings,
  meanOverEval,
  optimalDevicesForK,
} from './lib/metrics'

export default function App() {
  const [loaded] = useState(loadPayload)
  const [tab, setTab] = useState<TabId>('lab')
  const [dominant, setDominant] = useState<Dominant>('right')
  const [selected, setSelected] = useState<Set<string>>(() => {
    const initial = loaded.data ? optimalDevicesForK(loaded.data, 'right', 3) : null
    return new Set(deviceList(initial ?? 'wrist+pocket+ear'))
  })
  const [glossaryOpen, setGlossaryOpen] = useState(false)
  const [glossaryTerm, setGlossaryTerm] = useState<string | null>(null)

  const payload = loaded.data
  const readings = useMemo(
    () => (payload ? jointReadings(payload, dominant, selected) : []),
    [payload, dominant, selected],
  )
  const mean = useMemo(() => meanOverEval(readings), [readings])
  const score = coverageScore(mean)
  const blindCount = useMemo(
    () =>
      payload
        ? readings.filter((r) => !r.ignored && r.loss > payload.meta.thresholds.yellow).length
        : 0,
    [payload, readings],
  )

  const openGlossary = (term?: string) => {
    setGlossaryTerm(term ?? null)
    setGlossaryOpen(true)
  }

  const goTab = (next: TabId) => {
    setTab(next)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const apply = (devices: string) => {
    setSelected(new Set(deviceList(devices)))
    if (tab !== 'lab') {
      setTab('lab')
      window.scrollTo({ top: 0, behavior: 'smooth' })
    }
  }

  const toggle = (name: string) => {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  }

  if (!payload) {
    return (
      <EmptyShell
        title={loaded.source === 'error' ? '实验数据解析失败' : '这个 HTML 还没有烘焙实验数据'}
      >
        {loaded.source === 'error' ? (
          <p>
            #payload 不是合法 JSON：<span className="font-mono text-[11px]">{loaded.error}</span>
          </p>
        ) : (
          <>
            <p>
              页面模板里的 <code className="rounded bg-canvas px-1.5 py-0.5 font-mono text-[11px]">#payload</code>{' '}
              仍是占位符。用 Python 导出一次即可把实验数据内联进来：
            </p>
            <p className="mt-3 inline-block rounded-md bg-ink px-3 py-2 font-mono text-[11.5px] text-white">
              python -m imuplace.cli export-html
            </p>
            <p className="mt-3">
              本地开发时运行 <code className="font-mono text-[11px]">npm run dev</code>，会使用内置的快照与合成回放，不会访问网络。
            </p>
          </>
        )}
      </EmptyShell>
    )
  }

  return (
    <div className="min-h-screen bg-canvas">
      <Header payload={payload} source={loaded.source === 'baked' ? 'baked' : 'dev'} onGlossary={() => openGlossary()} onGoTab={goTab} />
      <TabBar tab={tab} onChange={goTab} />

      <main id="main">
        <div key={tab} role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} className="tab-enter">
          {tab === 'lab' ? (
            <PlacementLab
              payload={payload}
              dominant={dominant}
              onDominant={setDominant}
              selected={selected}
              onToggle={toggle}
              onApply={apply}
              onClear={() => setSelected(new Set())}
              readings={readings}
              score={score}
              blindCount={blindCount}
              onGlossary={openGlossary}
            />
          ) : null}
          {tab === 'budget' ? (
            <BudgetTab
              payload={payload}
              dominant={dominant}
              onDominant={setDominant}
              selected={selected}
              onToggle={toggle}
              onApply={apply}
              onGlossary={openGlossary}
            />
          ) : null}
          {tab === 'evidence' ? <EvidenceTab payload={payload} onGlossary={openGlossary} /> : null}
        </div>
      </main>

      <Footer payload={payload} source={loaded.source === 'baked' ? 'baked' : 'dev'} score={score} />
      <GlossaryDrawer
        open={glossaryOpen}
        term={glossaryTerm}
        onClose={() => setGlossaryOpen(false)}
      />
    </div>
  )
}

function Footer({
  payload,
  source,
  score,
}: {
  payload: Payload
  source: 'baked' | 'dev'
  score: number
}) {
  return (
    <footer className="mt-12 bg-ink-stage text-white">
      <div className="mx-auto grid max-w-[1440px] grid-cols-1 gap-8 px-5 py-10 md:grid-cols-[1.3fr_1fr_1fr] md:px-8">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white/10">
              <Boxes size={15} aria-hidden="true" />
            </span>
            <div>
              <div className="text-[12px] font-semibold tracking-[0.08em]">IMUPLACE STUDIO</div>
              <div className="text-[9.5px] tracking-[0.14em] text-white/35">OFFLINE · SINGLE FILE</div>
            </div>
          </div>
          <p className="mt-3 max-w-[42ch] text-[11.5px] leading-relaxed text-white/50">
            把 24 关节静态支撑度、18 个候选点位、预算曲线和真实动作回放放在同一个离线页面里。
            颜色只代表静态部位支撑度；逐帧动态误差请看动作证据页。
          </p>
          <div className="mt-3 flex flex-wrap gap-2 text-[10px] text-white/45">
            <span className="rounded-full border border-white/10 px-2 py-1">0 网络请求</span>
            <span className="rounded-full border border-white/10 px-2 py-1">系统字体</span>
            <span className="rounded-full border border-white/10 px-2 py-1">
              当前评分 {score}/100
            </span>
          </div>
        </div>

        <div>
          <div className="text-[9.5px] tracking-[0.12em] text-white/35">数据来源</div>
          <ul className="mt-2 space-y-1.5 text-[11px] leading-relaxed text-white/55">
            <li>官方 IMUCoCo 转移损失图 · 24×6890</li>
            <li>D1 2cm / 5cm 容差 · 18 个点位</li>
            <li>D2 最优组合 · k=1…6</li>
            <li>Phase 1 真实 GAE / 边缘 benchmark</li>
            <li>Phase 3 OptiTrack 骨架回放</li>
          </ul>
        </div>

        <div>
          <div className="text-[9.5px] tracking-[0.12em] text-white/35">构建信息</div>
          <div className="mt-2 space-y-1.5 font-mono text-[10.5px] leading-relaxed text-white/45">
            <div>generated · {payload.meta.generated_at.replace('T', ' ')}</div>
            <div>loss map · {payload.meta.loss_map}</div>
            <div>
              joints · {payload.joints.names.length} · ignored {payload.joints.ignored.length}
            </div>
            <div>source · {source === 'baked' ? 'baked payload' : 'dev snapshot'}</div>
            <div>gpu · {payload.phase1?.gpu ?? '—'}</div>
          </div>
          <div className="mt-3 flex items-center gap-1.5 text-[10px] text-white/35">
            <WifiOff size={12} aria-hidden="true" />
            打开即用 · 可离线分发
          </div>
        </div>
      </div>
      <div className="border-t border-white/8 px-5 py-3 text-center text-[10px] text-white/25 md:px-8">
        IMUCoCo · imuplace · 本页只呈现实验数据，不作为临床或运动表现诊断依据
      </div>
    </footer>
  )
}

function EmptyShell({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-canvas">
      <header className="border-b border-hairline px-5 py-5 md:px-8">
        <div className="mx-auto flex max-w-[1440px] items-center gap-2 text-[12px] font-semibold tracking-[0.08em] text-stone">
          <FileCode2 size={16} aria-hidden="true" />
          IMUPLACE · PLACEMENT STUDIO
        </div>
      </header>
      <main id="main" className="flex flex-1 items-center px-5 py-16">
        <div className="mx-auto w-full">
          <EmptyState title={title}>{children}</EmptyState>
        </div>
      </main>
      <div className="px-5 pb-8 text-center text-[10.5px] text-mute">
        离线单文件 · 无远程字体 / 脚本 / 图片
      </div>
    </div>
  )
}
