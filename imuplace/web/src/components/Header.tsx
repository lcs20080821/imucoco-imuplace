import { useLayoutEffect, useMemo, useRef } from 'react'
import gsap from 'gsap'
import { BookOpen, Cpu, Move3d } from 'lucide-react'
import type { Payload } from '../data/types'
import { KpiCard, Pill } from './ui'
import { marginalFor, num, standardThreeLoss } from '../lib/metrics'

function prefersReduced() {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function Header({
  payload,
  source,
  onGlossary,
  onGoTab,
}: {
  payload: Payload
  source: 'baked' | 'dev'
  onGlossary: () => void
  onGoTab: (tab: 'lab' | 'budget' | 'evidence') => void
}) {
  const root = useRef<HTMLDivElement>(null)

  const stats = useMemo(() => {
    const wrist = payload.tolerance.right?.wrist?.base
    const chest = payload.tolerance.right?.a2_torso?.base
    const reduction = wrist && chest ? (1 - chest / wrist) * 100 : 41.8
    const right = marginalFor(payload, 'right')
    const k3 = right.find((r) => r.k === 3)
    const std = standardThreeLoss(payload, 'right')
    const better = k3 && std ? (1 - k3.mean_loss / std) * 100 : 13.7
    const bench = payload.phase1?.benchmark?.table ?? []
    const gpu60 = bench.filter(
      (r) =>
        String(r.device).toLowerCase().includes('cuda') && num(r.seq_len) === 60,
    )
    const fpsRows = gpu60.map((r) => num(r.effective_fps)).filter((v): v is number => v != null)
    const gpu =
      gpu60.find((r) => num(r.k) === 3) ??
      bench.find((r) => String(r.device).toLowerCase().includes('cuda')) ??
      null
    return {
      reduction,
      better,
      fps: fpsRows.length ? fpsRows.reduce((a, b) => a + b, 0) / fpsRows.length : null,
      vram: num(gpu?.peak_vram_mb),
    }
  }, [payload])

  useLayoutEffect(() => {
    if (prefersReduced() || !root.current) return
    const ctx = gsap.context(() => {
      gsap.ticker.lagSmoothing(0)
      gsap.from('[data-hero]', {
        y: 18,
        duration: 0.7,
        stagger: 0.09,
        ease: 'power3.out',
        clearProps: 'transform',
      })
      gsap.from('[data-kpi]', {
        y: 14,
        duration: 0.6,
        stagger: 0.07,
        delay: 0.18,
        ease: 'power2.out',
        clearProps: 'transform',
      })
    }, root)
    return () => ctx.revert()
  }, [])

  return (
    <header ref={root} className="border-b border-hairline">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4 px-5 py-4 md:px-8">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-full bg-ink text-white">
            <Move3d size={17} strokeWidth={1.6} aria-hidden="true" />
          </div>
          <div className="leading-tight">
            <div className="text-[13px] font-semibold tracking-[0.08em] text-stone">IMUPLACE</div>
            <div className="hidden text-[10.5px] tracking-[0.14em] text-ash sm:block">
              WEARABLE PLACEMENT STUDIO
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="hidden items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1.5 text-[11px] text-ash sm:inline-flex">
            <Cpu size={12} aria-hidden="true" />
            {payload.phase1?.gpu ?? '离线单文件'}
            {source === 'dev' ? <span className="text-[#8a5c12]">· DEV</span> : null}
          </span>
          <Pill variant="quiet" size="sm" onClick={onGlossary} aria-label="打开指标科普">
            <BookOpen size={14} aria-hidden="true" />
            指标科普
          </Pill>
        </div>
      </div>

      <div className="mx-auto max-w-[1440px] px-5 pb-9 pt-8 md:px-8 md:pb-12 md:pt-12">
        <div className="max-w-[880px]">
          <div data-hero className="eyebrow">
            IMUCoCo · 任意位置 IMU 姿态感知
          </div>
          <h1
            data-hero
            className="mt-4 text-[38px] leading-[1.06] tracking-[-0.02em] text-ink sm:text-[50px] md:text-[62px]"
          >
            放对位置，
            <br className="sm:hidden" />
            身体才被真正读懂。
          </h1>
          <p
            data-hero
            className="mt-5 max-w-[58ch] text-balance text-[15px] leading-[1.75] text-stone md:text-[16px]"
          >
            IMUCoCo 让任意位置的 IMU 都能工作，但精度取决于放哪里。这个页面把
            <span className="text-ink"> 24 关节、18 个候选点位 </span>
            和三阶段实验，翻译成可以边点边看的三维实验台。
          </p>
          <div
            data-hero
            className="mt-5 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-md border-l-2 border-gold bg-[#fdf8ee] px-4 py-3 text-[12.5px] leading-relaxed text-stone"
          >
            <span className="font-medium text-ink">科学边界</span>
            <span className="h-3 w-px bg-hairline" aria-hidden="true" />
            <span>
              放哪都能算，精度看位置；颜色代表<span className="text-ink">静态部位实测支撑度</span>
              ，不是逐帧动态置信度。
            </span>
          </div>
        </div>

        <div className="mt-8 grid grid-cols-2 gap-2.5 sm:gap-3 xl:grid-cols-4">
          <div data-kpi>
            <KpiCard
              figure={`${Math.round(stats.reduction)}%`}
              title="胸口胜过腕表"
              note="同样一颗传感器：腕表 0.149 → 胸口 0.087 转移损失。位置本身就是信息。"
              tone="forest"
              onClick={() => onGoTab('lab')}
            />
          </div>
          <div data-kpi>
            <KpiCard
              figure="k=3"
              title="3 个传感器是甜蜜点"
              note="从第 4 个起，每多买一颗平均只再省 0.002–0.003 的损失。"
              tone="gold"
              onClick={() => onGoTab('budget')}
            />
          </div>
          <div data-kpi>
            <KpiCard
              figure={`${stats.better.toFixed(1)}%`}
              title="同预算，选位更好"
              note="3 颗传感器下，imuplace 选位比论文标准组合少 13.7% 的转移损失。"
              tone="blue"
              onClick={() => onGoTab('budget')}
            />
          </div>
          <div data-kpi>
            <KpiCard
              figure={stats.fps ? Math.round(stats.fps).toLocaleString('en-US') : '1,495'}
              unit="FPS"
              title="边缘端实时推理"
              note={`RTX 4090 上 60 帧序列约 ${stats.fps ? Math.round(stats.fps).toLocaleString('en-US') : '1,495'} FPS，显存 ${
                stats.vram ? stats.vram.toFixed(1) : '10.5'
              } MB；CPU 也有 500+ FPS。`}
              tone="ink"
              onClick={() => onGoTab('evidence')}
            />
          </div>
        </div>
        <p className="mt-3 text-[11px] text-mute">
          以上为右手主导、全天候场景的默认数据；切换主导手或场景后，实验台内数值同步更新。
        </p>
      </div>
    </header>
  )
}
