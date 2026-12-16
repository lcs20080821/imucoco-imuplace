import { useMemo, useState } from 'react'
import { Check, Info } from 'lucide-react'
import type { Dominant, Payload } from '../data/types'
import {
  STATUS_COLOR,
  fmtLoss,
  fmtPct,
  jointZh,
  sensorZh,
  sensitivityColor,
  sensitivityOf,
  sensitivityZh,
  statusOf,
  tolerancePct,
  toleranceRows,
} from '../lib/metrics'
import { Badge, Eyebrow, StatusDot } from './ui'
import { cx } from '../lib/cx'

type GroupFilter = 'all' | 'standard' | 'torso' | 'upper' | 'lower'

const FILTERS: Array<{ id: GroupFilter; label: string }> = [
  { id: 'all', label: '全部' },
  { id: 'standard', label: '标准三件套' },
  { id: 'torso', label: '躯干' },
  { id: 'upper', label: '上肢' },
  { id: 'lower', label: '下肢' },
]

export function ToleranceView({
  payload,
  dominant,
  onDominant,
  selected,
  onToggle,
  onGlossary,
}: {
  payload: Payload
  dominant: Dominant
  onDominant: (d: Dominant) => void
  selected: Set<string>
  onToggle: (name: string) => void
  onGlossary: (term?: string) => void
}) {
  const [radius, setRadius] = useState<2 | 5>(5)
  const [filter, setFilter] = useState<GroupFilter>('all')
  const thresholds = payload.meta.thresholds
  const rows = useMemo(() => toleranceRows(payload, dominant), [payload, dominant])
  const filtered = rows.filter((r) => filter === 'all' || r.group === filter)
  const scale = radius === 2 ? 10 : 50

  const safe = filtered
    .filter((r) => sensitivityOf(tolerancePct(r, radius), radius) === 'safe')
    .sort((a, b) => tolerancePct(a, radius) - tolerancePct(b, radius))
  const risky = filtered
    .filter((r) => sensitivityOf(tolerancePct(r, radius), radius) !== 'safe')
    .sort((a, b) => tolerancePct(b, radius) - tolerancePct(a, radius))

  const safest = [...rows]
    .filter((r) => r.r5?.pct != null)
    .sort((a, b) => (a.r5?.pct ?? 0) - (b.r5?.pct ?? 0))[0]
  const worst = [...rows]
    .filter((r) => r.r5?.pct != null)
    .sort((a, b) => (b.r5?.pct ?? 0) - (a.r5?.pct ?? 0))[0]

  const Row = ({ row }: { row: (typeof rows)[number] }) => {
    const pct = tolerancePct(row, radius)
    const sens = sensitivityOf(pct, radius)
    const color = sensitivityColor(sens)
    const on = selected.has(row.name)
    const width = Math.min(100, (pct / scale) * 100)
    return (
      <button
        type="button"
        onClick={() => onToggle(row.name)}
        aria-pressed={on}
        className={cx(
          'group w-full rounded-md border px-3 py-2.5 text-left transition-colors',
          on ? 'border-ink/20 bg-[#f6f1e7]' : 'border-hairline bg-surface hover:border-stone/25',
        )}
      >
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span
            className={cx(
              'flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border',
              on ? 'border-ink bg-ink text-white' : 'border-stone/25 bg-white',
            )}
          >
            {on ? <Check size={11} strokeWidth={3} aria-hidden="true" /> : null}
          </span>
          <StatusDot color={STATUS_COLOR[statusOf(row.base, thresholds)]} size={7} />
          <span className="text-[12.5px] font-medium text-ink">{sensorZh(row.name)}</span>
          <span className="font-mono text-[9.5px] text-mute">{row.name}</span>
          <span className="ml-auto font-mono text-[13px] font-semibold" style={{ color }}>
            {fmtPct(pct)}
          </span>
        </div>
        <div className="mt-2 flex items-center gap-2">
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-canvas">
            <div
              className="h-full rounded-full transition-[width] duration-500"
              style={{ width: `${width}%`, background: color }}
            />
          </div>
          <span className="w-[70px] shrink-0 text-right font-mono text-[9.5px] text-ash">
            {radius}cm 最坏
          </span>
        </div>
        <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-ash">
          <span>
            基准损失 <span className="font-mono text-stone">{fmtLoss(row.base)}</span>
          </span>
          <span>
            2cm <span className="font-mono text-stone">{fmtPct(row.r2?.pct ?? null)}</span>
          </span>
          <span>
            5cm <span className="font-mono text-stone">{fmtPct(row.r5?.pct ?? null)}</span>
          </span>
          {row.r5?.worst != null ? (
            <span>最受影响 · {jointZh(payload.joints.names[row.r5.worst])}</span>
          ) : null}
          <span className="ml-auto text-[9.5px]" style={{ color }}>
            {sensitivityZh(sens)}
          </span>
        </div>
      </button>
    )
  }

  return (
    <div className="mt-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-[62ch]">
          <Eyebrow>D1 · DRIFT TOLERANCE</Eyebrow>
          <h2 className="mt-2 text-[26px] leading-tight text-ink md:text-[30px]">
            衣服滑 2–5 厘米，哪些点位会崩？
          </h2>
          <p className="mt-2 text-[13px] leading-relaxed text-ash">
            把传感器从标定点挪开 2cm / 5cm 后，受影响关节的最坏误差增幅。绿色可以放心贴，金色需要固定好，红色说明这个位置对穿戴误差极其敏感。
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-full border border-hairline bg-surface p-1">
            {(
              [
                [2, '2cm'],
                [5, '5cm'],
              ] as Array<[2 | 5, string]>
            ).map(([r, label]) => (
              <button
                key={r}
                type="button"
                onClick={() => setRadius(r)}
                aria-pressed={radius === r}
                className={cx(
                  'rounded-full px-3 py-1 text-[11.5px] font-medium transition-colors',
                  radius === r ? 'bg-ink text-white' : 'text-stone',
                )}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="flex rounded-full border border-hairline bg-surface p-1">
            {(
              [
                ['right', '右手'],
                ['left', '左手'],
              ] as Array<[Dominant, string]>
            ).map(([d, label]) => (
              <button
                key={d}
                type="button"
                onClick={() => onDominant(d)}
                aria-pressed={dominant === d}
                className={cx(
                  'rounded-full px-3 py-1 text-[11.5px] font-medium transition-colors',
                  dominant === d ? 'bg-ink text-white' : 'text-stone',
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        {FILTERS.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => setFilter(f.id)}
            aria-pressed={filter === f.id}
            className={cx(
              'rounded-full border px-3 py-1.5 text-[11.5px] transition-colors',
              filter === f.id
                ? 'border-ink bg-ink text-white'
                : 'border-hairline bg-surface text-stone hover:border-stone/30',
            )}
          >
            {f.label}
          </button>
        ))}
        <span className="ml-auto hidden items-center gap-1.5 text-[10.5px] text-mute sm:inline-flex">
          <Info size={12} aria-hidden="true" />
          点任意一行，同步加入 / 移出实验室搭配
        </span>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-2">
        <section className="rounded-lg border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
                <StatusDot color="#27a644" size={8} />
                抗漂移推荐区
              </h3>
              <p className="mt-0.5 text-[10.5px] text-ash">
                挪动 2–5cm 仍然稳定，适合日常衣物和软固定。
              </p>
            </div>
            <Badge tone="emerald">{safe.length} 个点位</Badge>
          </div>
          <div className="mt-3 space-y-2">
            {safe.length ? safe.map((r) => <Row key={r.name} row={r} />) : (
              <p className="rounded-md bg-canvas px-3 py-4 text-[11.5px] text-ash">
                当前筛选下没有低敏感点位。
              </p>
            )}
          </div>
        </section>

        <section className="rounded-lg border border-hairline bg-surface p-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
                <StatusDot color="#e33a22" size={8} />
                高敏感警告区
              </h3>
              <p className="mt-0.5 text-[10.5px] text-ash">
                位置稍偏，最坏关节误差就会明显上升，需要硬固定或更宽的容差评估。
              </p>
            </div>
            <Badge tone="terracotta">{risky.length} 个点位</Badge>
          </div>
          <div className="mt-3 space-y-2">
            {risky.length ? risky.map((r) => <Row key={r.name} row={r} />) : (
              <p className="rounded-md bg-canvas px-3 py-4 text-[11.5px] text-ash">
                当前筛选下没有被标记为敏感的点位。
              </p>
            )}
          </div>
        </section>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 rounded-md border border-hairline bg-surface px-4 py-2.5 text-[10.5px] text-ash">
        {safest ? (
          <span>
            5cm 最稳 · <span className="font-medium text-ink">{sensorZh(safest.name)}</span>{' '}
            <span className="font-mono text-[#1d7a34]">{fmtPct(safest.r5?.pct ?? null)}</span>
          </span>
        ) : null}
        {worst ? (
          <span>
            5cm 最敏感 · <span className="font-medium text-ink">{sensorZh(worst.name)}</span>{' '}
            <span className="font-mono text-[#b52c18]">{fmtPct(worst.r5?.pct ?? null)}</span>
          </span>
        ) : null}
        <button
          type="button"
          onClick={() => onGlossary('d1-drift')}
          className="ml-auto text-[10.5px] text-ash underline decoration-hairline underline-offset-4 hover:text-stone"
        >
          容差怎么算？
        </button>
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-mute">
        注：这是静态部位容差，比较的是“贴得稳不稳”；运动中的逐帧误差请看第三页的真实动作回放。
      </p>
    </div>
  )
}
