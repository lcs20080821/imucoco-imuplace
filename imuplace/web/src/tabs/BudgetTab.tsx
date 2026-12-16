import { useMemo } from 'react'
import { ArrowDownRight, Coins, Info } from 'lucide-react'
import type { Dominant, Payload } from '../data/types'
import { MarginalChart } from '../components/MarginalChart'
import { ToleranceView } from '../components/ToleranceView'
import { Badge, Card, SectionHeading } from '../components/ui'
import { fmtLoss, marginalFor, standardThreeLoss } from '../lib/metrics'
import { cx } from '../lib/cx'

export function BudgetTab({
  payload,
  dominant,
  onDominant,
  selected,
  onToggle,
  onApply,
  onGlossary,
}: {
  payload: Payload
  dominant: Dominant
  onDominant: (d: Dominant) => void
  selected: Set<string>
  onToggle: (name: string) => void
  onApply: (devices: string) => void
  onGlossary: (term?: string) => void
}) {
  const rows = useMemo(() => marginalFor(payload, dominant), [payload, dominant])
  const k1 = rows.find((r) => r.k === 1)
  const k3 = rows.find((r) => r.k === 3)
  const k4 = rows.find((r) => r.k === 4)
  const k5 = rows.find((r) => r.k === 5)
  const k6 = rows.find((r) => r.k === 6)
  const std = standardThreeLoss(payload, dominant)
  const better = k3 && Number.isFinite(std) ? (1 - k3.mean_loss / std) * 100 : 0
  const tail = [k4, k5, k6]
    .map((r) => Math.abs(r?.delta_from_prev ?? 0))
    .filter((v) => v > 0)

  return (
    <div className="mx-auto max-w-[1440px] px-5 py-8 md:px-8 md:py-10">
      <SectionHeading
        eyebrow="TAB 02 · BUDGET & DRIFT"
        title="先决定买几颗，再决定贴哪里。"
        description="上面看多买一颗值不值，下面看位置贴得稳不稳。两张图共用同一个主导手与当前搭配，点选点位会同步回 3D 实验室。"
        action={
          <button
            type="button"
            onClick={() => onGlossary('d2-marginal')}
            className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1.5 text-[11.5px] text-ash transition-colors hover:text-stone"
          >
            <Info size={13} aria-hidden="true" />
            边际收益怎么读？
          </button>
        }
      />

      <div className="mt-6 grid grid-cols-1 items-start gap-4 xl:grid-cols-[minmax(0,1.62fr)_minmax(0,1fr)]">
        <Card className="min-w-0 p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="eyebrow">D2 · MARGINAL GAIN</div>
              <h2 className="mt-1.5 text-[21px] leading-tight text-ink">多一颗传感器，值不值？</h2>
            </div>
            <div className="flex rounded-full border border-hairline bg-canvas p-1">
              {(
                [
                  ['right', '右手主导'],
                  ['left', '左手主导'],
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
          <div className="mt-4">
            <MarginalChart payload={payload} dominant={dominant} onApply={onApply} />
          </div>
        </Card>

        <div className="min-w-0 space-y-3">
          <div className="min-w-0 rounded-lg border border-gold-soft/45 bg-[#fbf3e3] p-5">
            <Badge tone="gold">
              <Coins size={11} aria-hidden="true" />
              预算结论
            </Badge>
            <h2 className="mt-3 text-[26px] leading-[1.15] text-ink">
              3 颗是甜蜜点，
              <br />
              不是越多越好。
            </h2>
            <p className="mt-2.5 text-[12.5px] leading-relaxed text-stone">
              从 k=1 到 k=3，平均损失从{' '}
              <span className="font-mono text-ink">{fmtLoss(k1?.mean_loss)}</span> 降到{' '}
              <span className="font-mono text-ink">{fmtLoss(k3?.mean_loss)}</span>；之后再加一颗只再省{' '}
              <span className="font-mono text-ink">
                {tail.length ? `${Math.min(...tail).toFixed(4)}–${Math.max(...tail).toFixed(4)}` : '0.002–0.003'}
              </span>
              。把预算停在 3 颗，把省下的钱花在固定和贴合上更划算。
            </p>
            <div className="mt-4 grid grid-cols-3 gap-2">
              {[k1, k3, k6].map((r, i) => (
                <div key={i} className="rounded-md bg-white/70 px-2.5 py-2">
                  <div className="font-mono text-[9.5px] text-ash">k={r?.k ?? [1, 3, 6][i]}</div>
                  <div className="mt-0.5 font-mono text-[14px] font-semibold text-ink">
                    {fmtLoss(r?.mean_loss)}
                  </div>
                  <div className="mt-0.5 text-[9.5px] text-ash">
                    {i === 0 ? '最低成本' : i === 1 ? '性价比拐点' : '研究级'}
                  </div>
                </div>
              ))}
            </div>
            {k3 && Number.isFinite(std) ? (
              <div className="mt-3 flex items-center gap-2 rounded-md bg-forest px-3 py-2 text-white">
                <ArrowDownRight size={14} aria-hidden="true" />
                <span className="text-[11.5px] leading-snug">
                  同预算下，imuplace 的 3 颗比论文标准 3 位
                  <span className="font-mono font-semibold"> 少 {better.toFixed(1)}% </span>
                  的转移损失。
                </span>
              </div>
            ) : null}
          </div>

          <Card className="min-w-0 p-5">
            <div className="eyebrow">HOW TO READ</div>
            <h3 className="mt-1.5 text-[17px] text-ink">三个动作看懂这张曲线</h3>
            <ol className="mt-3 space-y-2.5">
              {[
                ['看斜率', 'k=1→3 最陡，说明前两颗传感器的收益最大。'],
                ['看平台', 'k=3 之后曲线变平，每多一颗只省 0.002–0.003。'],
                ['看灰线', '论文标准 3 位是一条水平线；imuplace k=3 在它下方，说明同样 3 颗、选位更好。'],
              ].map(([title, body], i) => (
                <li key={title} className="flex gap-2.5">
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-canvas font-mono text-[10px] text-stone">
                    {i + 1}
                  </span>
                  <span className="text-[12px] leading-relaxed text-stone">
                    <span className="font-semibold text-ink">{title} · </span>
                    {body}
                  </span>
                </li>
              ))}
            </ol>
          </Card>
        </div>
      </div>

      <ToleranceView
        payload={payload}
        dominant={dominant}
        onDominant={onDominant}
        selected={selected}
        onToggle={onToggle}
        onGlossary={onGlossary}
      />
    </div>
  )
}
