import { useMemo, useState } from 'react'
import type { Dominant, Payload } from '../data/types'
import {
  deviceNames,
  fmtLoss,
  marginalFor,
  standardThreeLoss,
} from '../lib/metrics'
import { Pill } from './ui'

const W = 760
const H = 330
const M = { l: 58, r: 62, t: 22, b: 42 }
const PW = W - M.l - M.r
const PH = H - M.t - M.b
const K_MIN = 1
const K_MAX = 8
const LOSS_MIN = 0.05
const LOSS_MAX = 0.1
const GAE_MIN = 22
const GAE_MAX = 44

function xOf(k: number) {
  return M.l + ((k - K_MIN) / (K_MAX - K_MIN)) * PW
}
function yLoss(v: number) {
  return M.t + (1 - (v - LOSS_MIN) / (LOSS_MAX - LOSS_MIN)) * PH
}
function yGae(v: number) {
  return M.t + (1 - (v - GAE_MIN) / (GAE_MAX - GAE_MIN)) * PH
}

const linePath = (pts: Array<[number, number]>) =>
  pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ')

export function MarginalChart({
  payload,
  dominant,
  onApply,
}: {
  payload: Payload
  dominant: Dominant
  onApply: (devices: string) => void
}) {
  const rows = useMemo(() => marginalFor(payload, dominant), [payload, dominant])
  const std = standardThreeLoss(payload, dominant)
  const overall = payload.phase1?.overall ?? []
  const [hoverK, setHoverK] = useState<number>(3)

  const active = rows.find((r) => r.k === hoverK) ?? rows[rows.length - 1] ?? null
  const activeGae =
    overall.find((o) => o.k === hoverK)?.gae ??
    overall.find((o) => o.k === 3)?.gae ??
    null

  const xTicks = [1, 2, 3, 4, 5, 6, 7, 8]
  const lossTicks = [0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
  const gaeTicks = [25, 30, 35, 40]
  const sweet = rows.find((r) => r.k === 3)
  const k4 = rows.find((r) => r.k === 4)
  const k6 = rows.find((r) => r.k === 6)

  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-[13px] font-semibold text-ink">D2 · 每多一颗传感器，还能省多少？</div>
          <p className="mt-1 max-w-[62ch] text-[11.5px] leading-relaxed text-ash">
            实线是 imuplace 的最优组合；灰色虚线是论文标准 3 位；陶土色虚线是 Phase 1
            在真实数据上测到的角度误差。横轴从 1 到 8 颗。
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[10.5px] text-stone">
          <span className="inline-flex items-center gap-1.5">
            <i className="h-[3px] w-4 rounded-full bg-forest" aria-hidden="true" />
            imuplace 最优
          </span>
          <span className="inline-flex items-center gap-1.5">
            <i className="h-[3px] w-4 rounded-full border-t-2 border-dashed border-ash" aria-hidden="true" />
            论文标准 3 位
          </span>
          {overall.length ? (
            <span className="inline-flex items-center gap-1.5">
              <i className="h-[3px] w-4 rounded-full bg-clay" aria-hidden="true" />
              Phase 1 真实 GAE
            </span>
          ) : null}
        </div>
      </div>

      <div className="mt-3 w-full overflow-hidden">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label="设备数量与转移损失、真实角度误差的关系曲线"
        >
          {/* grid */}
          {lossTicks.map((v) => (
            <g key={`l-${v}`}>
              <line
                x1={M.l}
                x2={W - M.r}
                y1={yLoss(v)}
                y2={yLoss(v)}
                stroke="#ece7de"
                strokeWidth={1}
              />
              <text x={M.l - 8} y={yLoss(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#a8a5a0" fontFamily="Consolas, monospace">
                {v.toFixed(2)}
              </text>
            </g>
          ))}
          {gaeTicks.map((v) => (
            <text key={`g-${v}`} x={W - M.r + 8} y={yGae(v) + 3.5} fontSize={9.5} fill="#a8a5a0" fontFamily="Consolas, monospace">
              {v}°
            </text>
          ))}
          {xTicks.map((k) => (
            <g key={`x-${k}`}>
              <line x1={xOf(k)} x2={xOf(k)} y1={M.t} y2={H - M.b} stroke="#f1ece3" strokeWidth={1} />
              <text x={xOf(k)} y={H - M.b + 17} textAnchor="middle" fontSize={10} fill="#a8a5a0" fontFamily="Consolas, monospace">
                {k}
              </text>
            </g>
          ))}
          <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} stroke="#e1dcd3" />
          <text x={(M.l + W - M.r) / 2} y={H - 8} textAnchor="middle" fontSize={10} fill="#838280">
            传感器数量 k
          </text>
          <text x={12} y={M.t + 2} fontSize={9.5} fill="#838280">
            转移损失 ↓ 越低越准
          </text>
          <text x={W - M.r + 8} y={M.t + 2} fontSize={9.5} fill="#838280">
            GAE (°)
          </text>

          {/* sweet spot */}
          {sweet ? (
            <g>
              <line
                x1={xOf(3)}
                x2={xOf(3)}
                y1={M.t + 8}
                y2={H - M.b}
                stroke="#ddaa61"
                strokeDasharray="3 4"
                strokeWidth={1.2}
              />
              <text x={xOf(3) + 6} y={M.t + 14} fontSize={9.5} fill="#8a5c12" fontWeight={600}>
                甜蜜点 k=3
              </text>
            </g>
          ) : null}

          {/* standard 3 */}
          {Number.isFinite(std) ? (
            <>
              <line
                x1={M.l}
                x2={W - M.r}
                y1={yLoss(std)}
                y2={yLoss(std)}
                stroke="#a8a5a0"
                strokeDasharray="5 4"
                strokeWidth={1.4}
              />
              <text x={W - M.r - 4} y={yLoss(std) - 5} textAnchor="end" fontSize={9} fill="#838280" fontFamily="Consolas, monospace">
                标准 3 位 {std.toFixed(4)}
              </text>
            </>
          ) : null}

          {/* imuplace optimal */}
          <path
            key={dominant}
            className="chart-draw"
            pathLength={1}
            d={linePath(rows.map((r) => [xOf(r.k), yLoss(r.mean_loss)]))}
            fill="none"
            stroke="#224228"
            strokeWidth={2.4}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          {rows.map((r) => (
            <circle
              key={`p-${r.k}`}
              cx={xOf(r.k)}
              cy={yLoss(r.mean_loss)}
              r={hoverK === r.k ? 5 : 3.6}
              fill={hoverK === r.k ? '#224228' : '#fbf8f2'}
              stroke="#224228"
              strokeWidth={2}
            />
          ))}

          {/* phase1 GAE overlay */}
          {overall.length ? (
            <>
              <path
                d={linePath(overall.map((o) => [xOf(o.k), yGae(o.gae)]))}
                fill="none"
                stroke="#6b443d"
                strokeDasharray="2 3"
                strokeWidth={1.6}
                strokeLinecap="round"
              />
              {overall.map((o) => (
                <circle
                  key={`g-pt-${o.k}`}
                  cx={xOf(o.k)}
                  cy={yGae(o.gae)}
                  r={2.6}
                  fill="#6b443d"
                />
              ))}
            </>
          ) : null}

          {/* hover bands + labels */}
          {xTicks.map((k) => (
            <rect
              key={`h-${k}`}
              x={xOf(k) - PW / 14}
              y={M.t}
              width={PW / 7}
              height={PH}
              fill={hoverK === k ? 'rgba(34,66,40,0.045)' : 'transparent'}
              onMouseEnter={() => setHoverK(k)}
              className="cursor-pointer"
            />
          ))}
        </svg>
      </div>

      <div className="mt-1 grid min-w-0 grid-cols-1 gap-2 rounded-md border border-hairline bg-canvas/70 p-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="text-[12px] font-semibold text-ink">k={active?.k ?? '—'} 的最优组合</span>
            <span className="font-mono text-[11px] text-ash">
              损失 {fmtLoss(active?.mean_loss)} · 比标准 3 位 {active?.pct_delta_vs_standard3 != null ? `${active.pct_delta_vs_standard3 > 0 ? '低' : '高'} ${Math.abs(active.pct_delta_vs_standard3).toFixed(1)}%` : '—'}
            </span>
            {activeGae != null ? (
              <span className="font-mono text-[11px] text-clay">真实 GAE {activeGae.toFixed(1)}°</span>
            ) : null}
          </div>
          <div className="mt-0.5 truncate text-[11px] text-stone">
            {active ? deviceNames(active.devices) : '—'}
            {active?.next_delta_loss != null ? (
              <span className="text-ash">
                {' '}· 再买一颗只再省 {active.next_delta_loss.toFixed(4)}
              </span>
            ) : null}
          </div>
        </div>
        {active ? (
          <Pill variant="quiet" size="sm" onClick={() => onApply(active.devices)}>
            把这套搭配放进实验室
          </Pill>
        ) : null}
      </div>

      {sweet && k4 && k6 ? (
        <p className="mt-2 text-[10.5px] leading-relaxed text-mute">
          k=3 之后：k=4 再省 {Math.abs(k4.delta_from_prev ?? sweet.mean_loss - k4.mean_loss).toFixed(4)}，
          k=6 相对 k=3 累计再省 {Math.abs(sweet.mean_loss - k6.mean_loss).toFixed(4)}。
        </p>
      ) : null}
    </div>
  )
}
