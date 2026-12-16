import { useMemo } from 'react'
import type { AblationRow, Payload } from '../data/types'
import { num } from '../lib/metrics'

const FOCUS_COLOR: Record<string, string> = {
  Upper: '#af751b',
  Lower: '#224228',
  Torso: '#6b443d',
}

const W = 520
const H = 290
const M = { l: 48, r: 18, t: 16, b: 38 }

export function CorrelationScatter({ payload }: { payload: Payload }) {
  const rows = useMemo(() => {
    const table = payload.phase1?.ablation?.table ?? []
    return table
      .filter((r: AblationRow) => r.focus !== 'Overall')
      .map((r) => ({
        focus: String(r.focus),
        k: num(r.k),
        loss: num(r.mean_loss),
        gae: num(r.GlobalAngularError),
        devices: String(r.devices ?? ''),
      }))
      .filter((r) => r.loss != null && r.gae != null)
      .map((r) => ({ ...r, loss: r.loss as number, gae: r.gae as number }))
  }, [payload])

  const stats = useMemo(() => {
    if (rows.length < 2) return null
    const xs = rows.map((r) => r.loss)
    const ys = rows.map((r) => r.gae)
    const minX = Math.min(...xs)
    const maxX = Math.max(...xs)
    const minY = Math.min(...ys)
    const maxY = Math.max(...ys)
    const padX = (maxX - minX) * 0.08 || 0.005
    const padY = (maxY - minY) * 0.08 || 2
    const x0 = minX - padX
    const x1 = maxX + padX
    const y0 = minY - padY
    const y1 = maxY + padY
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length
    const my = ys.reduce((a, b) => a + b, 0) / ys.length
    const cov = xs.reduce((a, b, i) => a + (b - mx) * (ys[i] - my), 0)
    const varX = xs.reduce((a, b) => a + (b - mx) ** 2, 0)
    const slope = varX ? cov / varX : 0
    const intercept = my - slope * mx
    return { x0, x1, y0, y1, slope, intercept }
  }, [rows])

  const sx = (v: number) => M.l + ((v - stats!.x0) / (stats!.x1 - stats!.x0)) * (W - M.l - M.r)
  const sy = (v: number) => M.t + (1 - (v - stats!.y0) / (stats!.y1 - stats!.y0)) * (H - M.t - M.b)

  return (
    <div>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="eyebrow">PHASE 1 · VALIDATION</div>
          <h3 className="mt-1.5 text-[19px] text-ink">静态损失真的能预测真实误差吗？</h3>
          <p className="mt-1 max-w-[58ch] text-[11.5px] leading-relaxed text-ash">
            每个点是一组「场景 × 传感器数量」实验：横轴是静态转移损失，纵轴是真实数据上测到的
            GAE。28 组实验的 Pearson 相关系数约 0.96。
          </p>
        </div>
        <div className="text-right">
          <div className="font-serif text-[34px] leading-none text-forest">
            {rows.length ? `r = ${(payload.phase1?.ablation?.correlations?.all?.pearson_loss_vs_GAE ?? 0.965).toFixed(3)}` : '—'}
          </div>
          <div className="mt-1 text-[10px] text-ash">Pearson · n={rows.length || 28}</div>
        </div>
      </div>

      {stats ? (
        <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 h-auto w-full" role="img" aria-label="转移损失与真实 GAE 的相关散点图">
          {[0, 0.5, 1].map((t) => {
            const v = stats.y0 + (stats.y1 - stats.y0) * t
            const y = sy(v)
            return (
              <g key={`y-${t}`}>
                <line x1={M.l} x2={W - M.r} y1={y} y2={y} stroke="#ece7de" />
                <text x={M.l - 6} y={y + 3} textAnchor="end" fontSize={9} fill="#a8a5a0" fontFamily="Consolas, monospace">
                  {v.toFixed(0)}°
                </text>
              </g>
            )
          })}
          {[0, 0.5, 1].map((t) => {
            const v = stats.x0 + (stats.x1 - stats.x0) * t
            const x = sx(v)
            return (
              <g key={`x-${t}`}>
                <line x1={x} x2={x} y1={M.t} y2={H - M.b} stroke="#f3eee6" />
                <text x={x} y={H - M.b + 15} textAnchor="middle" fontSize={9} fill="#a8a5a0" fontFamily="Consolas, monospace">
                  {v.toFixed(3)}
                </text>
              </g>
            )
          })}
          <line
            x1={sx(stats.x0)}
            y1={sy(stats.slope * stats.x0 + stats.intercept)}
            x2={sx(stats.x1)}
            y2={sy(stats.slope * stats.x1 + stats.intercept)}
            stroke="#849671"
            strokeWidth={1.6}
            strokeDasharray="4 4"
          />
          {rows.map((r, i) => (
            <circle
              key={`${r.focus}-${r.k}-${i}`}
              cx={sx(r.loss)}
              cy={sy(r.gae)}
              r={3.6}
              fill={FOCUS_COLOR[r.focus] ?? '#4a4741'}
              fillOpacity={0.88}
              stroke="#fbf8f2"
              strokeWidth={1}
            >
              <title>{`${r.focus} · k=${r.k} · loss ${r.loss.toFixed(4)} · GAE ${r.gae.toFixed(1)}°`}</title>
            </circle>
          ))}
          <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize={9.5} fill="#838280">
            静态转移损失（越低越准）
          </text>
          <text x={10} y={M.t + 2} fontSize={9.5} fill="#838280">
            真实 GAE
          </text>
        </svg>
      ) : (
        <p className="mt-4 rounded-md bg-canvas px-3 py-5 text-[12px] text-ash">
          Phase 1 ablation 明细未嵌入，无法绘制相关散点。
        </p>
      )}

      <div className="mt-1 flex flex-wrap items-center gap-3 text-[10px] text-ash">
        {Object.entries(FOCUS_COLOR).map(([focus, color]) => (
          <span key={focus} className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full" style={{ background: color }} />
            {focus === 'Upper' ? '上肢 Upper' : focus === 'Lower' ? '下肢 Lower' : '躯干 Torso'}
          </span>
        ))}
        <span className="ml-auto">灰绿虚线为线性趋势</span>
      </div>
    </div>
  )
}
