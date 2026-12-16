import { useMemo } from 'react'
import { Activity, Eye, Info, MapPin, Zap } from 'lucide-react'
import type { BenchmarkRow, Payload } from '../data/types'
import { ReplayTheater } from '../components/ReplayTheater'
import { CorrelationScatter } from '../components/CorrelationScatter'
import { Badge, Card, SectionHeading } from '../components/ui'
import { fmtNum, num } from '../lib/metrics'
import { cx } from '../lib/cx'

function findRow(rows: BenchmarkRow[], device: string, seq: number, k: number) {
  return (
    rows.find(
      (r) =>
        String(r.device).toLowerCase().includes(device) &&
        num(r.seq_len) === seq &&
        num(r.k) === k,
    ) ??
    rows.find((r) => String(r.device).toLowerCase().includes(device)) ??
    null
  )
}

export function EvidenceTab({
  payload,
  onGlossary,
}: {
  payload: Payload
  onGlossary: (term?: string) => void
}) {
  const bench = useMemo(() => payload.phase1?.benchmark?.table ?? [], [payload])
  const cpu = findRow(bench, 'cpu', 60, 3)
  const gpu = findRow(bench, 'cuda', 60, 3)
  const gpuLong = findRow(bench, 'cuda', 300, 3)
  const cpuFps = num(cpu?.effective_fps)
  const gpuRows = bench
    .filter((r) => String(r.device).toLowerCase().includes('cuda') && num(r.seq_len) === 60)
    .map((r) => num(r.effective_fps))
    .filter((v): v is number => v != null)
  const gpuFps = gpuRows.length
    ? gpuRows.reduce((a, b) => a + b, 0) / gpuRows.length
    : num(gpu?.effective_fps)
  const gpuLongFps = num(gpuLong?.effective_fps)
  const vram = num(gpu?.peak_vram_mb)
  const maxFps = Math.max(cpuFps ?? 0, gpuFps ?? 0, gpuLongFps ?? 0, 1) * 1.05
  const official = payload.phase1?.official_hpe?.mean_GAE_by_focus ?? {}
  const ablation = payload.phase1?.ablation
  const pooled = (ablation?.table ?? []).filter((r) => String(r.focus) === 'Overall')
  const corr = ablation?.correlations

  return (
    <div className="mx-auto max-w-[1440px] px-5 py-8 md:px-8 md:py-10">
      <SectionHeading
        eyebrow="TAB 03 · MOTION EVIDENCE"
        title="同一段动作，四种佩戴方案，谁更贴近真值？"
        description="这里不是概念图。灰白虚线是 OptiTrack 光学动捕记录的真实骨架，彩色骨架是模型预测。四路并排看差距，聚焦叠影看每一根骨头偏离了多少。"
        action={
          <button
            type="button"
            onClick={() => onGlossary('gae')}
            className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1.5 text-[11.5px] text-ash transition-colors hover:text-stone"
          >
            <Info size={13} aria-hidden="true" />
            GAE 是什么？
          </button>
        }
      />

      <div className="mt-6 grid grid-cols-1 gap-3 md:grid-cols-3">
        <Narrative
          icon={Eye}
          tone="stone"
          kicker="先找灰线"
          figure="灰线 = 真值"
          body="每一路预测后面都叠着同一条灰白虚线。彩色骨架离它越远，误差越大；别看颜色，看贴合。"
        />
        <Narrative
          icon={Activity}
          tone="terracotta"
          kicker="单腕表的代价"
          figure="38.3°"
          body="深蹲时下半身离腕表最远，1-IMU 只能靠模型脑补，平均角度误差达到 38.3°。"
        />
        <Narrative
          icon={MapPin}
          tone="forest"
          kicker="选位胜过堆料"
          figure="28.9° < 31.6°"
          body="同样 3 颗，imuplace 把第三颗放在躯干，误差低于论文标准组合；多一颗到 8 颗也只降到 25.4°。"
        />
      </div>

      <div className="mt-4">
        <ReplayTheater clips={payload.replay_3d?.clips ?? null} />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-mute">
        <span>回放窗口来自高能量片段，按 60Hz 采集、3 帧步长抽帧。</span>
        <span>灰虚线 = OptiTrack 真值；彩色 = 模型预测。</span>
        <span className="ml-auto">数据源：out/phase3/replay_metrics.json</span>
      </div>

      <div className="mt-12">
        <SectionHeading
          eyebrow="PHASE 1 · VALIDATION & EDGE"
          title="静态损失不是纸上谈兵。"
          description="在 28 组「场景 × 配置」真实实验（354 段动作）上，静态转移损失与真实 GAE 的 Pearson 相关约 0.965；同一套模型在 RTX 4090 上 60 帧序列约 1,495 FPS、10.5 MB 显存。"
          action={
            <Badge tone="neutral">
              {payload.phase1?.available ? 'Phase 1 已嵌入' : 'Phase 1 未嵌入'}
            </Badge>
          }
        />

        <div className="mt-5 grid grid-cols-1 gap-3 lg:grid-cols-[1.35fr_1fr]">
          <Card className="p-5">
            <CorrelationScatter payload={payload} />
          </Card>

          <Card className="p-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="eyebrow">EDGE INFERENCE</div>
                <h3 className="mt-1.5 text-[19px] text-ink">同一个模型，跑多快？</h3>
                <p className="mt-1 text-[11.5px] leading-relaxed text-ash">
                  60 帧序列（T=60）单次推理速度。实时 60 FPS 只需要每帧 16.7ms。
                </p>
              </div>
              <Zap size={17} className="mt-0.5 text-gold" aria-hidden="true" />
            </div>
            <div className="mt-4 space-y-3">
              <EdgeBar
                label="CPU"
                sub={cpu ? `${fmtNum(num(cpu.ms_per_frame), 2)} ms / 帧` : '—'}
                fps={cpuFps}
                max={maxFps}
                color="#4a4741"
              />
              <EdgeBar
                label="RTX 4090"
                sub={
                  gpu
                    ? `${fmtNum(num(gpu.ms_per_frame), 2)} ms / 帧 · ${vram ? vram.toFixed(1) : '—'} MB`
                    : '—'
                }
                fps={gpuFps}
                max={maxFps}
                color="#27a644"
              />
              {gpuLongFps ? (
                <div className="flex items-center justify-between border-t border-hairline pt-2 text-[10.5px] text-ash">
                  <span>RTX 4090 · 300 帧长序列</span>
                  <span className="font-mono text-stone">
                    {Math.round(gpuLongFps).toLocaleString('en-US')} FPS
                  </span>
                </div>
              ) : null}
            </div>
            <div className="mt-4 grid grid-cols-2 gap-2">
              <div className="rounded-md bg-forest px-3 py-2 text-white">
                <div className="font-mono text-[18px] leading-none">
                  {gpuFps ? Math.round(gpuFps).toLocaleString('en-US') : '1,495'}
                </div>
                <div className="mt-1 text-[9.5px] text-white/60">FPS @ T=60 · GPU</div>
              </div>
              <div className="rounded-md bg-canvas px-3 py-2">
                <div className="font-mono text-[18px] leading-none text-ink">
                  {vram ? vram.toFixed(1) : '10.5'}
                  <span className="ml-1 text-[10px] text-ash">MB</span>
                </div>
                <div className="mt-1 text-[9.5px] text-ash">峰值显存</div>
              </div>
            </div>
          </Card>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
          {[
            ['Lower', '下肢 Lower'],
            ['Torso', '躯干 Torso'],
            ['Upper', '上肢 Upper'],
          ].map(([key, label]) => {
            const v = official[key]
            return (
              <div key={key} className="rounded-lg border border-hairline bg-surface px-4 py-3">
                <div className="text-[10.5px] text-ash">官方 HPE 复现 · {label}</div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="font-mono text-[22px] leading-none text-ink">
                    {v != null ? fmtNum(v, 1) : '—'}
                  </span>
                  <span className="text-[10.5px] text-ash">° mean GAE</span>
                </div>
              </div>
            )
          })}
        </div>

        <details className="group mt-4 rounded-lg border border-hairline bg-surface">
          <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-[12.5px] font-medium text-stone [&::-webkit-details-marker]:hidden">
            <span>展开原始实验数据表</span>
            <span className="text-[10.5px] font-normal text-ash">
              benchmark {bench.length} 行 · ablation {pooled.length} 行 · 相关系数
            </span>
          </summary>
          <div className="scroll-thin max-h-[520px] space-y-6 overflow-auto border-t border-hairline px-4 py-4">
            <div>
              <h4 className="text-[12px] font-semibold text-ink">边缘推理 benchmark</h4>
              <div className="mt-2 overflow-x-auto">
                <table className="w-full min-w-[640px] border-collapse text-[10.5px]">
                  <thead>
                    <tr className="text-left text-ash">
                      {['设备', 'k', '序列', '组合', 'ms/帧', 'FPS', '显存 MB'].map((h) => (
                        <th key={h} className="border-b border-hairline px-2 py-1.5 font-medium">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="font-mono text-stone">
                    {bench.map((r, i) => (
                      <tr key={i} className="border-b border-hairline/70 last:border-0">
                        <td className="px-2 py-1.5">{String(r.device)}</td>
                        <td className="px-2 py-1.5">{String(r.k)}</td>
                        <td className="px-2 py-1.5">{String(r.seq_len)}</td>
                        <td className="max-w-[220px] truncate px-2 py-1.5 text-[10px]" title={String(r.devices)}>
                          {String(r.devices)}
                        </td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.ms_per_frame), 3)}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.effective_fps), 1)}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.peak_vram_mb), 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h4 className="text-[12px] font-semibold text-ink">Ablation · pooled Overall</h4>
              <div className="mt-2 overflow-x-auto">
                <table className="w-full min-w-[620px] border-collapse text-[10.5px]">
                  <thead>
                    <tr className="text-left text-ash">
                      {['k', 'n', 'mean loss', 'GAE', 'MPJPE', 'Jitter'].map((h) => (
                        <th key={h} className="border-b border-hairline px-2 py-1.5 font-medium">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="font-mono text-stone">
                    {pooled.map((r, i) => (
                      <tr key={i} className="border-b border-hairline/70 last:border-0">
                        <td className="px-2 py-1.5">{String(r.k)}</td>
                        <td className="px-2 py-1.5">{String(r.n_samples ?? '—')}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.mean_loss), 4)}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.GlobalAngularError), 2)}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.JointPositionError), 4)}</td>
                        <td className="px-2 py-1.5">{fmtNum(num(r.JitterPred), 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {corr ? (
              <div>
                <h4 className="text-[12px] font-semibold text-ink">相关系数</h4>
                <div className="mt-2 overflow-x-auto">
                  <table className="w-full min-w-[520px] border-collapse text-[10.5px]">
                    <thead>
                      <tr className="text-left text-ash">
                        {['分组', 'n', 'loss↔GAE Pearson', 'loss↔GAE Spearman', 'loss↔MPJPE Pearson'].map((h) => (
                          <th key={h} className="border-b border-hairline px-2 py-1.5 font-medium">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="font-mono text-stone">
                      {Object.entries(corr).map(([key, c]) => (
                        <tr key={key} className="border-b border-hairline/70 last:border-0">
                          <td className="px-2 py-1.5">{key}</td>
                          <td className="px-2 py-1.5">{c.n}</td>
                          <td className="px-2 py-1.5">{c.pearson_loss_vs_GAE.toFixed(3)}</td>
                          <td className="px-2 py-1.5">{c.spearman_loss_vs_GAE.toFixed(3)}</td>
                          <td className="px-2 py-1.5">{c.pearson_loss_vs_MPJPE.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}

            <p className="text-[10px] leading-relaxed text-mute">
              数据文件：out/phase1/phase1_summary.json · out/phase1/ablation_real_gae.csv ·
              out/phase1/edge_benchmark.csv · out/phase3/replay_metrics.json。GPU：
              {String(payload.phase1?.gpu ?? 'NVIDIA GeForce RTX 4090')}；torch{' '}
              {String(payload.phase1?.torch ?? '2.7.1+cu128')}。
            </p>
          </div>
        </details>
      </div>
    </div>
  )
}

function Narrative({
  icon: Icon,
  tone,
  kicker,
  figure,
  body,
}: {
  icon: typeof Eye
  tone: 'stone' | 'terracotta' | 'forest'
  kicker: string
  figure: string
  body: string
}) {
  const toneMap = {
    stone: 'bg-canvas text-stone',
    terracotta: 'bg-terracotta/10 text-[#b52c18]',
    forest: 'bg-forest/8 text-forest',
  }
  return (
    <div className="flex gap-3 rounded-lg border border-hairline bg-surface p-4">
      <div className={cx('flex h-9 w-9 shrink-0 items-center justify-center rounded-full', toneMap[tone])}>
        <Icon size={16} strokeWidth={1.7} aria-hidden="true" />
      </div>
      <div className="min-w-0">
        <div className="text-[10.5px] tracking-[0.06em] text-ash">{kicker}</div>
        <div className="mt-0.5 font-serif text-[20px] leading-tight text-ink">{figure}</div>
        <p className="mt-1 text-[11.5px] leading-relaxed text-stone">{body}</p>
      </div>
    </div>
  )
}

function EdgeBar({
  label,
  sub,
  fps,
  max,
  color,
}: {
  label: string
  sub: string
  fps: number | null
  max: number
  color: string
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[11.5px] font-medium text-ink">{label}</span>
        <span className="font-mono text-[11px] text-stone">
          {fps != null ? `${Math.round(fps).toLocaleString('en-US')} FPS` : '—'}
        </span>
      </div>
      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-canvas">
        <div
          className="h-full rounded-full transition-[width] duration-700"
          style={{ width: `${Math.min(100, ((fps ?? 0) / max) * 100)}%`, background: color }}
        />
      </div>
      <div className="mt-0.5 text-[9.5px] text-ash">{sub}</div>
    </div>
  )
}
