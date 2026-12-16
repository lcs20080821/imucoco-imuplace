import { useMemo, useState } from 'react'
import {
  Check,
  ChevronRight,
  Dumbbell,
  Footprints,
  HeartPulse,
  Info,
  Sun,
} from 'lucide-react'
import type { Dominant, Payload } from '../data/types'
import type { JointReading } from '../lib/metrics'
import {
  STATUS_COLOR,
  bestSourceForJoint,
  deviceList,
  deviceNames,
  fmtLoss,
  fmtPct,
  jointZh,
  optimalDevicesForK,
  presetRecs,
  scoreLabel,
  sensorGroup,
  sensorHint,
  sensorZh,
  statusOf,
  statusText,
  toleranceRows,
  type ToleranceRow,
} from '../lib/metrics'
import { BodyStage, type BodyHover } from '../three/BodyStage'
import { Badge, Card, Eyebrow, Pill, SectionHeading, StatusDot } from '../components/ui'
import { cx } from '../lib/cx'

const SCENARIO_ICON: Record<string, typeof Sun> = {
  all_day: Sun,
  running_gait: Footprints,
  upper_fitness: Dumbbell,
  upper_rehab: HeartPulse,
}

const SCENARIO_ORDER = ['all_day', 'running_gait', 'upper_fitness', 'upper_rehab']

export function PlacementLab({
  payload,
  dominant,
  onDominant,
  selected,
  onToggle,
  onApply,
  onClear,
  readings,
  score,
  blindCount,
  onGlossary,
}: {
  payload: Payload
  dominant: Dominant
  onDominant: (d: Dominant) => void
  selected: Set<string>
  onToggle: (name: string) => void
  onApply: (devices: string) => void
  onClear: () => void
  readings: JointReading[]
  score: number
  blindCount: number
  onGlossary: (term?: string) => void
}) {
  const [scenario, setScenario] = useState('all_day')
  const [inspect, setInspect] = useState<BodyHover>(null)
  const [hover, setHover] = useState<BodyHover>(null)
  const [showAllBlind, setShowAllBlind] = useState(false)
  const thresholds = payload.meta.thresholds

  const recs = useMemo(() => {
    const all = presetRecs(payload, scenario, dominant)
    const sweet = all.filter((r) => r.k === 3)
    if (sweet.length) return sweet
    const maxK = Math.max(...all.map((r) => r.k), 1)
    return all.filter((r) => r.k === maxK)
  }, [payload, scenario, dominant])
  const topRec = recs[0] ?? null
  const preset = payload.presets[scenario]
  const shown: BodyHover = hover ?? inspect

  const worst = useMemo(
    () =>
      [...readings]
        .filter((r) => !r.ignored)
        .sort((a, b) => b.loss - a.loss)
        .slice(0, 1)[0] ?? null,
    [readings],
  )
  const allBlind = useMemo(
    () =>
      readings
        .filter((r) => !r.ignored && r.loss > thresholds.yellow)
        .sort((a, b) => b.loss - a.loss),
    [readings, thresholds],
  )
  const blind = showAllBlind ? allBlind : allBlind.slice(0, 5)

  const tolerance = useMemo(() => toleranceRows(payload, dominant), [payload, dominant])
  const safest = useMemo(
    () =>
      [...tolerance]
        .filter((t) => selected.has(t.name) && t.r5?.pct != null)
        .sort((a, b) => (a.r5?.pct ?? 999) - (b.r5?.pct ?? 999))[0] ?? null,
    [tolerance, selected],
  )

  const groups = useMemo(() => {
    const order = ['standard', 'torso', 'upper', 'lower']
    const map = new Map<string, Array<{ name: string; base: number; tol?: ToleranceRow; pos: string }>>()
    for (const [name, cand] of Object.entries(payload.candidates[dominant])) {
      const t = tolerance.find((x) => x.name === name)
      const group = t?.group ?? cand.group
      if (!map.has(group)) map.set(group, [])
      map.get(group)!.push({
        name,
        base: t?.base ?? Number.NaN,
        tol: t,
        pos: sensorHint(name),
      })
    }
    return order.filter((g) => map.has(g)).map((g) => [g, map.get(g)!] as const)
  }, [payload, dominant, tolerance])

  const quick = useMemo(() => {
    const standard = payload.standard3?.[dominant]?.devices ?? 'wrist+pocket+ear'
    return [
      { label: '标准 3 位', devices: standard },
      { label: '最优 k=1', devices: optimalDevicesForK(payload, dominant, 1) },
      { label: '最优 k=2', devices: optimalDevicesForK(payload, dominant, 2) },
      { label: '最优 k=3', devices: optimalDevicesForK(payload, dominant, 3) },
      {
        label: '全选 18 位',
        devices: Object.keys(payload.candidates[dominant]).join('+'),
      },
      { label: '清空', devices: '' },
    ]
  }, [payload, dominant])

  const diagnosis = useMemo(() => {
    if (!shown) return null
    if (shown.kind === 'sensor') {
      const name = shown.name
      const entry = payload.tolerance[dominant]?.[name]
      const row = payload.transfers[dominant]?.[name] ?? []
      const evals = readings
        .filter((r) => !r.ignored)
        .map((r) => ({ ...r, loss: row[r.index] ?? Number.POSITIVE_INFINITY }))
        .filter((r) => Number.isFinite(r.loss))
        .sort((a, b) => a.loss - b.loss)
      const status = statusOf(entry?.base ?? Number.NaN, thresholds)
      return {
        kind: 'sensor' as const,
        title: sensorZh(name),
        id: name,
        group: sensorGroup(name),
        status,
        base: entry?.base ?? Number.NaN,
        r2: entry?.r2?.pct ?? null,
        r5: entry?.r5?.pct ?? null,
        top: evals.slice(0, 3),
        bottom: evals.slice(-3).reverse(),
        worstJoint: entry?.r5?.worst != null ? jointZh(payload.joints.names[entry.r5.worst]) : null,
      }
    }
    const r = readings[shown.index]
    const serving = bestSourceForJoint(payload, dominant, selected, shown.index)
    const tol = serving.source
      ? payload.tolerance[dominant]?.[serving.source]?.r5
      : undefined
    return {
      kind: 'joint' as const,
      title: jointZh(r.name),
      id: r.name,
      index: shown.index,
      ignored: r.ignored,
      status: statusOf(r.loss, thresholds),
      loss: r.loss,
      source: serving.source,
      r5: tol?.pct ?? null,
      worstJoint: tol?.worst != null ? jointZh(payload.joints.names[tol.worst]) : null,
    }
  }, [shown, payload, dominant, selected, readings, thresholds])

  const focusJoint = shown?.kind === 'joint' ? shown.index : null

  return (
    <div className="mx-auto max-w-[1440px] px-5 py-8 md:px-8 md:py-10">
      <SectionHeading
        eyebrow="TAB 01 · PLACEMENT LAB"
        title="把传感器放到身体上，看看还缺哪块。"
        description="先选场景和点位，再直接拖拽旋转 3D 人体，右侧用一句人话解释当前状态。颜色只说明一件事：这块身体被真实测量支撑得够不够。"
        action={
          <button
            type="button"
            onClick={() => onGlossary('static-support')}
            className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-3 py-1.5 text-[11.5px] text-ash transition-colors hover:text-stone"
          >
            <Info size={13} aria-hidden="true" />
            颜色代表什么？
          </button>
        }
      />

      <div className="mt-6 grid grid-cols-1 items-start gap-4 xl:grid-cols-[318px_minmax(0,1fr)_352px]">
        {/* control rail */}
        <Card as="aside" className="order-2 p-5 xl:order-1">
          <div>
            <div className="flex items-center justify-between">
              <Eyebrow>主导手</Eyebrow>
              <span className="text-[10.5px] text-mute">腕表所在侧</span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-1 rounded-full bg-canvas p-1">
              {(
                [
                  ['right', '右手主导'],
                  ['left', '左手主导'],
                ] as Array<[Dominant, string]>
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={dominant === id}
                  onClick={() => onDominant(id)}
                  className={cx(
                    'rounded-full py-2 text-[12.5px] font-medium transition-colors',
                    dominant === id ? 'bg-ink text-white' : 'text-stone hover:text-ink',
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6">
            <div className="flex items-center justify-between">
              <Eyebrow>智能服装场景</Eyebrow>
              <span className="text-[10.5px] text-mute">推荐会随场景变化</span>
            </div>
            <div className="mt-2 space-y-1.5">
              {SCENARIO_ORDER.filter((id) => payload.presets[id]).map((id) => {
                const p = payload.presets[id]
                const Icon = SCENARIO_ICON[id] ?? Sun
                const active = scenario === id
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setScenario(id)}
                    aria-pressed={active}
                    className={cx(
                      'flex w-full items-start gap-2.5 rounded-md border px-3 py-2.5 text-left transition-colors',
                      active
                        ? 'border-ink/25 bg-canvas'
                        : 'border-transparent hover:border-hairline hover:bg-canvas/60',
                    )}
                  >
                    <Icon
                      size={15}
                      className={cx('mt-0.5 shrink-0', active ? 'text-ink' : 'text-ash')}
                      aria-hidden="true"
                    />
                    <span className="min-w-0">
                      <span className="block text-[12.5px] font-medium text-ink">{p.label}</span>
                      <span className="mt-0.5 block text-[10.5px] leading-relaxed text-ash">
                        {p.description}
                      </span>
                    </span>
                    <span
                      className={cx(
                        'ml-auto mt-1 h-2 w-2 shrink-0 rounded-full border',
                        active ? 'border-ink bg-ink' : 'border-hairline',
                      )}
                      aria-hidden="true"
                    />
                  </button>
                )
              })}
            </div>
          </div>

          <div className="mt-6">
            <div className="flex items-center justify-between">
              <Eyebrow>本场景推荐</Eyebrow>
              <span className="text-[10.5px] text-mute">k=3 · 按平均损失排序</span>
            </div>
            <div className="mt-2 space-y-1.5">
              {recs.slice(0, 3).map((rec, i) => {
                const mine =
                  deviceList(rec.devices).every((d) => selected.has(d)) &&
                  deviceList(rec.devices).length === selected.size
                return (
                  <button
                    key={`${rec.devices}-${i}`}
                    type="button"
                    onClick={() => onApply(rec.devices)}
                    className={cx(
                      'w-full rounded-md border px-3 py-2 text-left transition-colors',
                      mine
                        ? 'border-ink/25 bg-canvas'
                        : 'border-hairline hover:border-stone/30',
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11.5px] font-semibold text-ink">
                        推荐 {i + 1} · k={rec.k}
                      </span>
                      <span className="font-mono text-[10.5px] text-ash">{fmtLoss(rec.mean_loss)}</span>
                    </div>
                    <div className="mt-0.5 text-[11px] leading-relaxed text-stone">
                      {deviceNames(rec.devices)}
                    </div>
                  </button>
                )
              })}
            </div>
            {topRec ? (
              <Pill
                variant="primary"
                size="md"
                className="mt-3 w-full"
                onClick={() => onApply(topRec.devices)}
              >
                套用推荐搭配 · k={topRec.k}
                <ChevronRight size={14} aria-hidden="true" />
              </Pill>
            ) : null}
            <p className="mt-2 text-[10.5px] leading-relaxed text-mute">
              场景：{preset?.label ?? scenario}。推荐来自该场景下 k=3 的加权搜索，权重关注对应关节；想省钱可在下方切到 k=1。
            </p>
          </div>

          <div className="mt-6">
            <Eyebrow>快速切换</Eyebrow>
            <div className="mt-2 grid grid-cols-3 gap-1.5">
              {quick.map((q) => (
                <button
                  key={q.label}
                  type="button"
                  onClick={() => (q.devices ? onApply(q.devices) : onClear())}
                  className="rounded-md border border-hairline bg-canvas px-2 py-2 text-[11px] font-medium text-stone transition-colors hover:border-stone/35 hover:text-ink"
                >
                  {q.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6">
            <div className="flex items-center justify-between">
              <Eyebrow>候选点位</Eyebrow>
              <span className="text-[10.5px] text-mute">点一下开关</span>
            </div>
            <p className="mt-1 text-[10.5px] leading-relaxed text-mute">
              徽章是 5cm 滑移后受影响关节的最大增幅；越小越稳。
            </p>
            <div className="scroll-thin mt-2 max-h-[380px] space-y-3 overflow-y-auto pr-1">
              {groups.map(([group, items]) => (
                <div key={group}>
                  <div className="mb-1 flex items-center gap-2">
                    <span className="text-[10.5px] font-semibold text-ash">
                      {group === 'standard' ? '标准三件套' : group === 'torso' ? '躯干' : group === 'upper' ? '上肢' : '下肢'}
                    </span>
                    <span className="h-px flex-1 bg-hairline" aria-hidden="true" />
                  </div>
                  <div className="space-y-1">
                    {items.map((item) => {
                      const on = selected.has(item.name)
                      const status = statusOf(item.base, thresholds)
                      const r5 = item.tol?.r5?.pct ?? null
                      return (
                        <button
                          key={item.name}
                          type="button"
                          aria-pressed={on}
                          onClick={() => onToggle(item.name)}
                          title={`${sensorZh(item.name)} · 基准 ${fmtLoss(item.base)} · 5cm ${fmtPct(r5)}`}
                          className={cx(
                            'flex w-full items-center gap-2 rounded-md border px-2.5 py-[7px] text-left transition-colors',
                            on
                              ? 'border-ink/20 bg-[#f3ede2]'
                              : 'border-transparent hover:border-hairline hover:bg-canvas/70',
                          )}
                        >
                          <span
                            className={cx(
                              'flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border transition-colors',
                              on ? 'border-ink bg-ink text-white' : 'border-stone/25 bg-white',
                            )}
                          >
                            {on ? <Check size={11} strokeWidth={3} aria-hidden="true" /> : null}
                          </span>
                          <StatusDot color={STATUS_COLOR[status]} size={7} />
                          <span className="min-w-0 flex-1">
                            <span className="block truncate text-[12px] font-medium text-ink">
                              {sensorZh(item.name)}
                            </span>
                          </span>
                          <span className="font-mono text-[9.5px] text-mute">{item.name}</span>
                          <span
                            className={cx(
                              'shrink-0 rounded px-1.5 py-0.5 font-mono text-[9.5px]',
                              r5 == null
                                ? 'text-mute'
                                : r5 <= 5
                                  ? 'bg-emerald/10 text-[#1d7a34]'
                                  : r5 <= 15
                                    ? 'bg-gold-soft/20 text-[#8a5c12]'
                                    : 'bg-terracotta/10 text-[#b52c18]',
                            )}
                          >
                            {r5 == null ? '—' : fmtPct(r5, 1)}
                          </span>
                        </button>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </Card>

        {/* stage + summary */}
        <div className="order-1 min-w-0 xl:order-2">
          <div className="h-[500px] sm:h-[600px] xl:h-[660px]">
            <BodyStage
              payload={payload}
              dominant={dominant}
              selected={selected}
              score={score}
              blindCount={blindCount}
              focusJoint={focusJoint}
              onHover={setHover}
              onPickSensor={(name) => {
                onToggle(name)
                setInspect({ kind: 'sensor', name })
              }}
              onPickJoint={(index) => setInspect({ kind: 'joint', index })}
            />
          </div>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
            <div className="rounded-lg border border-hairline bg-surface px-4 py-3">
              <div className="text-[10.5px] text-ash">全身可信度</div>
              <div className="mt-0.5 flex items-baseline gap-1.5">
                <span className="font-serif text-[26px] leading-none text-ink">{score}</span>
                <span className="text-[11px] text-ash">/100 · {scoreLabel(score)}</span>
              </div>
            </div>
            <div className="rounded-lg border border-hairline bg-surface px-4 py-3">
              <div className="text-[10.5px] text-ash">最弱环节</div>
              <div className="mt-0.5 truncate text-[13px] font-medium text-ink">
                {worst && Number.isFinite(worst.loss)
                  ? `${jointZh(worst.name)} · ${fmtLoss(worst.loss)}`
                  : '尚未选择传感器'}
              </div>
            </div>
            <div className="rounded-lg border border-hairline bg-surface px-4 py-3">
              <div className="text-[10.5px] text-ash">当前搭配最稳（5cm）</div>
              <div className="mt-0.5 truncate text-[13px] font-medium text-ink">
                {safest ? `${sensorZh(safest.name)} · ${fmtPct(safest.r5?.pct ?? null)}` : '尚未选择传感器'}
              </div>
            </div>
          </div>
        </div>

        {/* inspector */}
        <Card as="aside" className="order-3 p-5 xl:sticky xl:top-[96px]">
          <div className="flex items-center justify-between">
            <Eyebrow>点位诊断</Eyebrow>
            {hover ? (
              <Badge tone="neutral">悬停预览</Badge>
            ) : inspect ? (
              <Badge tone="blue">已选中</Badge>
            ) : null}
          </div>

          {diagnosis ? (
            <div className="mt-3">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-[20px] leading-tight text-ink">{diagnosis.title}</h3>
                <span className="font-mono text-[10.5px] text-mute">{diagnosis.id}</span>
              </div>
              {diagnosis.kind === 'sensor' ? (
                <>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5">
                    <Badge tone={diagnosis.status === 'strong' ? 'emerald' : diagnosis.status === 'weak' ? 'gold' : 'terracotta'}>
                      {statusText(diagnosis.status)}
                    </Badge>
                    <Badge tone="neutral">
                      {diagnosis.group === 'standard'
                        ? '标准三件套'
                        : diagnosis.group === 'torso'
                          ? '躯干'
                          : diagnosis.group === 'upper'
                            ? '上肢'
                            : '下肢'}
                    </Badge>
                  </div>
                  <div className="mt-4 grid grid-cols-2 gap-2">
                    <Metric label="基准转移损失" value={fmtLoss(diagnosis.base)} hint="越低越准" />
                    <Metric label="5cm 漂移最坏" value={fmtPct(diagnosis.r5)} hint="越小越稳" tone={diagnosis.r5 != null && diagnosis.r5 > 15 ? 'risk' : 'ok'} />
                  </div>
                  <p className="mt-4 text-[12.5px] leading-relaxed text-stone">
                    {sensorZh(diagnosis.id)}的静态支撑为
                    <span className="font-medium text-ink"> {statusText(diagnosis.status)}</span>
                    。它最擅长推断
                    <span className="font-medium text-ink"> {diagnosis.top.map((x) => jointZh(x.name)).join('、')}</span>
                    ；若穿戴位置滑移 5cm，受影响关节误差最多上升
                    <span className="font-mono text-ink"> {fmtPct(diagnosis.r5)}</span>
                    {diagnosis.worstJoint ? `（最明显的是${diagnosis.worstJoint}）` : ''}。
                  </p>
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {diagnosis.top.map((x) => (
                      <Badge key={`t-${x.index}`} tone="emerald">
                        ↑ {jointZh(x.name)}
                      </Badge>
                    ))}
                    {diagnosis.bottom.map((x) => (
                      <Badge key={`b-${x.index}`} tone="terracotta">
                        ↓ {jointZh(x.name)}
                      </Badge>
                    ))}
                  </div>
                  <Pill
                    variant="quiet"
                    size="sm"
                    className="mt-4 w-full"
                    onClick={() => onToggle(diagnosis.id)}
                  >
                    {selected.has(diagnosis.id) ? '从当前搭配移除' : '加入当前搭配'}
                  </Pill>
                </>
              ) : (
                <>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5">
                    <Badge
                      tone={
                        diagnosis.ignored
                          ? 'neutral'
                          : diagnosis.status === 'strong'
                            ? 'emerald'
                            : diagnosis.status === 'weak'
                              ? 'gold'
                              : 'terracotta'
                      }
                    >
                      {diagnosis.ignored ? '不参与 17 关节平均' : statusText(diagnosis.status)}
                    </Badge>
                  </div>
                  <div className="mt-4 grid grid-cols-2 gap-2">
                    <Metric label="当前转移损失" value={fmtLoss(diagnosis.loss)} hint="由最低损失传感器推断" />
                    <Metric
                      label="推断来源"
                      value={diagnosis.source ? sensorZh(diagnosis.source) : '无'}
                      hint={diagnosis.source ?? '尚未覆盖'}
                      tone={diagnosis.source ? 'ok' : 'risk'}
                    />
                  </div>
                  <p className="mt-4 text-[12.5px] leading-relaxed text-stone">
                    {diagnosis.ignored ? (
                      <>
                        {diagnosis.title}属于论文忽略的 7 个关节之一——根节点或手脚末端。它仍会画在骨架上，
                        但不进入 17 关节的平均与评分。
                      </>
                    ) : diagnosis.source ? (
                      <>
                        {diagnosis.title}目前由
                        <span className="font-medium text-ink"> {sensorZh(diagnosis.source)}</span>
                        推断，支撑
                        <span className="font-medium text-ink"> {statusText(diagnosis.status)}</span>
                        。若这颗传感器偏 5cm，受影响关节误差最多
                        <span className="font-mono text-ink"> {fmtPct(diagnosis.r5)}</span>
                        {diagnosis.worstJoint ? `（最明显的是${diagnosis.worstJoint}）` : ''}。
                      </>
                    ) : (
                      <>
                        当前搭配没有传感器覆盖{diagnosis.title}，模型只能靠先验补全。
                        把 <span className="font-medium text-ink">全选</span> 或增加躯干/下肢点位可缓解。
                      </>
                    )}
                  </p>
                </>
              )}
            </div>
          ) : (
            <div className="mt-3 rounded-md bg-canvas p-4">
              <h3 className="text-[16px] leading-snug text-ink">点一颗传感器，或点一个关节。</h3>
              <p className="mt-1.5 text-[12.5px] leading-relaxed text-stone">
                悬停会即时预览；点击会把诊断固定在这里。传感器点位也可以直接在 3D 里开关。
              </p>
            </div>
          )}

          <div className="mt-5 border-t border-hairline pt-4">
            <div className="flex items-center justify-between">
              <Eyebrow>当前盲区</Eyebrow>
              <span className="text-[10.5px] text-mute">损失 &gt; {thresholds.yellow}</span>
            </div>
            {blind.length ? (
              <div className="mt-2 space-y-1">
                {blind.map((b) => (
                  <button
                    key={b.index}
                    type="button"
                    onClick={() => setInspect({ kind: 'joint', index: b.index })}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-canvas"
                  >
                    <StatusDot color={STATUS_COLOR.blind} size={7} />
                    <span className="flex-1 text-[12px] text-ink">{jointZh(b.name)}</span>
                    <span className="font-mono text-[10.5px] text-ash">{fmtLoss(b.loss)}</span>
                  </button>
                ))}
              </div>
            ) : (
              <p className="mt-2 text-[12px] leading-relaxed text-ash">
                当前搭配没有超过 {thresholds.yellow} 的盲区关节。
              </p>
            )}
            {allBlind.length > 5 ? (
              <button
                type="button"
                onClick={() => setShowAllBlind((v) => !v)}
                className="mt-1 text-[10.5px] text-ash underline decoration-hairline underline-offset-4 hover:text-stone"
              >
                {showAllBlind ? '收起' : `展开全部 ${allBlind.length} 个`}
              </button>
            ) : null}
          </div>

          <button
            type="button"
            onClick={() => onGlossary('transfer-loss')}
            className="mt-4 inline-flex items-center gap-1 text-[11.5px] text-ash underline decoration-hairline underline-offset-4 transition-colors hover:text-stone"
          >
            看不懂这些数字？打开指标科普
            <ChevronRight size={12} aria-hidden="true" />
          </button>
        </Card>
      </div>
    </div>
  )
}

function Metric({
  label,
  value,
  hint,
  tone = 'ok',
}: {
  label: string
  value: string
  hint?: string
  tone?: 'ok' | 'risk'
}) {
  return (
    <div className="rounded-md border border-hairline bg-canvas/60 px-3 py-2">
      <div className="text-[10px] text-ash">{label}</div>
      <div
        className={cx(
          'mt-0.5 font-mono text-[16px] leading-tight',
          tone === 'risk' ? 'text-[#b52c18]' : 'text-ink',
        )}
      >
        {value}
      </div>
      {hint ? <div className="mt-0.5 truncate text-[9.5px] text-mute">{hint}</div> : null}
    </div>
  )
}
