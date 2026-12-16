import type {
  Dominant,
  MarginalRow,
  Payload,
  PresetRec,
  ToleranceCell,
  ToleranceEntry,
} from '../data/types'

export const EVAL_JOINTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19]

export type SupportStatus = 'strong' | 'weak' | 'blind' | 'none'

export interface JointReading {
  index: number
  name: string
  loss: number
  source: string | null
  ignored: boolean
}

export interface ToleranceRow {
  name: string
  base: number
  group: string
  r2?: ToleranceCell
  r5?: ToleranceCell
}

export const STATUS_COLOR: Record<SupportStatus, string> = {
  strong: '#27a644',
  weak: '#ddaa61',
  blind: '#e33a22',
  none: '#7d7971',
}

const JOINT_ZH: Record<string, string> = {
  Pelvis: '骨盆',
  L_Hip: '左髋',
  R_Hip: '右髋',
  Spine1: '腰椎 1',
  L_Knee: '左膝',
  R_Knee: '右膝',
  Spine2: '腰椎 2',
  L_Ankle: '左踝',
  R_Ankle: '右踝',
  Spine3: '腰椎 3',
  L_Foot: '左脚',
  R_Foot: '右脚',
  Neck: '颈',
  L_Collar: '左锁骨',
  R_Collar: '右锁骨',
  Head: '头',
  L_Shoulder: '左肩',
  R_Shoulder: '右肩',
  L_Elbow: '左肘',
  R_Elbow: '右肘',
  L_Wrist: '左腕',
  R_Wrist: '右腕',
  L_Hand: '左手',
  R_Hand: '右手',
}

const GROUP_ZH: Record<string, string> = {
  standard: '标准三件套',
  upper: '上肢',
  lower: '下肢',
  torso: '躯干',
}

const POSITION_HINT: Record<string, string[]> = {
  upper: ['肩侧', '上臂', '肘部', '前臂', '近腕'],
  lower: ['髋侧', '大腿', '膝部', '小腿', '踝上'],
  torso: ['锁骨下', '胸口', '上腹', '下腹', '骨盆前'],
}

export function jointZh(name: string): string {
  return JOINT_ZH[name] ?? name
}

export function groupZh(group: string): string {
  return GROUP_ZH[group] ?? group
}

function sensorMeta(name: string): { zh: string; hint: string; group: string } {
  if (name === 'ear') return { zh: '耳后', hint: '耳后 · 头部稳定', group: 'standard' }
  if (name === 'pocket') return { zh: '裤袋', hint: '裤袋 · 髋部稳定', group: 'standard' }
  if (name === 'wrist') return { zh: '腕表', hint: '腕表 · 日常最方便', group: 'standard' }
  const match = /^a([1-5])_(upper|lower|torso)$/.exec(name)
  if (match) {
    const idx = Number(match[1]) - 1
    const group = match[2]
    const hint = POSITION_HINT[group]?.[idx] ?? `A${idx + 1}`
    return { zh: `${groupZh(group)} A${idx + 1} · ${hint}`, hint, group }
  }
  return { zh: name, hint: '', group: 'standard' }
}

export function sensorZh(name: string): string {
  return sensorMeta(name).zh
}

export function sensorHint(name: string): string {
  return sensorMeta(name).hint
}

export function sensorGroup(name: string): string {
  return sensorMeta(name).group
}

export function deviceList(devices: string): string[] {
  return devices
    .split('+')
    .map((d) => d.trim())
    .filter(Boolean)
}

export function deviceNames(devices: string): string {
  return deviceList(devices)
    .map((d) => sensorZh(d))
    .join(' + ')
}

export function shortDeviceNames(devices: string): string {
  return deviceList(devices)
    .map((d) => (d.startsWith('a') && d.includes('_') ? d.replace('_', '·') : d))
    .join(' + ')
}

export function jointReadings(
  payload: Payload,
  dominant: Dominant,
  selected: Set<string>,
): JointReading[] {
  const transfers = payload.transfers[dominant] ?? {}
  return payload.joints.names.map((name, index) => {
    let loss = Number.POSITIVE_INFINITY
    let source: string | null = null
    for (const sensor of selected) {
      const row = transfers[sensor]
      const value = row?.[index]
      if (typeof value === 'number' && value < loss) {
        loss = value
        source = sensor
      }
    }
    return {
      index,
      name,
      loss,
      source,
      ignored: payload.joints.ignored.includes(index),
    }
  })
}

export function meanOverEval(readings: JointReading[]): number {
  const vals = readings.filter((r) => !r.ignored && Number.isFinite(r.loss)).map((r) => r.loss)
  if (!vals.length) return Number.POSITIVE_INFINITY
  return vals.reduce((a, b) => a + b, 0) / vals.length
}

/** 0.02 (dense ideal) -> 100, 0.22 (almost no support) -> 0. */
export function coverageScore(mean: number): number {
  if (!Number.isFinite(mean)) return 0
  const raw = 100 * (1 - (mean - 0.02) / 0.2)
  return Math.max(0, Math.min(100, Math.round(raw)))
}

export function scoreLabel(score: number): string {
  if (score >= 80) return '覆盖扎实'
  if (score >= 60) return '基本够用'
  if (score >= 40) return '偏弱，存在盲区'
  if (score > 0) return '大量盲区'
  return '尚未选择传感器'
}

export function statusOf(loss: number, thresholds = { green: 0.06, yellow: 0.12 }): SupportStatus {
  if (!Number.isFinite(loss)) return 'none'
  if (loss <= thresholds.green) return 'strong'
  if (loss <= thresholds.yellow) return 'weak'
  return 'blind'
}

export function statusText(status: SupportStatus): string {
  if (status === 'strong') return '实测支撑强'
  if (status === 'weak') return '仅弱覆盖'
  if (status === 'blind') return '模型脑补盲区'
  return '未覆盖'
}

export function bestSourceForJoint(
  payload: Payload,
  dominant: Dominant,
  selected: Set<string>,
  joint: number,
): { source: string | null; loss: number } {
  const transfers = payload.transfers[dominant] ?? {}
  let best: string | null = null
  let loss = Number.POSITIVE_INFINITY
  for (const sensor of selected) {
    const v = transfers[sensor]?.[joint]
    if (typeof v === 'number' && v < loss) {
      loss = v
      best = sensor
    }
  }
  return { source: best, loss }
}

export function topBlindSpots(
  readings: JointReading[],
  thresholds: { green: number; yellow: number },
  limit = 5,
): JointReading[] {
  return readings
    .filter((r) => !r.ignored && r.loss > thresholds.yellow)
    .sort((a, b) => b.loss - a.loss)
    .slice(0, limit)
}

export function marginalFor(payload: Payload, dominant: Dominant): MarginalRow[] {
  return payload.marginal
    .filter((r) => r.dominant === dominant)
    .sort((a, b) => a.k - b.k)
}

export function standardThreeLoss(payload: Payload, dominant: Dominant): number {
  return payload.standard3?.[dominant]?.loss ?? Number.NaN
}

export function optimalDevicesForK(payload: Payload, dominant: Dominant, k: number): string | null {
  return marginalFor(payload, dominant).find((r) => r.k === k)?.devices ?? null
}

export function toleranceRows(payload: Payload, dominant: Dominant): ToleranceRow[] {
  const table = payload.tolerance?.[dominant] ?? {}
  return Object.entries(table).map(([name, entry]: [string, ToleranceEntry]) => ({
    name,
    base: entry.base,
    group: sensorGroup(name),
    r2: entry.r2,
    r5: entry.r5,
  }))
}

export function tolerancePct(row: ToleranceRow, radius: 2 | 5): number {
  const cell = radius === 2 ? row.r2 : row.r5
  return cell?.pct ?? 0
}

export type Sensitivity = 'safe' | 'watch' | 'risk'

export function sensitivityOf(pct: number, radius: 2 | 5): Sensitivity {
  if (radius === 2) return pct <= 1 ? 'safe' : pct <= 5 ? 'watch' : 'risk'
  return pct <= 5 ? 'safe' : pct <= 15 ? 'watch' : 'risk'
}

export function sensitivityZh(s: Sensitivity): string {
  if (s === 'safe') return '抗漂移推荐'
  if (s === 'watch') return '需要留意'
  return '高敏感警告'
}

export function sensitivityColor(s: Sensitivity): string {
  if (s === 'safe') return '#27a644'
  if (s === 'watch') return '#ddaa61'
  return '#e33a22'
}

export function presetRecs(payload: Payload, preset: string, dominant: Dominant): PresetRec[] {
  const rows = (payload.preset_recs ?? []).filter(
    (r) => r.preset === preset && r.dominant === dominant,
  )
  const seen = new Set<string>()
  return rows
    .sort((a, b) => a.rank - b.rank)
    .filter((r) => {
      if (seen.has(r.devices)) return false
      seen.add(r.devices)
      return true
    })
}

export function fmtLoss(v: number | null | undefined, digits = 4): string {
  if (v == null || !Number.isFinite(v)) return '—'
  return v.toFixed(digits)
}

export function fmtPct(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return '—'
  const sign = v >= 0 ? '+' : '−'
  return `${sign}${Math.abs(v).toFixed(digits)}%`
}

export function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v == null || !Number.isFinite(v)) return '—'
  return v.toFixed(digits)
}

export function fmtCompact(v: number | null | undefined, digits = 0): string {
  if (v == null || !Number.isFinite(v)) return '—'
  if (Math.abs(v) >= 1000) return `${(v / 1000).toFixed(1)}k`
  return v.toFixed(digits)
}

export function num(v: unknown): number | null {
  if (v == null || v === '') return null
  const n = typeof v === 'number' ? v : Number(v)
  return Number.isFinite(n) ? n : null
}

export const EVIDENCE_FALLBACK = [
  {
    activity: 'Squats',
    participant: 'P10',
    note: '深蹲把身体压到最低点时，单腕表对下半身几乎只能靠模型补。',
    rows: [
      { name: '1-IMU 腕表', gae: 38.3 },
      { name: '标准 3-IMU', gae: 31.57 },
      { name: 'imuplace 3-IMU', gae: 28.91 },
      { name: '8-IMU 全配', gae: 25.38 },
    ],
  },
  {
    activity: 'Golf Swing',
    participant: 'P10',
    note: '挥杆时上肢转速最高，腕表落后最明显；第三颗传感器的收益取决于放在哪。',
    rows: [
      { name: '1-IMU 腕表', gae: 49.19 },
      { name: '标准 3-IMU', gae: 36.91 },
      { name: 'imuplace 3-IMU', gae: 36.1 },
      { name: '8-IMU 全配', gae: 36.92 },
    ],
  },
]

export const PHASE3_CONDITION_COLORS = ['#e33a22', '#ddaa61', '#27a644', '#849671']
