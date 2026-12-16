export type Dominant = 'right' | 'left'
export type Vec3 = [number, number, number]

export interface Candidate {
  vid: number
  pos: Vec3
  group: string
}

export interface ToleranceCell {
  pct: number | null
  pct_mean: number | null
  nb: number
  worst: number
}

export interface ToleranceEntry {
  vid: number
  base: number
  r2?: ToleranceCell
  r5?: ToleranceCell
}

export interface MarginalRow {
  dominant: Dominant
  k: number
  devices: string
  mean_loss: number
  max_joint_loss: number
  worst_joint: number
  delta_from_prev: number | null
  pct_reduction_from_prev: number | null
  next_delta_loss: number | null
  next_pct_reduction: number | null
  standard3_loss: number
  delta_vs_standard3: number
  pct_delta_vs_standard3: number
}

export interface Preset {
  label: string
  description: string
  focus: number[]
  weights: number[]
}

export interface PresetRec {
  preset: string
  dominant: Dominant
  k: number
  rank: number
  devices: string
  weighted_loss: number
  mean_loss: number
}

export interface AblationRow {
  focus: string
  k: number | string
  devices?: string
  n_samples?: number | string
  mean_loss?: number | string | null
  GlobalAngularError?: number | string | null
  JointPositionError?: number | string | null
  JitterPred?: number | string | null
  [key: string]: unknown
}

export interface CorrelationBlock {
  n: number
  pearson_loss_vs_GAE: number
  spearman_loss_vs_GAE: number
  pearson_loss_vs_MPJPE: number
  spearman_loss_vs_MPJPE: number
}

export interface BenchmarkRow {
  device: string
  k: number | string
  seq_len: number | string
  devices: string
  iters?: number | string
  latency_ms_per_seq_mean?: number | string | null
  latency_ms_per_seq_std?: number | string | null
  latency_ms_per_seq_min?: number | string | null
  ms_per_frame?: number | string | null
  effective_fps?: number | string | null
  peak_vram_mb?: number | string | null
  [key: string]: unknown
}

export interface Phase1 {
  available: boolean
  generated_at?: string | null
  torch?: string | null
  cuda?: string | null
  gpu?: string | null
  source?: string | null
  official_hpe?: { mean_GAE_by_focus?: Record<string, number> | null } | null
  ablation?: {
    table?: AblationRow[]
    correlations?: Record<string, CorrelationBlock> | null
    files_per_focus?: Record<string, number> | null
  } | null
  benchmark?: { table?: BenchmarkRow[] } | null
  overall?: Array<{ k: number; mean_loss: number; gae: number }>
}

export interface SmplMesh {
  v: number[]
  f: number[]
}

export interface ReplayCondition {
  name: string
  devices: string[]
  mean_gae_deg: number
  max_gae_deg: number
  frame_gae_deg?: number[]
  per_joint_gae_deg?: Record<string, number>
  joints: number[][][]
}

export interface ReplayClip {
  file: string
  activity: string
  participant: string
  focus: string
  dominant: string
  fps?: number
  gif_fps?: number
  frames?: number
  rendered_frames?: number
  total_frames?: number
  window: number[]
  gt_joints: number[][][]
  conditions: ReplayCondition[]
}

export interface Replay3D {
  generated_at?: string
  source_fps?: number
  clips: ReplayClip[]
}

export interface Payload {
  meta: {
    generated_at: string
    loss_map: string
    n_joints: number
    n_candidates: number
    thresholds: { green: number; yellow: number }
  }
  joints: {
    names: string[]
    coords: Vec3[]
    ignored: number[]
    parents: number[]
  }
  candidates: Record<Dominant, Record<string, Candidate>>
  transfers: Record<Dominant, Record<string, number[]>>
  dense: Record<Dominant, number[]>
  floor: number[]
  tolerance: Record<Dominant, Record<string, ToleranceEntry>>
  marginal: MarginalRow[]
  presets: Record<string, Preset>
  preset_recs: PresetRec[]
  standard3: Record<Dominant, { loss: number; devices: string }>
  phase1: Phase1
  smpl_mesh?: SmplMesh | null
  replay_3d?: Replay3D | null
  pending?: string
}
