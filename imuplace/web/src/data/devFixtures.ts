import type { Replay3D, ReplayClip, Vec3 } from './types'

/**
 * Development-only synthetic replay. The baked page gets real per-frame data
 * from `web_export.py`; `vite dev` has no payload at all, so this keeps the
 * theatre interactive without shipping a fake mesh.
 */
const PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]

const ARM = new Set([13, 14, 16, 17, 18, 19, 20, 21, 22, 23])
const LOWER = new Set([1, 2, 4, 5, 7, 8, 10, 11])

function cloneJoints(base: Vec3[][]): Vec3[][] {
  return base.map((f) => f.map((p) => [...p] as Vec3))
}

function squat(base: Vec3[][], t: number): Vec3[][] {
  const out = cloneJoints(base)
  const bend = 0.5 - 0.5 * Math.cos(Math.PI * 2 * t)
  const drop = 0.24 * bend
  const parents = PARENTS
  for (let f = 0; f < out.length; f++) {
    for (let j = 0; j < 24; j++) {
      const p = out[f][j]
      if (LOWER.has(j)) continue
      const lowerBody = j === 1 || j === 2 || j === 4 || j === 5
      const factor = j === 0 ? 1 : j >= 3 && j <= 15 ? 0.88 : 0.82
      p[1] -= drop * factor
      if (j === 4 || j === 5) {
        p[1] += drop * 0.35
        p[2] += 0.3 * bend
      }
      if (ARM.has(j)) {
        const root = parents[j]
        const rp = out[f][root]
        if (root >= 0 && j !== 16 && j !== 17) {
          p[0] += (Math.sign(p[0]) * 0.1 - p[0]) * 0.25 * bend
          p[1] += (rp[1] - 0.5 - p[1]) * 0.16 * bend
          p[2] += 0.32 * bend
        }
        if (j === 16 || j === 17) {
          p[2] += 0.24 * bend
          p[1] -= 0.06 * bend
        }
      }
      if (lowerBody) p[2] += 0.05 * bend
    }
  }
  return out
}

function golf(base: Vec3[][], t: number): Vec3[][] {
  const out = cloneJoints(base)
  const phase = Math.PI * 2 * t
  const twist = 0.72 * Math.sin(phase)
  const lift = 0.5 - 0.5 * Math.cos(phase)
  for (let f = 0; f < out.length; f++) {
    const pelvis = base[f][0]
    for (let j = 0; j < 24; j++) {
      const p = out[f][j]
      if (j === 0) continue
      const above = j >= 3 || ARM.has(j)
      if (above) {
        const dx = p[0] - pelvis[0]
        const dz = p[2] - pelvis[2]
        const a = twist * (j >= 12 ? 1 : 0.7)
        p[0] = pelvis[0] + dx * Math.cos(a) - dz * Math.sin(a)
        p[2] = pelvis[2] + dx * Math.sin(a) + dz * Math.cos(a)
      }
      if (ARM.has(j)) {
        p[1] += 0.16 * Math.sin(phase + 0.6) * (j >= 18 ? 1.4 : 0.8)
        p[2] += 0.18 * lift * (j >= 18 ? 1.6 : 0.7)
      }
      if (j === 4 || j === 5) {
        p[2] += 0.06 * Math.sin(phase)
        p[1] -= 0.02 * lift
      }
    }
  }
  return out
}

const CONDITION_TEMPLATES = [
  {
    name: '1-IMU (wrist)',
    devices: ['wrist'],
    mean: [38.2964, 49.19],
    amp: [0.115, 0.095],
    lowerBias: true,
  },
  {
    name: '3-IMU Standard (wrist+pocket+ear)',
    devices: ['wrist', 'pocket', 'ear'],
    mean: [31.5681, 36.91],
    amp: [0.062, 0.06],
    lowerBias: false,
  },
  {
    name: '3-IMU imuplace (wrist+pocket+a2_torso)',
    devices: ['wrist', 'pocket', 'a2_torso'],
    mean: [28.9113, 36.1],
    amp: [0.048, 0.055],
    lowerBias: false,
  },
  {
    name: '8-IMU Dense (all 8)',
    devices: ['wrist', 'pocket', 'ear', 'a1', 'a2', 'a3', 'a4', 'a5'],
    mean: [25.38, 36.92],
    amp: [0.032, 0.048],
    lowerBias: false,
  },
]

function perturbed(gt: Vec3[][], condition: number, clip: number): Vec3[][] {
  const tpl = CONDITION_TEMPLATES[condition]
  const frames = gt.length
  const amp = tpl.amp[clip]
  return gt.map((frame, f) => {
    const t = f / Math.max(1, frames - 1)
    return frame.map((p, j) => {
      const bias = tpl.lowerBias && LOWER.has(j) ? 1.75 : 1
      const limb = j >= 18 ? 1.25 : 1
      const ph = t * Math.PI * 2 + j * 0.7
      const wobble = Math.sin(ph) * 0.55 + Math.sin(ph * 2.3 + 1.1) * 0.45
      const dx = amp * bias * limb * wobble
      const dz = amp * bias * limb * Math.cos(ph * 1.3)
      const dy = amp * 0.35 * Math.sin(ph * 0.8)
      return [p[0] + dx, p[1] + dy, p[2] + dz] as Vec3
    })
  })
}

function frameGae(mean: number, frames: number, seed: number): number[] {
  return Array.from({ length: frames }, (_, f) => {
    const t = f / Math.max(1, frames - 1)
    const wave = 0.78 + 0.3 * (0.5 + 0.5 * Math.sin(t * Math.PI * 2 + seed))
    const jitter = 0.05 * Math.sin(t * 21 + seed * 3)
    return Math.round(mean * (wave + jitter) * 10) / 10
  })
}

export function makeDevReplay(coords: Vec3[]): Replay3D {
  const frames = 44
  const makeClip = (
    activity: string,
    focus: string,
    motion: (base: Vec3[][], t: number) => Vec3[][],
    clipIndex: number,
  ): ReplayClip => {
    const base = Array.from({ length: frames }, () => coords.map((p) => [...p] as Vec3))
    const animated = Array.from({ length: frames }, (_, f) =>
      motion(base, f / Math.max(1, frames - 1))[0],
    )
    const gt = animated.map((frame) => frame.map((p) => [p[0], p[1], p[2]] as Vec3))
    return {
      file: `dev_${activity}.pt`,
      activity,
      participant: 'P10',
      focus,
      dominant: 'right',
      fps: 20,
      frames,
      window: [0, frames],
      gt_joints: gt,
      conditions: CONDITION_TEMPLATES.map((tpl, c) => {
        const joints = perturbed(gt, c, clipIndex)
        const g = frameGae(tpl.mean[clipIndex], frames, c + clipIndex)
        return {
          name: tpl.name,
          devices: tpl.devices,
          mean_gae_deg: tpl.mean[clipIndex],
          max_gae_deg: Math.max(...g),
          frame_gae_deg: g,
          per_joint_gae_deg: {},
          joints,
        }
      }),
    }
  }

  return {
    generated_at: new Date().toISOString(),
    source_fps: 20,
    clips: [
      makeClip('Squats', 'torso', squat, 0),
      makeClip('Golf Swing', 'upper', golf, 1),
    ],
  }
}
