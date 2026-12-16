import devRaw from './dev-payload.json'
import { makeDevReplay } from './devFixtures'
import type { Payload, Replay3D, SmplMesh, Vec3 } from './types'

export type PayloadSource = 'baked' | 'dev' | 'empty' | 'error'

export interface LoadedPayload {
  data: Payload | null
  source: PayloadSource
  error?: string
}

function validMesh(mesh: unknown): SmplMesh | null {
  if (!mesh || typeof mesh !== 'object') return null
  const m = mesh as SmplMesh
  if (!Array.isArray(m.v) || !Array.isArray(m.f)) return null
  if (m.v.length !== 6890 * 3 || m.f.length !== 13776 * 3) return null
  if (!m.v.every((n) => typeof n === 'number' && Number.isFinite(n))) return null
  if (!m.f.every((n) => Number.isInteger(n) && n >= 0 && n < 6890)) return null
  return m
}

/** A frame array is 24 joints x 3 finite coordinates. */
function validFrames(frames: unknown): frames is number[][][] {
  if (!Array.isArray(frames) || frames.length < 2) return false
  return frames.every(
    (frame) =>
      Array.isArray(frame) &&
      frame.length === 24 &&
      frame.every(
        (p) =>
          Array.isArray(p) &&
          p.length >= 3 &&
          Number.isFinite(p[0]) &&
          Number.isFinite(p[1]) &&
          Number.isFinite(p[2]),
      ),
  )
}

function validReplay(replay: unknown): Replay3D | null {
  if (!replay || typeof replay !== 'object') return null
  const r = replay as Replay3D
  if (!Array.isArray(r.clips)) return null
  const clips = r.clips.filter(
    (c) =>
      c &&
      validFrames(c.gt_joints) &&
      Array.isArray(c.conditions) &&
      c.conditions.length > 0 &&
      c.conditions.every(
        (k) =>
          Array.isArray(k.joints) &&
          k.joints.length === c.gt_joints.length &&
          validFrames(k.joints),
      ),
  )
  if (!clips.length) return null
  return { ...r, clips }
}

function normalize(raw: unknown): Payload {
  const p = raw as Payload
  const phase1 = p.phase1 ?? ({ available: false } as Payload['phase1'])
  return {
    ...p,
    meta: {
      ...p.meta,
      thresholds: p.meta?.thresholds ?? { green: 0.06, yellow: 0.12 },
    },
    phase1,
    smpl_mesh: validMesh(p.smpl_mesh),
    replay_3d: validReplay(p.replay_3d),
  }
}

export function loadPayload(): LoadedPayload {
  const el = document.getElementById('payload')
  const raw = el?.textContent?.trim() ?? ''

  // A baked payload is always a JSON object. Anything else (including the
  // HTML placeholder) means this file has not been exported yet. Keeping the
  // check structural leaves exactly one placeholder literal in the build,
  // which is the tag the Python exporter replaces.
  if (raw.startsWith('{')) {
    try {
      return { data: normalize(JSON.parse(raw)), source: 'baked' }
    } catch (err) {
      return {
        data: null,
        source: 'error',
        error: err instanceof Error ? err.message : String(err),
      }
    }
  }

  if (import.meta.env.DEV) {
    const base = normalize(devRaw)
    const coords = base.joints.coords as unknown as Vec3[]
    return {
      data: { ...base, replay_3d: makeDevReplay(coords) },
      source: 'dev',
    }
  }

  return { data: null, source: 'empty' }
}
