import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Layers, LayoutGrid, Pause, Play } from 'lucide-react'
import type { ReplayClip } from '../data/types'
import { EVIDENCE_FALLBACK, PHASE3_CONDITION_COLORS, fmtNum } from '../lib/metrics'
import { Badge } from './ui'
import { cx } from '../lib/cx'

const PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
const EDGES = PARENTS.map((p, i) => [p, i] as const).filter(([p]) => p >= 0)
const GAP = 10

function reducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

export function activityZh(activity: string): string {
  const key = activity.toLowerCase()
  if (key.includes('squat')) return '深蹲'
  if (key.includes('golf')) return '高尔夫挥杆'
  return activity
}

export function focusZh(focus: string): string {
  const key = focus.toLowerCase()
  if (key.includes('torso')) return '躯干'
  if (key.includes('upper')) return '上肢'
  if (key.includes('lower')) return '下肢'
  return focus
}

function frameCount(clip: ReplayClip) {
  return clip.frames ?? clip.rendered_frames ?? clip.gt_joints.length
}

function clipFps(clip: ReplayClip) {
  return clip.fps ?? clip.gif_fps ?? 20
}

interface Norm {
  scale: number
  ox: number
  oy: number
  oz: number
}

function normalize(clip: ReplayClip): Norm {
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let minZ = Infinity
  let maxZ = -Infinity
  for (const f of clip.gt_joints) {
    for (const p of f) {
      if (p[0] < minX) minX = p[0]
      if (p[0] > maxX) maxX = p[0]
      if (p[1] < minY) minY = p[1]
      if (p[1] > maxY) maxY = p[1]
      if (p[2] < minZ) minZ = p[2]
      if (p[2] > maxZ) maxZ = p[2]
    }
  }
  const height = Math.max(0.8, maxY - minY)
  const scale = 1.7 / height
  return {
    scale,
    ox: -((minX + maxX) / 2) * scale,
    oy: -minY * scale,
    oz: -((minZ + maxZ) / 2) * scale,
  }
}

interface PredHandles {
  pred: THREE.LineSegments
  points: THREE.Points
  predGeo: THREE.BufferGeometry
  pointGeo: THREE.BufferGeometry
}

interface GtHandles {
  gt: THREE.LineSegments
  gtGeo: THREE.BufferGeometry
}

function addStage(scene: THREE.Scene) {
  scene.add(new THREE.AmbientLight(0xfff3e2, 0.5))
  scene.add(new THREE.HemisphereLight(0xfff1dd, 0x1d1b18, 1.4))
  const key = new THREE.DirectionalLight(0xfff6e8, 2.2)
  key.position.set(2, 4, 3)
  scene.add(key)
  const rim = new THREE.DirectionalLight(0xb9c9dd, 1.1)
  rim.position.set(-3, 2, -2)
  scene.add(rim)
  const grid = new THREE.GridHelper(3.2, 12, 0x45454c, 0x2b2b30)
  const mats = Array.isArray(grid.material) ? grid.material : [grid.material]
  mats.forEach((m) => {
    m.transparent = true
    m.opacity = 0.5
  })
  scene.add(grid)
}

function makeGroundTruth(scene: THREE.Scene): GtHandles {
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(EDGES.length * 6), 3))
  const gt = new THREE.LineSegments(
    geo,
    new THREE.LineDashedMaterial({
      color: 0xd8d2c6,
      dashSize: 0.045,
      gapSize: 0.03,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    }),
  )
  gt.computeLineDistances()
  scene.add(gt)
  return { gt, gtGeo: geo }
}

function makePrediction(scene: THREE.Scene, color: string): PredHandles {
  const predGeo = new THREE.BufferGeometry()
  predGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(EDGES.length * 6), 3))
  const pred = new THREE.LineSegments(
    predGeo,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.96 }),
  )
  scene.add(pred)

  const pointGeo = new THREE.BufferGeometry()
  pointGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(72), 3))
  const points = new THREE.Points(
    pointGeo,
    new THREE.PointsMaterial({
      color,
      size: 0.038,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.95,
    }),
  )
  scene.add(points)
  return { pred, points, predGeo, pointGeo }
}

function world(p: number[], n: Norm): [number, number, number] {
  return [p[0] * n.scale + n.ox, p[1] * n.scale + n.oy, p[2] * n.scale + n.oz]
}

function writeGroundTruth(h: GtHandles, frames: number[][][], frame: number, n: Norm) {
  const f = Math.max(0, Math.min(frame, frames.length - 1))
  const joints = frames[f]
  const arr = h.gtGeo.getAttribute('position') as THREE.BufferAttribute
  EDGES.forEach(([parent, child], i) => {
    const a = world(joints[parent], n)
    const b = world(joints[child], n)
    arr.setXYZ(i * 2, a[0], a[1], a[2])
    arr.setXYZ(i * 2 + 1, b[0], b[1], b[2])
  })
  arr.needsUpdate = true
  h.gtGeo.computeBoundingSphere()
  h.gt.computeLineDistances()
}

function writePrediction(h: PredHandles, frames: number[][][], frame: number, n: Norm) {
  const f = Math.max(0, Math.min(frame, frames.length - 1))
  const joints = frames[f]
  const arr = h.predGeo.getAttribute('position') as THREE.BufferAttribute
  const pts = h.pointGeo.getAttribute('position') as THREE.BufferAttribute
  EDGES.forEach(([parent, child], i) => {
    const a = world(joints[parent], n)
    const b = world(joints[child], n)
    arr.setXYZ(i * 2, a[0], a[1], a[2])
    arr.setXYZ(i * 2 + 1, b[0], b[1], b[2])
  })
  for (let j = 0; j < joints.length; j++) {
    const p = world(joints[j], n)
    pts.setXYZ(j, p[0], p[1], p[2])
  }
  arr.needsUpdate = true
  pts.needsUpdate = true
  h.predGeo.computeBoundingSphere()
  h.pointGeo.computeBoundingSphere()
}

function SkeletonCanvas({
  clip,
  frame,
  mode,
}: {
  clip: ReplayClip
  frame: number
  mode: 'grid' | 'focus'
}) {
  const hostRef = useRef<HTMLDivElement>(null)
  const frameRef = useRef(frame)
  frameRef.current = frame
  const applyRef = useRef<((f: number) => void) | null>(null)

  useEffect(() => {
    const host = hostRef.current
    if (!host) return
    const n = normalize(clip)
    const conditions = clip.conditions.slice(0, 4)
    const palette = PHASE3_CONDITION_COLORS

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(0x19191c, 1)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.1
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.touchAction = 'none'
    host.appendChild(renderer.domElement)

    const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 30)
    camera.position.set(0.5, 1.35, 3.8)
    camera.lookAt(0, 0.92, 0)

    const scenes: THREE.Scene[] = []
    const preds: PredHandles[] = []
    const gts: GtHandles[] = []

    if (mode === 'grid') {
      conditions.forEach((_, i) => {
        const scene = new THREE.Scene()
        addStage(scene)
        preds.push(makePrediction(scene, palette[i % palette.length]))
        gts.push(makeGroundTruth(scene))
        scenes.push(scene)
      })
    } else {
      const scene = new THREE.Scene()
      addStage(scene)
      gts.push(makeGroundTruth(scene))
      conditions.forEach((_, i) => {
        preds.push(makePrediction(scene, palette[i % palette.length]))
      })
      scenes.push(scene)
    }

    // Both modes share one orbitable camera; in grid mode it turns all four
    // panels together, which keeps the comparison honest.
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.target.set(0, 0.92, 0)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.enablePan = false
    controls.minDistance = 1.2
    controls.maxDistance = 7
    controls.update()

    const resize = () => {
      const rect = host.getBoundingClientRect()
      const w = Math.max(1, rect.width)
      const h = Math.max(1, rect.height)
      renderer.setSize(w, h, false)
      if (mode === 'grid') {
        const tw = Math.max(1, (w - GAP) / 2)
        const th = Math.max(1, (h - GAP) / 2)
        camera.aspect = tw / th
      } else {
        camera.aspect = w / h
      }
      camera.updateProjectionMatrix()
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(host)

    const apply = (f: number) => {
      if (mode === 'grid') {
        conditions.forEach((cond, i) => {
          if (preds[i]) writePrediction(preds[i], cond.joints, f, n)
          if (gts[i]) writeGroundTruth(gts[i], clip.gt_joints, f, n)
        })
      } else {
        conditions.forEach((cond, i) => {
          if (preds[i]) writePrediction(preds[i], cond.joints, f, n)
        })
        if (gts[0]) writeGroundTruth(gts[0], clip.gt_joints, f, n)
      }
    }
    applyRef.current = apply
    apply(frameRef.current)

    renderer.setAnimationLoop(() => {
      controls?.update()
      const w = renderer.domElement.clientWidth
      const h = renderer.domElement.clientHeight
      if (mode === 'grid') {
        const tw = (w - GAP) / 2
        const th = (h - GAP) / 2
        renderer.setScissorTest(true)
        conditions.forEach((_, i) => {
          const col = i % 2
          const row = Math.floor(i / 2)
          const x = col * (tw + GAP)
          const y = h - (row + 1) * th - row * GAP
          renderer.setViewport(x, y, tw, th)
          renderer.setScissor(x, y, tw, th)
          renderer.render(scenes[i], camera)
        })
        renderer.setScissorTest(false)
      } else {
        renderer.setScissorTest(false)
        renderer.setViewport(0, 0, w, h)
        renderer.render(scenes[0], camera)
      }
    })

    return () => {
      applyRef.current = null
      ro.disconnect()
      renderer.setAnimationLoop(null)
      controls?.dispose()
      scenes.forEach((scene) =>
        scene.traverse((obj) => {
          const mesh = obj as THREE.Mesh
          mesh.geometry?.dispose()
          const m = mesh.material as THREE.Material | THREE.Material[] | undefined
          if (Array.isArray(m)) m.forEach((x) => x.dispose())
          else m?.dispose()
        }),
      )
      renderer.dispose()
      if (renderer.domElement.parentElement === host) host.removeChild(renderer.domElement)
    }
  }, [clip, mode])

  useEffect(() => {
    applyRef.current?.(frame)
  }, [frame, clip, mode])

  return (
    <div className="absolute inset-0">
      <div ref={hostRef} className="absolute inset-0" />
      <div className="pointer-events-none absolute bottom-2 right-3 text-[9.5px] text-white/30">
        拖拽旋转 · 滚轮缩放
      </div>
      {mode === 'grid' ? (
        <div className="pointer-events-none absolute inset-0 grid grid-cols-2 grid-rows-2 gap-[10px]">
          {clip.conditions.slice(0, 4).map((cond, i) => {
            const live = cond.frame_gae_deg?.[Math.min(frame, Math.max(0, cond.frame_gae_deg.length - 1))]
            return (
              <div key={cond.name} className="relative">
                <div className="absolute left-3 top-2.5 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ background: PHASE3_CONDITION_COLORS[i % 4] }}
                    aria-hidden="true"
                  />
                  <span className="text-[11px] font-medium text-white/85">{cond.name}</span>
                  <span className="font-mono text-[10px] text-white/40">
                    均值 {fmtNum(cond.mean_gae_deg, 1)}°
                  </span>
                  <span
                    className="font-mono text-[11px] font-semibold"
                    style={{ color: PHASE3_CONDITION_COLORS[i % 4] }}
                  >
                    {live != null ? `${live.toFixed(1)}°` : ''}
                  </span>
                </div>
                <div className="absolute bottom-2 left-3 text-[9.5px] text-white/30">
                  灰虚线 = OptiTrack 真值
                </div>
                {i === 0 ? (
                  <div className="absolute right-2 top-2 rounded-full bg-white/10 px-2 py-0.5 text-[9px] text-white/55">
                    仅腕表
                  </div>
                ) : null}
                {i === 2 ? (
                  <div className="absolute right-2 top-2 rounded-full bg-emerald/20 px-2 py-0.5 text-[9px] text-[#9fdcae]">
                    imuplace
                  </div>
                ) : null}
              </div>
            )
          })}
        </div>
      ) : (
        <div className="pointer-events-none absolute left-3 top-3 flex flex-col gap-1.5 rounded-md border border-white/10 bg-ink/65 px-3 py-2 backdrop-blur-md">
          <div className="text-[9.5px] tracking-[0.08em] text-white/40">聚焦叠影</div>
          {clip.conditions.slice(0, 4).map((cond, i) => {
            const live = cond.frame_gae_deg?.[Math.min(frame, Math.max(0, cond.frame_gae_deg.length - 1))]
            return (
              <div key={cond.name} className="flex items-center gap-2">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ background: PHASE3_CONDITION_COLORS[i % 4] }}
                />
                <span className="max-w-[180px] truncate text-[10.5px] text-white/70">
                  {cond.name}
                </span>
                <span
                  className="ml-auto font-mono text-[10.5px]"
                  style={{ color: PHASE3_CONDITION_COLORS[i % 4] }}
                >
                  {live != null ? `${live.toFixed(1)}°` : `${fmtNum(cond.mean_gae_deg, 1)}°`}
                </span>
              </div>
            )
          })}
          <div className="mt-0.5 flex items-center gap-1.5 border-t border-white/10 pt-1.5 text-[9.5px] text-white/40">
            <i className="h-px w-4 border-t border-dashed border-[#d8d2c6]" />
            OptiTrack 真值
          </div>
        </div>
      )}
    </div>
  )
}

export function ReplayTheater({ clips }: { clips: ReplayClip[] | null }) {
  const [clipIndex, setClipIndex] = useState(0)
  const [mode, setMode] = useState<'grid' | 'focus'>('grid')
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(() => !reducedMotion())
  const [speed, setSpeed] = useState(1)
  const clip = clips?.[clipIndex] ?? null
  const total = clip ? frameCount(clip) : 0

  useEffect(() => {
    setFrame(0)
  }, [clipIndex, clips])

  useEffect(() => {
    if (!playing || !clip) return
    let raf = 0
    let last = performance.now()
    let acc = 0
    const fps = clipFps(clip)
    const tick = (now: number) => {
      acc += ((now - last) / 1000) * fps * speed
      last = now
      if (acc >= 1) {
        const step = Math.floor(acc)
        acc -= step
        setFrame((f) => (f + step) % Math.max(1, total))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed, clip, total])

  const live = useMemo(() => {
    if (!clip) return []
    return clip.conditions.map((c) => {
      const idx = Math.min(frame, Math.max(0, (c.frame_gae_deg?.length ?? 1) - 1))
      return c.frame_gae_deg?.[idx] ?? c.mean_gae_deg
    })
  }, [clip, frame])

  if (!clips?.length || !clip) return <ReplayFallback />

  const worst = live.length ? Math.max(...live) : 0
  const best = live.length ? Math.min(...live) : 0
  const imuMean = clip.conditions[2]?.mean_gae_deg ?? 0
  const wristMean = clip.conditions[0]?.mean_gae_deg ?? 0
  const isSquat = activityZh(clip.activity) === '深蹲'

  return (
    <div className="overflow-hidden rounded-lg border border-ink-stage-soft bg-ink-stage">
      <div className="flex flex-wrap items-center gap-2 border-b border-white/8 px-4 py-3">
        <div className="flex flex-wrap gap-1.5">
          {clips.map((c, i) => (
            <button
              key={`${c.file}-${i}`}
              type="button"
              aria-pressed={clipIndex === i}
              onClick={() => setClipIndex(i)}
              className="glass-pill"
            >
              {c.participant} · {activityZh(c.activity)}
              <span className="text-white/35">· {focusZh(c.focus)}</span>
            </button>
          ))}
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            className="glass-pill"
            aria-pressed={mode === 'grid'}
            onClick={() => setMode('grid')}
          >
            <LayoutGrid size={12} aria-hidden="true" />
            四路并排
          </button>
          <button
            type="button"
            className="glass-pill"
            aria-pressed={mode === 'focus'}
            onClick={() => setMode('focus')}
          >
            <Layers size={12} aria-hidden="true" />
            聚焦叠影
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 border-b border-white/8 px-4 py-2.5">
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          className="inline-flex h-9 items-center gap-2 rounded-full bg-primary px-4 text-[12px] font-semibold text-white transition-colors hover:bg-[#1f5fc0]"
        >
          {playing ? <Pause size={13} aria-hidden="true" /> : <Play size={13} aria-hidden="true" />}
          {playing ? '暂停' : '播放'}
        </button>
        <div className="flex rounded-full border border-white/12 p-0.5">
          {[0.5, 1, 1.5].map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setSpeed(s)}
              aria-pressed={speed === s}
              className={cx(
                'rounded-full px-2.5 py-1 font-mono text-[10.5px] transition-colors',
                speed === s ? 'bg-white/90 text-ink' : 'text-white/55 hover:text-white',
              )}
            >
              {s}x
            </button>
          ))}
        </div>
        <div className="ml-auto flex items-center gap-3 font-mono text-[10.5px] text-white/45">
          <span>
            frame {frame + 1} / {total}
          </span>
          <span>{clipFps(clip)} FPS</span>
        </div>
      </div>

      <div className="relative h-[420px] bg-ink-stage sm:h-[540px] xl:h-[600px]">
        <SkeletonCanvas clip={clip} frame={frame} mode={mode} />
      </div>

      <div className="border-t border-white/8 px-4 py-3">
        <input
          type="range"
          className="range"
          min={0}
          max={Math.max(0, total - 1)}
          value={Math.min(frame, Math.max(0, total - 1))}
          onChange={(e) => {
            setPlaying(false)
            setFrame(Number(e.target.value))
          }}
          aria-label="回放时间轴"
        />
        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1.5">
          {clip.conditions.slice(0, 4).map((cond, i) => (
            <span key={cond.name} className="inline-flex items-center gap-1.5 text-[10.5px] text-white/60">
              <span
                className="h-2 w-2 rounded-full"
                style={{ background: PHASE3_CONDITION_COLORS[i % 4] }}
              />
              <span className="max-w-[150px] truncate">{cond.name}</span>
              <span className="font-mono text-white/85">{fmtNum(live[i], 1)}°</span>
            </span>
          ))}
          <span className="ml-auto text-[10px] text-white/35">
            灰虚线为 OptiTrack 真值 · {playing ? '播放中' : '已暂停'}
          </span>
        </div>
      </div>

      <div className="border-t border-white/8 bg-[#202024] px-4 py-3">
        <div className="flex flex-wrap items-start gap-x-6 gap-y-2">
          <div className="max-w-[56ch] text-[11.5px] leading-relaxed text-white/65">
            <span className="font-medium text-white">这一帧在证明什么 · </span>
            {isSquat
              ? '深蹲把身体压到最低点时，下半身离腕表最远。单腕表只能靠模型脑补，而 imuplace 把第三颗放在躯干，让 3 颗组合更贴近灰线。'
              : '挥杆时上肢转速最高，单腕表最吃亏；第三颗放在上臂或耳后会改变收益结构，但这段动作里各 3 颗方案的差距比深蹲小。'}
          </div>
          <div className="flex flex-wrap gap-2 text-[10.5px]">
            <span className="rounded-full border border-white/12 bg-white/5 px-2.5 py-1 text-[#f0a495]">
              最差 {fmtNum(worst, 1)}°
            </span>
            <span className="rounded-full border border-white/12 bg-white/5 px-2.5 py-1 text-[#9fdcae]">
              最好 {fmtNum(best, 1)}°
            </span>
            <span className="rounded-full border border-white/12 bg-white/5 px-2.5 py-1 text-white/65">
              窗口均值 腕表 {wristMean.toFixed(1)}° → imuplace {imuMean.toFixed(1)}°
            </span>
          </div>
        </div>
      </div>
    </div>
  )
}

function ReplayFallback() {
  return (
    <div className="rounded-lg border border-hairline bg-surface p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="eyebrow">PHASE 3 · STATIC SUMMARY</div>
          <h3 className="mt-1.5 text-[21px] text-ink">逐帧 3D 回放未嵌入</h3>
          <p className="mt-1.5 max-w-[62ch] text-[12.5px] leading-relaxed text-ash">
            当前导出的 payload 没有 replay_3d。下面是 Phase 3 报告的静态摘要；重新运行
            <code className="mx-1 rounded bg-canvas px-1.5 py-0.5 font-mono text-[11px]">
              export-html
            </code>
            并带上逐帧关节数据后，这里会变成可旋转的四路 3D 剧场。
          </p>
        </div>
        <Badge tone="gold">静态数据</Badge>
      </div>
      <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
        {EVIDENCE_FALLBACK.map((clip) => (
          <div key={clip.activity} className="rounded-md border border-hairline bg-canvas/60 p-4">
            <div className="flex items-baseline justify-between gap-2">
              <div className="text-[13px] font-semibold text-ink">
                {clip.participant} · {activityZh(clip.activity)}
              </div>
              <span className="font-mono text-[10px] text-mute">mean GAE</span>
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-ash">{clip.note}</p>
            <div className="mt-2.5 space-y-1.5">
              {clip.rows.map((row, i) => (
                <div key={row.name} className="flex items-center gap-2">
                  <span className="w-[92px] shrink-0 text-[10.5px] text-stone">{row.name}</span>
                  <div className="h-2 flex-1 overflow-hidden rounded-full bg-hairline">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.min(100, (row.gae / 50) * 100)}%`,
                        background: PHASE3_CONDITION_COLORS[i % 4],
                      }}
                    />
                  </div>
                  <span className="w-[42px] text-right font-mono text-[10.5px] text-ink">
                    {row.gae.toFixed(1)}°
                  </span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
