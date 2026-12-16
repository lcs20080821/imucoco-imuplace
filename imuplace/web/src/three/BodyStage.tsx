import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import gsap from 'gsap'
import { RotateCcw } from 'lucide-react'
import type { Dominant, Payload, Vec3 } from '../data/types'
import {
  STATUS_COLOR,
  sensorZh,
  fmtPct,
  fmtLoss,
  jointZh,
  jointReadings,
  statusOf,
  statusText,
  type SupportStatus,
} from '../lib/metrics'

export type BodyHover =
  | { kind: 'sensor'; name: string }
  | { kind: 'joint'; index: number }
  | null

interface BodyStageProps {
  payload: Payload
  dominant: Dominant
  selected: Set<string>
  score: number
  blindCount: number
  focusJoint: number | null
  onHover?: (hover: BodyHover) => void
  onPickSensor?: (name: string) => void
  onPickJoint?: (index: number) => void
}

interface HoverState {
  kind: 'sensor' | 'joint'
  key: string | number
}

type ViewName = 'front' | 'back' | 'side' | 'reset'

const REDUCED = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

function disposeGroup(group: THREE.Group) {
  group.traverse((obj) => {
    const mesh = obj as THREE.Mesh
    if (mesh.geometry) mesh.geometry.dispose()
  })
  group.clear()
}

function boneRadius(child: number): number {
  if (child === 12) return 0.045
  if (child === 15) return 0.045
  if ([1, 2, 4, 5, 7, 8, 10, 11].includes(child)) return 0.062
  if ([13, 14, 16, 17].includes(child)) return 0.042
  if ([18, 19, 20, 21, 22, 23].includes(child)) return 0.032
  return 0.09
}

function makeCapsuleBetween(a: Vec3, b: Vec3, radius: number, mat: THREE.Material): THREE.Mesh {
  const start = new THREE.Vector3(...a)
  const end = new THREE.Vector3(...b)
  const dir = new THREE.Vector3().subVectors(end, start)
  const len = Math.max(0.01, dir.length())
  const geo = new THREE.CapsuleGeometry(radius, len, 4, 12)
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.copy(start).add(end).multiplyScalar(0.5)
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize())
  return mesh
}

export function BodyStage({
  payload,
  dominant,
  selected,
  score,
  blindCount,
  focusJoint,
  onHover,
  onPickSensor,
  onPickJoint,
}: BodyStageProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const tooltipRef = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<HoverState | null>(null)
  const hoverRef = useRef<HoverState | null>(null)
  const [view, setView] = useState<ViewName>('reset')
  const stateRef = useRef<{
    renderer: THREE.WebGLRenderer
    scene: THREE.Scene
    camera: THREE.PerspectiveCamera
    controls: OrbitControls
    bodyGroup: THREE.Group
    dynamic: THREE.Group
    floor: THREE.Group
    hits: THREE.Object3D[]
    hoverObj: THREE.Object3D | null
    mats: Record<string, THREE.Material>
    cam: { h: number; targetY: number; dist: number }
    rings: THREE.Mesh[]
    focusRing: THREE.Mesh | null
    raycaster: THREE.Raycaster
    pointer: THREE.Vector2
    markDirty: () => void
    dispose: () => void
  } | null>(null)
  const cbRef = useRef({ onHover, onPickSensor, onPickJoint })
  cbRef.current = { onHover, onPickSensor, onPickJoint }

  const readings = useMemo(
    () => jointReadings(payload, dominant, selected),
    [payload, dominant, selected],
  )
  const thresholds = payload.meta.thresholds ?? { green: 0.06, yellow: 0.12 }

  // ---- scene bootstrap (once per payload) ----
  useEffect(() => {
    const host = hostRef.current
    if (!host) return

    const scene = new THREE.Scene()
    scene.background = new THREE.Color('#19191c')

    const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 60)
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    host.appendChild(renderer.domElement)
    renderer.domElement.style.display = 'block'
    renderer.domElement.style.width = '100%'
    renderer.domElement.style.height = '100%'
    renderer.domElement.style.touchAction = 'none'
    renderer.domElement.style.cursor = 'grab'

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.enablePan = false
    controls.minDistance = 1.2
    controls.maxDistance = 7
    controls.rotateSpeed = 0.75
    controls.zoomSpeed = 0.8

    scene.add(new THREE.AmbientLight(0xfff3e2, 0.32))
    const hemi = new THREE.HemisphereLight(0xfff1dd, 0x2b2620, 1.15)
    scene.add(hemi)
    const key = new THREE.DirectionalLight(0xfff6e8, 2.1)
    key.position.set(2.4, 4.2, 3.4)
    scene.add(key)
    const rim = new THREE.DirectionalLight(0xc7d6e8, 1.25)
    rim.position.set(-3.2, 1.6, -2.6)
    scene.add(rim)
    const warm = new THREE.PointLight(0xddaa61, 0.55, 8, 2)
    warm.position.set(0, 0.5, -2.4)
    scene.add(warm)

    // Fit the camera to the mesh (or joints when the mesh is absent).
    const meshData = payload.smpl_mesh
    const box = new THREE.Box3()
    if (meshData) {
      for (let i = 0; i < meshData.v.length; i += 3) {
        box.expandByPoint(new THREE.Vector3(meshData.v[i], meshData.v[i + 1], meshData.v[i + 2]))
      }
    } else {
      for (const p of payload.joints.coords) box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2]))
    }
    const center = box.getCenter(new THREE.Vector3())
    const size = box.getSize(new THREE.Vector3())
    const h = Math.max(1.2, size.y)
    const offset = new THREE.Vector3(-center.x, -box.min.y, -center.z)
    const targetY = h * 0.52
    const dist = Math.min(4.6, Math.max(2.6, h * 1.95))

    const bodyGroup = new THREE.Group()
    bodyGroup.position.copy(offset)
    scene.add(bodyGroup)

    // Body silhouette, kept static across selection changes.
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0xf3ecdf,
      roughness: 0.56,
      metalness: 0.04,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
      side: THREE.FrontSide,
    })
    if (meshData) {
      const geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.Float32BufferAttribute(meshData.v, 3))
      geo.setIndex(meshData.f)
      geo.computeVertexNormals()
      const mesh = new THREE.Mesh(geo, bodyMat)
      mesh.renderOrder = 0
      bodyGroup.add(mesh)
    } else {
      const capsuleMat = new THREE.MeshStandardMaterial({
        color: 0xf3ecdf,
        roughness: 0.62,
        metalness: 0.03,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
      const coords = payload.joints.coords
      payload.joints.parents.forEach((parent, child) => {
        if (parent < 0) return
        bodyGroup.add(
          makeCapsuleBetween(coords[parent], coords[child], boneRadius(child), capsuleMat),
        )
      })
      const headGeo = new THREE.SphereGeometry(0.105, 20, 16)
      const head = new THREE.Mesh(headGeo, capsuleMat)
      head.position.set(...coords[15])
      bodyGroup.add(head)
      const pelvisGeo = new THREE.SphereGeometry(0.13, 18, 14)
      const pelvis = new THREE.Mesh(pelvisGeo, capsuleMat)
      pelvis.position.set(...coords[0])
      bodyGroup.add(pelvis)
    }

    // Floor ring and soft shadow disc give the viewer a ground plane.
    const floor = new THREE.Group()
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(h * 0.55, 48),
      new THREE.MeshBasicMaterial({
        color: 0xf7f1e8,
        transparent: true,
        opacity: 0.035,
        depthWrite: false,
      }),
    )
    disc.rotation.x = -Math.PI / 2
    disc.position.y = 0.002
    floor.add(disc)
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(h * 0.34, h * 0.345, 64),
      new THREE.MeshBasicMaterial({
        color: 0xddaa61,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    )
    ring.rotation.x = -Math.PI / 2
    ring.position.y = 0.004
    floor.add(ring)
    scene.add(floor)

    const dynamic = new THREE.Group()
    bodyGroup.add(dynamic)

    const mats: Record<string, THREE.Material> = {
      strong: new THREE.MeshStandardMaterial({
        color: STATUS_COLOR.strong,
        emissive: STATUS_COLOR.strong,
        emissiveIntensity: 0.85,
        roughness: 0.35,
      }),
      weak: new THREE.MeshStandardMaterial({
        color: STATUS_COLOR.weak,
        emissive: STATUS_COLOR.weak,
        emissiveIntensity: 0.75,
        roughness: 0.35,
      }),
      blind: new THREE.MeshStandardMaterial({
        color: STATUS_COLOR.blind,
        emissive: STATUS_COLOR.blind,
        emissiveIntensity: 0.8,
        roughness: 0.35,
      }),
      none: new THREE.MeshStandardMaterial({
        color: 0x777269,
        emissive: 0x000000,
        roughness: 0.6,
      }),
      pinIdle: new THREE.MeshStandardMaterial({
        color: 0xb8b1a4,
        roughness: 0.4,
        metalness: 0.25,
      }),
      pinOn: new THREE.MeshStandardMaterial({
        color: 0xf7f1e8,
        emissive: 0xfff4e0,
        emissiveIntensity: 0.45,
        roughness: 0.3,
      }),
      hit: new THREE.MeshBasicMaterial({ visible: false }),
      ring: new THREE.MeshBasicMaterial({
        color: 0xddaa61,
        transparent: true,
        opacity: 0.8,
        side: THREE.DoubleSide,
        depthWrite: false,
        depthTest: false,
      }),
      focus: new THREE.MeshBasicMaterial({
        color: 0xf7f1e8,
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        depthWrite: false,
        depthTest: false,
      }),
    }

    const raycaster = new THREE.Raycaster()
    const pointer = new THREE.Vector2()
    const cam = { h, targetY, dist }
    let dirty = true
    const markDirty = () => {
      dirty = true
    }
    const state = {
      renderer,
      scene,
      camera,
      controls,
      bodyGroup,
      dynamic,
      floor,
      hits: [] as THREE.Object3D[],
      hoverObj: null as THREE.Object3D | null,
      mats,
      cam,
      rings: [] as THREE.Mesh[],
      focusRing: null as THREE.Mesh | null,
      raycaster,
      pointer,
      markDirty,
      dispose: () => {},
    }
    stateRef.current = state

    const applyView = (name: ViewName, immediate = true) => {
      const angles: Record<ViewName, [number, number]> = {
        front: [0, 1],
        back: [Math.PI, 1],
        side: [Math.PI / 2, 1],
        reset: [0.42, 1],
      }
      const [az, zoom] = angles[name]
      const d = dist * zoom
      const y = name === 'reset' ? targetY + h * 0.1 : targetY + h * 0.02
      const px = Math.sin(az) * d
      const pz = Math.cos(az) * d
      const t = { x: 0, y, z: 0 }
      if (immediate || REDUCED()) {
        camera.position.set(px, y, pz)
        controls.target.set(t.x, t.y, t.z)
        controls.update()
        markDirty()
        return
      }
      controls.enabled = false
      gsap.killTweensOf(camera.position)
      gsap.killTweensOf(controls.target)
      gsap.to(camera.position, {
        x: px,
        y,
        z: pz,
        duration: 0.85,
        ease: 'power3.inOut',
        onUpdate: markDirty,
      })
      gsap.to(controls.target, {
        x: t.x,
        y: t.y,
        z: t.z,
        duration: 0.85,
        ease: 'power3.inOut',
        onUpdate: () => {
          controls.update()
          markDirty()
        },
        onComplete: () => {
          controls.enabled = true
          controls.update()
          markDirty()
        },
      })
    }
    ;(state as unknown as { applyView: (n: ViewName, i?: boolean) => void }).applyView = applyView
    applyView('reset', true)

    const resize = () => {
      const rect = host.getBoundingClientRect()
      const w = Math.max(1, rect.width)
      const hh = Math.max(1, rect.height)
      renderer.setSize(w, hh, false)
      camera.aspect = w / hh
      camera.updateProjectionMatrix()
      markDirty()
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(host)

    const t0 = performance.now()
    let lastDraw = 0
    const onControlChange = () => {
      markDirty()
    }
    controls.addEventListener('change', onControlChange)

    renderer.setAnimationLoop(() => {
      const now = performance.now()
      const moved = controls.update()
      if (moved) dirty = true
      const hasPulse = !REDUCED() && (state.rings.length > 0 || state.focusRing !== null)
      // Render immediately on interaction, and cap idle ring pulse to ~24 fps so
      // software WebGL / headless browsers stay responsive.
      if (!dirty && !(hasPulse && now - lastDraw >= 42)) return
      dirty = false
      lastDraw = now
      const t = (now - t0) / 1000
      state.rings.forEach((r, i) => {
        const s = 1 + 0.16 * Math.sin(t * 2.1 + i * 0.9)
        r.scale.setScalar(s)
        r.quaternion.copy(camera.quaternion)
      })
      if (state.focusRing) {
        const s = 1 + 0.12 * Math.sin(t * 2.6)
        state.focusRing.scale.setScalar(s)
        state.focusRing.quaternion.copy(camera.quaternion)
      }
      const tip = tooltipRef.current
      if (tip && state.hoverObj) {
        const v = new THREE.Vector3()
        state.hoverObj.getWorldPosition(v)
        v.project(camera)
        const rect = host.getBoundingClientRect()
        const x = (v.x * 0.5 + 0.5) * rect.width
        const y = (-v.y * 0.5 + 0.5) * rect.height
        const visible = v.z < 1 && x > -40 && y > -40 && x < rect.width + 40 && y < rect.height + 40
        tip.style.opacity = visible ? '1' : '0'
        tip.style.transform = `translate(${Math.round(x + 14)}px, ${Math.round(y - 12)}px)`
      }
      renderer.render(scene, camera)
    })

    const hitAt = (clientX: number, clientY: number) => {
      const rect = renderer.domElement.getBoundingClientRect()
      const nx = ((clientX - rect.left) / rect.width) * 2 - 1
      const ny = -((clientY - rect.top) / rect.height) * 2 + 1
      pointer.set(nx, ny)
      raycaster.setFromCamera(pointer, camera)
      const hit = raycaster.intersectObjects(state.hits, false)[0]
      return hit?.object ?? null
    }

    const hoverFromObject = (obj: THREE.Object3D | null): HoverState | null => {
      if (!obj) return null
      const data = obj.userData as { kind?: string; name?: string; index?: number }
      if (data.kind === 'sensor' && data.name) return { kind: 'sensor', key: data.name }
      if (data.kind === 'joint' && typeof data.index === 'number')
        return { kind: 'joint', key: data.index }
      return null
    }

    const setHoverState = (next: HoverState | null, obj: THREE.Object3D | null) => {
      state.hoverObj = obj
      const prev = hoverRef.current
      const same =
        (prev === null && next === null) ||
        (prev && next && prev.kind === next.kind && prev.key === next.key)
      if (same) return
      hoverRef.current = next
      setHover(next)
      const out: BodyHover = next
        ? next.kind === 'sensor'
          ? { kind: 'sensor', name: String(next.key) }
          : { kind: 'joint', index: Number(next.key) }
        : null
      cbRef.current.onHover?.(out)
    }

    const onMove = (e: PointerEvent) => {
      const obj = hitAt(e.clientX, e.clientY)
      setHoverState(hoverFromObject(obj), obj)
      renderer.domElement.style.cursor = obj ? 'pointer' : 'grab'
    }

    let downX = 0
    let downY = 0
    const onDown = (e: PointerEvent) => {
      downX = e.clientX
      downY = e.clientY
      gsap.killTweensOf(camera.position)
      gsap.killTweensOf(controls.target)
      controls.enabled = true
    }
    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return
      const obj = hitAt(e.clientX, e.clientY)
      if (!obj) return
      const data = obj.userData as { kind?: string; name?: string; index?: number }
      if (data.kind === 'sensor' && data.name) cbRef.current.onPickSensor?.(data.name)
      if (data.kind === 'joint' && typeof data.index === 'number')
        cbRef.current.onPickJoint?.(data.index)
    }
    const onLeave = () => setHoverState(null, null)

    renderer.domElement.addEventListener('pointermove', onMove)
    renderer.domElement.addEventListener('pointerdown', onDown)
    renderer.domElement.addEventListener('pointerup', onUp)
    renderer.domElement.addEventListener('pointerleave', onLeave)

    state.dispose = () => {
      ro.disconnect()
      controls.removeEventListener('change', onControlChange)
      renderer.setAnimationLoop(null)
      renderer.domElement.removeEventListener('pointermove', onMove)
      renderer.domElement.removeEventListener('pointerdown', onDown)
      renderer.domElement.removeEventListener('pointerup', onUp)
      renderer.domElement.removeEventListener('pointerleave', onLeave)
      controls.dispose()
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh
        if (mesh.geometry) mesh.geometry.dispose()
        const m = mesh.material as THREE.Material | THREE.Material[] | undefined
        if (Array.isArray(m)) m.forEach((x) => x.dispose())
        else m?.dispose()
      })
      renderer.dispose()
      if (renderer.domElement.parentElement === host) host.removeChild(renderer.domElement)
    }

    return () => {
      stateRef.current?.dispose()
      stateRef.current = null
    }
  }, [payload])

  // ---- rebuild skeleton, pins and rings when selection changes ----
  useEffect(() => {
    const st = stateRef.current
    if (!st) return
    disposeGroup(st.dynamic)
    st.hits = []
    st.rings = []
    st.focusRing = null

    const coords = payload.joints.coords
    const parents = payload.joints.parents
    const ignored = new Set(payload.joints.ignored)
    const sensors = payload.candidates[dominant] ?? {}
    const statusByJoint: SupportStatus[] = readings.map((r) =>
      statusOf(r.loss, payload.meta.thresholds),
    )

    // bones
    for (let child = 0; child < parents.length; child++) {
      const parent = parents[child]
      if (parent < 0) continue
      const a = coords[parent]
      const b = coords[child]
      const start = new THREE.Vector3(...a)
      const end = new THREE.Vector3(...b)
      const dir = new THREE.Vector3().subVectors(end, start)
      const len = Math.max(0.005, dir.length())
      const status: SupportStatus = ignored.has(child) ? 'none' : statusByJoint[child]
      const geo = new THREE.CylinderGeometry(0.0095, 0.0095, len, 7)
      const mesh = new THREE.Mesh(geo, st.mats[status])
      mesh.position.copy(start).add(end).multiplyScalar(0.5)
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize())
      st.dynamic.add(mesh)
    }

    // joints
    for (let i = 0; i < coords.length; i++) {
      const p = coords[i]
      const isIgnored = ignored.has(i)
      const status: SupportStatus = isIgnored ? 'none' : statusByJoint[i]
      const r = isIgnored ? 0.009 : i === focusJoint ? 0.024 : 0.015
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(r, 14, 12), st.mats[status])
      sphere.position.set(...p)
      st.dynamic.add(sphere)

      const hit = new THREE.Mesh(new THREE.SphereGeometry(0.034, 8, 6), st.mats.hit)
      hit.position.set(...p)
      hit.userData = { kind: 'joint', index: i }
      st.dynamic.add(hit)
      st.hits.push(hit)
    }

    // sensor pins for the dominant side
    let ringIndex = 0
    for (const [name, cand] of Object.entries(sensors)) {
      const on = selected.has(name)
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(on ? 0.02 : 0.016, 16, 12),
        on ? st.mats.pinOn : st.mats.pinIdle,
      )
      sphere.position.set(...cand.pos)
      sphere.userData = { kind: 'sensor', name }
      st.dynamic.add(sphere)

      const hit = new THREE.Mesh(new THREE.SphereGeometry(0.036, 8, 6), st.mats.hit)
      hit.position.set(...cand.pos)
      hit.userData = { kind: 'sensor', name }
      st.dynamic.add(hit)
      st.hits.push(hit)

      if (on) {
        const ring = new THREE.Mesh(new THREE.RingGeometry(0.026, 0.033, 32), st.mats.ring)
        ring.position.set(...cand.pos)
        ring.renderOrder = 4
        ring.scale.setScalar(1 + 0.06 * (ringIndex % 3))
        st.dynamic.add(ring)
        st.rings.push(ring)
        ringIndex += 1
      }
    }

    if (focusJoint != null) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.032, 0.04, 32), st.mats.focus)
      ring.position.set(...coords[focusJoint])
      ring.renderOrder = 5
      st.dynamic.add(ring)
      st.focusRing = ring
    }
    st.markDirty()
  }, [payload, dominant, selected, readings, focusJoint])

  const fly = (v: ViewName) => {
    setView(v)
    const st = stateRef.current as unknown as
      | { applyView?: (v: ViewName, immediate?: boolean) => void }
      | null
    st?.applyView?.(v, false)
  }

  const hoverObj =
    hover?.kind === 'sensor'
      ? ((): { title: string; body: string; loss: number | null } => {
          const entry = payload.tolerance[dominant]?.[hover.key as string]
          const status = statusOf(entry?.base ?? Number.NaN, thresholds)
          return {
            title: sensorZh(hover.key as string),
            body: `${statusText(status)} · 基准损失 ${fmtLoss(entry?.base)} · 5cm 漂移 ${fmtPct(entry?.r5?.pct ?? null)}`,
            loss: entry?.base ?? null,
          }
        })()
      : hover?.kind === 'joint'
        ? (() => {
            const r = readings[hover.key as number]
            return {
              title: jointZh(r.name),
              body: `${statusText(statusOf(r.loss, thresholds))} · 损失 ${fmtLoss(r.loss)}${
                r.ignored ? ' · 不参与平均' : ''
              }`,
              loss: Number.isFinite(r.loss) ? r.loss : null,
            }
          })()
        : null

  return (
    <div className="relative h-full min-h-[420px] w-full overflow-hidden rounded-lg bg-ink-stage">
      <div className="stage-grid pointer-events-none absolute inset-0 opacity-90" />
      <div ref={hostRef} className="absolute inset-0" aria-label="可旋转的三维人体佩戴视图" />

      {/* readiness */}
      <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2 sm:left-4 sm:top-4">
        <div className="flex items-center gap-3 rounded-full border border-white/12 bg-ink/70 px-4 py-2 backdrop-blur-md">
          <div>
            <div className="flex items-baseline gap-1">
              <span className="font-mono text-[22px] font-medium leading-none text-white">
                {score}
              </span>
              <span className="text-[10px] text-white/45">/100</span>
            </div>
            <div className="mt-0.5 text-[9.5px] tracking-[0.08em] text-white/45">
              全身可信度
            </div>
          </div>
          <span className="h-7 w-px bg-white/12" aria-hidden="true" />
          <div className="text-[11px] leading-tight text-white/70">
            已选 <span className="font-mono text-white">{selected.size}</span> / 18
            <br />
            盲区 <span className="font-mono text-[#f0a495]">{blindCount}</span> 个关节
          </div>
        </div>
      </div>

      {/* camera pills */}
      <div className="absolute right-3 top-[70px] flex flex-wrap justify-end gap-1.5 sm:right-4 sm:top-4">
        {(
          [
            ['front', '正面'],
            ['back', '背面'],
            ['side', '侧面'],
            ['reset', '复位'],
          ] as Array<[ViewName, string]>
        ).map(([v, label]) => (
          <button
            key={v}
            type="button"
            className="glass-pill"
            aria-pressed={view === v}
            onClick={() => fly(v)}
          >
            {v === 'reset' ? <RotateCcw size={12} aria-hidden="true" /> : null}
            {label}
          </button>
        ))}
      </div>

      {/* legend */}
      <div className="pointer-events-none absolute bottom-3 left-4 right-4 flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-full border border-white/10 bg-ink/65 px-3 py-1.5 text-[10.5px] text-white/60 backdrop-blur-md">
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full" style={{ background: STATUS_COLOR.strong }} />
            实测支撑强
          </span>
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full" style={{ background: STATUS_COLOR.weak }} />
            弱覆盖
          </span>
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full" style={{ background: STATUS_COLOR.blind }} />
            盲区
          </span>
          <span className="inline-flex items-center gap-1.5">
            <i className="h-2 w-2 rounded-full border border-white/50 bg-white" />
            已选传感器
          </span>
          {!payload.smpl_mesh ? (
            <span className="text-white/35">· 关节胶囊体回退</span>
          ) : null}
        </div>
        <div className="hidden rounded-full border border-white/10 bg-ink/65 px-3 py-1.5 text-[10.5px] text-white/45 backdrop-blur-md sm:block">
          拖拽旋转 · 滚轮缩放 · 点击点位
        </div>
      </div>

      {/* tooltip */}
      <div
        ref={tooltipRef}
        className="pointer-events-none absolute left-0 top-0 z-10 max-w-[240px] rounded-md border border-white/12 bg-ink/92 px-3 py-2 text-white opacity-0 shadow-lg backdrop-blur-md transition-opacity duration-100"
        style={{ transform: 'translate(-9999px,-9999px)' }}
      >
        {hoverObj ? (
          <>
            <div className="text-[12px] font-semibold">{hoverObj.title}</div>
            <div className="mt-0.5 text-[10.5px] leading-relaxed text-white/60">
              {hoverObj.body}
            </div>
          </>
        ) : null}
      </div>
    </div>
  )
}
