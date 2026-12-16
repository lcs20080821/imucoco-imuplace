import { useEffect, useRef } from 'react'
import { X } from 'lucide-react'

export interface GlossaryEntry {
  id: string
  term: string
  en: string
  plain: string
  read: string
}

export const GLOSSARY: GlossaryEntry[] = [
  {
    id: 'transfer-loss',
    term: '转移损失',
    en: 'Transfer Loss',
    plain:
      '模型从这颗传感器推断全身姿态时，平均还剩多少误差。数字越低越准；它来自官方 24×6890 的静态误差图，不是逐帧抖动。',
    read: '0.02 接近理想密集覆盖，0.22 约等于几乎没有支撑。本页把它换算成 0–100 的全身可信度评分。',
  },
  {
    id: 'coverage-score',
    term: '全身可信度评分',
    en: 'Coverage Score',
    plain:
      '把当前搭配下 17 个考核关节的平均转移损失，线性映射成 0–100 分：0.02 → 100，0.22 → 0。',
    read: '80 分以上表示主干被实测支撑得较扎实；60 分上下是“能用但仍有盲区”；40 分以下说明模型主要在猜。',
  },
  {
    id: 'joints-17-7',
    term: '评估 17 关节 vs 忽略 7 关节',
    en: 'Evaluated vs Ignored Joints',
    plain:
      '论文只把 17 个主干与大关节纳入平均：髋、膝、踝、脊柱、颈、头、锁骨、肩、肘。骨盆根节点、双手腕、双手、双脚共 7 个不参与平均。',
    read: '根节点代表整体平移，末端容易被遮挡和标注噪声污染；忽略它们能让“姿态误差”更专注于身体结构本身。',
  },
  {
    id: 'd1-drift',
    term: 'D1 · 2cm / 5cm 漂移容差',
    en: 'Drift Tolerance',
    plain:
      '穿戴时衣服滑动、贴片歪了 2 厘米或 5 厘米，受影响的关节误差最多会上升百分之多少。',
    read: '数字越小越抗漂移。a2_torso 在 5cm 漂移下仅 +0.44%，a1_lower 则高达 +49.76%——同样是“一颗”，稳不稳差别巨大。',
  },
  {
    id: 'd2-marginal',
    term: 'D2 · 边际收益曲线',
    en: 'Marginal Gain',
    plain:
      '从第 k−1 颗增加到第 k 颗传感器，平均转移损失还能再降多少。曲线越往后越平，说明加钱买到的精度越来越少。',
    read: 'k=1→3 下降最快；k=3 之后每个新传感器只省 0.002–0.003，3 颗就是性价比甜蜜点。',
  },
  {
    id: 'gae',
    term: 'GAE 全局角度误差',
    en: 'Global Angular Error',
    plain:
      '预测骨架与光学真值骨架之间，每个考核关节旋转角的平均误差，单位是度。',
    read: '深蹲里 38.3° 意味着腕表把下半身猜偏了近 40°；28.9° 则是 imuplace 三颗传感器的结果。角度比“看起来很怪”更客观。',
  },
  {
    id: 'optitrack',
    term: 'OptiTrack 光学真值',
    en: 'Ground Truth',
    plain:
      '实验室光学动捕系统记录的真实骨架。回放里始终以灰色虚线叠加在每条彩色预测后面。',
    read: '彩色骨架离灰线越远，误差越大。四路并排时，请先找灰线，再看每种传感器的贴合程度。',
  },
  {
    id: 'edge',
    term: '边缘推理 FPS / 显存',
    en: 'Edge Inference',
    plain:
      '把一段 60 帧 IMU 序列送进模型得到姿态所需的速度与显存占用。',
    read: 'RTX 4090 约 1,495 FPS、10.5 MB 显存，远快于 30/60 FPS 的实时要求；CPU 也有约 500–700 FPS。',
  },
  {
    id: 'dominant-hand',
    term: '主导手',
    en: 'Dominant Hand',
    plain:
      '受试者的惯用手。它决定腕表放在哪一侧，也决定 18 个候选点位镜像到身体的哪一边。',
    read: '左右手的数据分别计算，切换后点位、损失和推荐都会同步变化。',
  },
  {
    id: 'static-support',
    term: '静态部位支撑度',
    en: 'Static Support',
    plain:
      '颜色表示“这个关节在静息姿态的误差图里被这颗传感器支撑得多好”，用于选位比较。',
    read: '它不是某一帧的实时置信度，也不代表运动中的瞬时抖动；真实逐帧效果请看第三个“动作证据”页。',
  },
]

export function GlossaryDrawer({
  open,
  term,
  onClose,
}: {
  open: boolean
  term: string | null
  onClose: () => void
}) {
  const closeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    closeRef.current?.focus()
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
    }
  }, [open, onClose])

  useEffect(() => {
    if (!open || !term) return
    const el = document.getElementById(`glossary-${term}`)
    if (el) el.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }, [open, term])

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50">
      <button
        type="button"
        aria-label="关闭指标科普"
        className="absolute inset-0 h-full w-full cursor-default bg-ink/35"
        onClick={onClose}
        tabIndex={-1}
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="glossary-title"
        className="absolute right-0 top-0 flex h-full w-[min(480px,94vw)] flex-col bg-surface shadow-[-24px_0_60px_rgba(25,25,28,0.18)]"
      >
        <div className="flex items-start justify-between gap-4 border-b border-hairline px-6 py-5">
          <div>
            <div className="eyebrow">GLOSSARY</div>
            <h2 id="glossary-title" className="mt-1 text-[24px] text-ink">
              指标科普
            </h2>
            <p className="mt-1 text-[12px] text-ash">每个数字先给结论，再给读法。</p>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="关闭"
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-hairline text-stone transition-colors hover:bg-canvas"
          >
            <X size={17} aria-hidden="true" />
          </button>
        </div>
        <div className="scroll-thin flex-1 overflow-y-auto px-6 py-4">
          {GLOSSARY.map((g) => (
            <section
              key={g.id}
              id={`glossary-${g.id}`}
              className="scroll-mt-6 border-b border-hairline py-4 last:border-0"
            >
              <div className="flex flex-wrap items-baseline gap-x-2">
                <h3 className="text-[15px] font-semibold text-ink">{g.term}</h3>
                <span className="font-mono text-[10.5px] text-mute">{g.en}</span>
              </div>
              <p className="mt-1.5 text-[13px] leading-relaxed text-stone">{g.plain}</p>
              <p className="mt-1.5 rounded-md bg-canvas px-3 py-2 text-[12px] leading-relaxed text-stone">
                <span className="font-medium text-ink">怎么读 · </span>
                {g.read}
              </p>
            </section>
          ))}
        </div>
        <div className="border-t border-hairline px-6 py-4 text-[11.5px] leading-relaxed text-ash">
          数据来自官方 IMUCoCo 转移损失图、Phase 1 真实 GAE 评估与 Phase 3 光学动捕回放。
          完整原始表在第三页底部展开。
        </div>
      </div>
    </div>
  )
}
