import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { cx } from '../lib/cx'

type Variant = 'primary' | 'stone' | 'quiet' | 'ink' | 'glass'
type Size = 'sm' | 'md' | 'lg'

const VARIANT: Record<Variant, string> = {
  primary:
    'bg-primary text-white border border-primary hover:bg-[#1f5fc0] hover:border-[#1f5fc0]',
  stone: 'bg-stone text-white border border-stone hover:bg-[#3b3834]',
  quiet:
    'bg-surface text-stone border border-hairline hover:border-stone/35 hover:bg-canvas',
  ink: 'bg-ink text-white border border-ink hover:bg-ink-stage-soft',
  glass: '',
}

const SIZE: Record<Size, string> = {
  sm: 'h-8 px-3 text-[12px] gap-1.5',
  md: 'h-10 px-4 text-[13px] gap-2',
  lg: 'h-11 px-5 text-[13.5px] gap-2',
}

export function Pill({
  variant = 'quiet',
  size = 'md',
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size }) {
  if (variant === 'glass') {
    return (
      <button type="button" className={cx('glass-pill', className)} {...rest}>
        {children}
      </button>
    )
  }
  return (
    <button
      type="button"
      className={cx(
        'inline-flex select-none items-center justify-center whitespace-nowrap rounded-full font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40',
        VARIANT[variant],
        SIZE[size],
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  )
}

export function Card({
  className,
  children,
  as = 'div',
}: {
  className?: string
  children: ReactNode
  as?: 'div' | 'section' | 'aside'
}) {
  const Tag = as
  return (
    <Tag className={cx('rounded-lg border border-hairline bg-surface', className)}>
      {children}
    </Tag>
  )
}

export function Eyebrow({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx('eyebrow', className)}>{children}</div>
}

export function SectionHeading({
  eyebrow,
  title,
  description,
  action,
  className,
}: {
  eyebrow?: string
  title: ReactNode
  description?: ReactNode
  action?: ReactNode
  className?: string
}) {
  return (
    <div className={cx('flex flex-wrap items-end justify-between gap-4', className)}>
      <div className="max-w-[62ch]">
        {eyebrow ? <Eyebrow className="mb-2">{eyebrow}</Eyebrow> : null}
        <h2 className="text-balance text-[26px] leading-[1.18] text-ink md:text-[30px]">{title}</h2>
        {description ? (
          <p className="mt-2 max-w-[58ch] text-[13.5px] leading-relaxed text-ash">{description}</p>
        ) : null}
      </div>
      {action ? <div className="flex flex-wrap items-center gap-2">{action}</div> : null}
    </div>
  )
}

export function StatusDot({
  color,
  size = 8,
  muted = false,
}: {
  color: string
  size?: number
  muted?: boolean
}) {
  return (
    <span
      aria-hidden="true"
      className="inline-block shrink-0 rounded-full"
      style={{
        width: size,
        height: size,
        background: muted ? 'transparent' : color,
        border: muted ? `1.5px solid ${color}` : 'none',
      }}
    />
  )
}

type Tone = 'neutral' | 'emerald' | 'gold' | 'terracotta' | 'forest' | 'blue'

const TONE: Record<Tone, string> = {
  neutral: 'bg-canvas text-stone border-hairline',
  emerald: 'bg-emerald/10 text-[#1d7a34] border-emerald/25',
  gold: 'bg-gold-soft/15 text-[#8a5c12] border-gold-soft/40',
  terracotta: 'bg-terracotta/10 text-[#b52c18] border-terracotta/25',
  forest: 'bg-forest/8 text-forest border-forest/20',
  blue: 'bg-primary/8 text-[#1f5fc0] border-primary/20',
}

export function Badge({
  children,
  tone = 'neutral',
  className,
}: {
  children: ReactNode
  tone?: Tone
  className?: string
}) {
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-none',
        TONE[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

export function KpiCard({
  figure,
  unit,
  title,
  note,
  tone = 'ink',
  onClick,
}: {
  figure: string
  unit?: string
  title: string
  note: string
  tone?: 'ink' | 'forest' | 'gold' | 'blue'
  onClick?: () => void
}) {
  const figureColor =
    tone === 'forest'
      ? 'text-forest'
      : tone === 'gold'
        ? 'text-[#8a5c12]'
        : tone === 'blue'
          ? 'text-[#1f5fc0]'
          : 'text-ink'
  return (
    <button
      type="button"
      onClick={onClick}
      className={cx(
        'group flex h-full flex-col items-start rounded-lg border border-hairline bg-surface p-4 text-left transition-colors sm:p-5',
        onClick ? 'hover:border-stone/30 hover:bg-[#fffdf9]' : 'cursor-default',
      )}
    >
      <div className={cx('font-serif text-[30px] leading-none tracking-tight sm:text-[34px]', figureColor)}>
        {figure}
        {unit ? (
          <span className="ml-1 font-sans text-[13px] font-medium tracking-normal text-ash">
            {unit}
          </span>
        ) : null}
      </div>
      <div className="mt-3 text-[13px] font-semibold text-ink">{title}</div>
      <p className="mt-1 text-[12px] leading-relaxed text-ash">{note}</p>
    </button>
  )
}

export function Divider({ className }: { className?: string }) {
  return <div className={cx('h-px w-full bg-hairline', className)} />
}

export function EmptyState({
  title,
  children,
}: {
  title: string
  children: ReactNode
}) {
  return (
    <div className="mx-auto max-w-[520px] rounded-lg border border-dashed border-stone/25 bg-surface px-8 py-10 text-center">
      <h2 className="text-[24px] text-ink">{title}</h2>
      <div className="mt-3 text-[13.5px] leading-relaxed text-ash">{children}</div>
    </div>
  )
}
