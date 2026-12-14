// Selected unchanged AutoClip Segmented and Btn implementations; MIT, pinned45eea05.
import React,{useCallback,useEffect,useLayoutEffect,useRef,useState} from 'react'

export interface SegmentedOption<T extends string> { value: T; label: React.ReactNode; disabled?: boolean }

export function Segmented<T extends string>({
  value, onChange, options, size, ariaLabel, className, disabled,
}: { value: T; onChange: (v: T) => void; options: SegmentedOption<T>[]; size?: 'sm'; ariaLabel?: string; className?: string; disabled?: boolean }) {
  const groupRef = useRef<HTMLDivElement>(null)
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({})
  const [thumb, setThumb] = useState<{ left: number; top: number; width: number; height: number; animate: boolean } | null>(null)
  const hasMeasuredRef = useRef(false)

  const measure = useCallback(() => {
    const btn = btnRefs.current[value]
    if (!btn || btn.offsetWidth <= 0 || btn.offsetHeight <= 0) {
      setThumb(null)
      return
    }
    const next = {
      left: btn.offsetLeft,
      top: btn.offsetTop,
      width: btn.offsetWidth,
      height: btn.offsetHeight,
      animate: hasMeasuredRef.current,
    }
    hasMeasuredRef.current = true
    setThumb((prev) =>
      prev && prev.left === next.left && prev.top === next.top && prev.width === next.width && prev.height === next.height && prev.animate === next.animate
        ? prev
        : next,
    )
  }, [value])

  useLayoutEffect(() => {
    measure()
  }, [measure, options, size])

  useEffect(() => {
    const el = groupRef.current
    if (!el || typeof window === 'undefined') return
    const onResize = () => measure()
    window.addEventListener('resize', onResize)
    let ro: ResizeObserver | undefined
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(onResize)
      ro.observe(el)
    }
    return () => {
      window.removeEventListener('resize', onResize)
      ro?.disconnect()
    }
  }, [measure])

  const cls = ['ac-seg']
  if (size === 'sm') cls.push('ac-seg--sm')
  if (thumb) cls.push('ac-seg--measured')
  if (className) cls.push(className)

  return (
    <div ref={groupRef} className={cls.join(' ')} role="group" aria-label={ariaLabel}>
      {thumb && (
        <span
          className={`ac-seg-thumb${thumb.animate ? ' ac-seg-thumb--animated' : ''}`}
          aria-hidden="true"
          style={{
            width: thumb.width,
            height: thumb.height,
            transform: `translate3d(${thumb.left}px, ${thumb.top}px, 0)`,
          }}
        />
      )}
      {options.map((o) => (
        <button
          key={o.value}
          ref={(node) => { btnRefs.current[o.value] = node }}
          type="button"
          disabled={disabled || o.disabled}
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/* ---------- Button ---------- */
type BtnVariant = 'default' | 'cta' | 'text' | 'danger'
export const Btn: React.FC<
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: BtnVariant; size?: 'sm'; loading?: boolean }
> = ({ variant = 'default', size, loading, className = '', children, disabled, ...rest }) => {
  const cls = ['ac-btn']
  if (variant === 'cta') cls.push('ac-btn--cta')
  if (variant === 'text') cls.push('ac-btn--text')
  if (variant === 'danger') cls.push('ac-btn--text', 'ac-btn--danger')
  if (size === 'sm') cls.push('ac-btn--sm')
  if (loading) cls.push('ac-btn--loading')
  if (className) cls.push(className)
  return (
    <button type="button" className={cls.join(' ')} disabled={disabled || loading} aria-busy={loading || undefined} {...rest}>
      <span className="ac-btn-label">{children}</span>
      {loading && (
        <span className="ac-btn-spinner" aria-hidden="true">
          <span className="spin" />
        </span>
      )}
    </button>
  )
}

