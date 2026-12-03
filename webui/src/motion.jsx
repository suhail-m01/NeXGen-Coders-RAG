import React, { useEffect, useRef } from 'react'

/**
 * The interaction layer, adapted from Jungik Lee's Interaction Library
 * (library.jjangik.kr) and rebuilt for a product UI in plain DOM/CSS so it
 * ships offline with no WebGL dependency:
 *
 *  - StrumText  <- "Strum (Strung Type)": letters lean away from the cursor;
 *    a slow pass tilts them gently, a fast pass strums them and they spring
 *    back with an elastic overshoot.
 *  - Magnify    <- "Magnify (Index Lens)": rows under the cursor swell, the
 *    way the exhibition index swells beneath its lens.
 *  - useScrollBend <- "Bend (Scroll Bend)" + "Skew (Velocity Reel)": panels
 *    tilt with the speed of the scroll and settle flat when it stops.
 *  - CursorGlow <- the light of "Repel (Cursor Wake)": a soft teal-gold wake
 *    that follows the pointer over the midnight background.
 *
 * Everything here is presentation only: no fetch, no state the app logic
 * reads, and every effect stands down under prefers-reduced-motion.
 */

const reducedMotion = () =>
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

/* ------------------------------------------------------------------ Strum */

export function StrumText({ text, className = '' }) {
  const ref = useRef(null)

  useEffect(() => {
    const root = ref.current
    if (!root || reducedMotion()) return undefined
    const letters = Array.from(root.querySelectorAll('.strum-ch'))
    let lastX = null
    let lastT = 0

    const onMove = (event) => {
      const now = performance.now()
      const speed = lastX == null ? 0 : Math.abs(event.clientX - lastX) / Math.max(1, now - lastT)
      lastX = event.clientX
      lastT = now
      const strumming = speed > 1.1 // px per ms: a deliberate flick, not a drift
      for (const el of letters) {
        const rect = el.getBoundingClientRect()
        const centre = rect.left + rect.width / 2
        const dx = event.clientX - centre
        const reach = strumming ? 190 : 130
        const pull = Math.max(0, 1 - Math.abs(dx) / reach)
        if (pull <= 0) {
          el.style.transform = ''
          continue
        }
        const lean = (dx > 0 ? -1 : 1) * pull * (strumming ? 26 : 15)
        const lift = pull * (strumming ? 10 : 6)
        el.style.transitionDuration = strumming ? '90ms' : '260ms'
        el.style.transform = `rotate(${lean.toFixed(1)}deg) translateY(${(-lift).toFixed(1)}px)`
      }
    }
    const onLeave = () => {
      lastX = null
      for (const el of letters) {
        el.style.transitionDuration = '700ms'
        el.style.transform = ''
      }
    }
    root.addEventListener('mousemove', onMove)
    root.addEventListener('mouseleave', onLeave)
    return () => {
      root.removeEventListener('mousemove', onMove)
      root.removeEventListener('mouseleave', onLeave)
    }
  }, [text])

  const words = String(text).split(' ')
  return (
    <span ref={ref} className={`strum ${className}`} aria-label={text}>
      {words.map((word, wi) => (
        <span className="strum-word" aria-hidden="true" key={wi}>
          {Array.from(word).map((ch, ci) => (
            <span className="strum-ch" key={ci}>
              {ch}
            </span>
          ))}
          {wi < words.length - 1 ? ' ' : ''}
        </span>
      ))}
    </span>
  )
}

/* ---------------------------------------------------------------- Magnify */

export function Magnify({ as = 'div', className = '', children, ...rest }) {
  const ref = useRef(null)

  useEffect(() => {
    const root = ref.current
    if (!root || reducedMotion()) return undefined
    const items = () => Array.from(root.children)
    const onMove = (event) => {
      for (const el of items()) {
        const rect = el.getBoundingClientRect()
        const centre = rect.left + rect.width / 2
        const d = Math.abs(event.clientX - centre)
        const swell = Math.exp(-((d / 110) ** 2))
        el.style.transform = `scale(${(1 + swell * 0.16).toFixed(3)}) translateY(${(-swell * 3).toFixed(1)}px)`
        el.style.zIndex = swell > 0.4 ? '2' : ''
      }
    }
    const onLeave = () => {
      for (const el of items()) {
        el.style.transform = ''
        el.style.zIndex = ''
      }
    }
    root.addEventListener('mousemove', onMove)
    root.addEventListener('mouseleave', onLeave)
    return () => {
      root.removeEventListener('mousemove', onMove)
      root.removeEventListener('mouseleave', onLeave)
    }
  }, [])

  return React.createElement(as, { ref, className: `magnify ${className}`, ...rest }, children)
}

/* ------------------------------------------------------------ Scroll bend */

export function useScrollBend() {
  useEffect(() => {
    if (reducedMotion()) return undefined
    let lastY = window.scrollY
    let target = 0
    let current = 0
    let raf = 0

    const onScroll = () => {
      const dy = window.scrollY - lastY
      lastY = window.scrollY
      // Velocity in px per event, clamped: a flick bends, a drift barely does.
      target = Math.max(-1, Math.min(1, dy / 55))
    }
    const tick = () => {
      target *= 0.88 // the scroll "stops", so the bend relaxes to flat
      current += (target - current) * 0.14
      const bend = (current * 2.1).toFixed(3)
      const skew = (current * 0.7).toFixed(3)
      document.documentElement.style.setProperty('--bend', bend)
      document.documentElement.style.setProperty('--bend-skew', skew)
      raf = requestAnimationFrame(tick)
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    raf = requestAnimationFrame(tick)
    return () => {
      window.removeEventListener('scroll', onScroll)
      cancelAnimationFrame(raf)
      document.documentElement.style.setProperty('--bend', '0')
      document.documentElement.style.setProperty('--bend-skew', '0')
    }
  }, [])
}

/* ------------------------------------------------- Dive (Depth Scroll) ---
   Scrolling walks you through the room: panels nearer the centre of the
   viewport sit forward, panels at the edges recede a touch. One rAF loop
   writes a --depth scale per .card; CSS does the rest. */
export function useDepthScroll() {
  useEffect(() => {
    if (reducedMotion()) return undefined
    let raf = 0
    const tick = () => {
      const centre = window.innerHeight / 2
      const cards = document.querySelectorAll('.card, header.top, .evidence-item')
      cards.forEach((el) => {
        const rect = el.getBoundingClientRect()
        if (rect.bottom < -80 || rect.top > window.innerHeight + 80) return
        const elCentre = rect.top + rect.height / 2
        const d = Math.min(1, Math.abs(elCentre - centre) / (window.innerHeight * 0.72))
        const scale = 1 - d * 0.022
        const fade = 1 - d * 0.16
        el.style.setProperty('--depth-scale', scale.toFixed(4))
        el.style.opacity = fade.toFixed(3)
      })
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])
}

/* ------------------------------------------- Drag (Infinite 2D Grid) -----
   The photo wall with no edges: drag and the field pans forever, wrapping
   on its tile so it never runs out. Rendered as a CSS dot lattice whose
   background-position the pointer drags; the wrap is the modulo. */
export function DragGrid({ className = '' }) {
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el || reducedMotion()) return undefined
    const TILE = 46
    let x = 0
    let y = 0
    let dragging = false
    let lastX = 0
    let lastY = 0
    let vx = 0
    let vy = 0
    let raf = 0
    const paint = () => {
      el.style.backgroundPosition = `${x.toFixed(0)}px ${y.toFixed(0)}px`
    }
    const glide = () => {
      if (!dragging && (Math.abs(vx) > 0.05 || Math.abs(vy) > 0.05)) {
        x = (((x + vx) % TILE) + TILE) % TILE
        y = (((y + vy) % TILE) + TILE) % TILE
        vx *= 0.94
        vy *= 0.94
        paint()
      }
      raf = requestAnimationFrame(glide)
    }
    const down = (e) => {
      dragging = true
      lastX = e.clientX
      lastY = e.clientY
      vx = 0
      vy = 0
      el.setPointerCapture(e.pointerId)
    }
    const move = (e) => {
      if (!dragging) return
      vx = e.clientX - lastX
      vy = e.clientY - lastY
      lastX = e.clientX
      lastY = e.clientY
      x = (((x + vx) % TILE) + TILE) % TILE
      y = (((y + vy) % TILE) + TILE) % TILE
      paint()
    }
    const up = () => {
      dragging = false
    }
    el.addEventListener('pointerdown', down)
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerup', up)
    el.addEventListener('pointercancel', up)
    raf = requestAnimationFrame(glide)
    return () => {
      el.removeEventListener('pointerdown', down)
      el.removeEventListener('pointermove', move)
      el.removeEventListener('pointerup', up)
      el.removeEventListener('pointercancel', up)
      cancelAnimationFrame(raf)
    }
  }, [])

  return <div ref={ref} className={`drag-grid ${className}`} aria-hidden="true" />
}
export function CursorGlow() {
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el || reducedMotion()) return undefined
    if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) return undefined
    let x = window.innerWidth / 2
    let y = window.innerHeight / 3
    let tx = x
    let ty = y
    let raf = 0
    const onMove = (event) => {
      tx = event.clientX
      ty = event.clientY
    }
    const tick = () => {
      x += (tx - x) * 0.08 // a wake trails; it does not teleport
      y += (ty - y) * 0.08
      el.style.transform = `translate(${(x - 260).toFixed(0)}px, ${(y - 260).toFixed(0)}px)`
      raf = requestAnimationFrame(tick)
    }
    window.addEventListener('mousemove', onMove, { passive: true })
    raf = requestAnimationFrame(tick)
    return () => {
      window.removeEventListener('mousemove', onMove)
      cancelAnimationFrame(raf)
    }
  }, [])

  return <div ref={ref} className="cursor-glow" aria-hidden="true" />
}
