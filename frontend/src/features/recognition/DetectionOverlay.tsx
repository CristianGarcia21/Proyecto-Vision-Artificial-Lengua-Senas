import { useEffect, useRef } from 'react'
import type { FrameAnalysis } from '../../api/types'

interface Props {
  analysis: FrameAnalysis | null
  showMask: boolean
  /** Voltear el dibujo para que coincida con la vista previa en espejo. */
  flip: boolean
}

const MASK_COLOR = 'rgba(35, 70, 255, 0.35)'

/**
 * Dibuja sobre el video las esquinas del marco de cada mano y, opcionalmente, su máscara en azul.
 * El video usa `object-fit: cover`, así que se aplica la misma escala y recorte centrado.
 */
export function DetectionOverlay({ analysis, showMask, flip }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return

    canvas.width = canvas.clientWidth
    canvas.height = canvas.clientHeight
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    if (!analysis) return

    const scale = Math.max(canvas.width / analysis.width, canvas.height / analysis.height)
    const offsetX = (canvas.width - analysis.width * scale) / 2
    const offsetY = (canvas.height - analysis.height * scale) / 2
    let cancelled = false

    for (const hand of analysis.hands) {
      if (showMask && hand.mask) {
        const img = new Image()
        img.onload = () => {
          if (cancelled) return
          // Se tiñe la máscara (blanco sobre negro) con el color de acento en un canvas auxiliar.
          const tint = document.createElement('canvas')
          tint.width = img.width
          tint.height = img.height
          const tctx = tint.getContext('2d')
          if (!tctx) return
          tctx.drawImage(img, 0, 0)
          const pixels = tctx.getImageData(0, 0, tint.width, tint.height)
          for (let i = 0; i < pixels.data.length; i += 4) pixels.data[i + 3] = pixels.data[i]
          tctx.putImageData(pixels, 0, 0)
          tctx.globalCompositeOperation = 'source-in'
          tctx.fillStyle = MASK_COLOR
          tctx.fillRect(0, 0, tint.width, tint.height)
          ctx.drawImage(tint, offsetX, offsetY, analysis.width * scale, analysis.height * scale)
        }
        img.src = `data:image/png;base64,${hand.mask.png_base64}`
      }

      const x1 = offsetX + hand.box.x1 * scale
      const y1 = offsetY + hand.box.y1 * scale
      const x2 = offsetX + hand.box.x2 * scale
      const y2 = offsetY + hand.box.y2 * scale
      const arm = Math.min(x2 - x1, y2 - y1) * 0.15

      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 4
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      ctx.beginPath()
      for (const [cx, cy, dx, dy] of [
        [x1, y1, 1, 1],
        [x2, y1, -1, 1],
        [x1, y2, 1, -1],
        [x2, y2, -1, -1],
      ]) {
        ctx.moveTo(cx + dx * arm, cy)
        ctx.lineTo(cx, cy)
        ctx.lineTo(cx, cy + dy * arm)
      }
      ctx.stroke()
    }

    return () => {
      cancelled = true
    }
  }, [analysis, showMask])

  return <canvas ref={canvasRef} className={flip ? 'overlay overlay--flip' : 'overlay'} aria-hidden="true" />
}
