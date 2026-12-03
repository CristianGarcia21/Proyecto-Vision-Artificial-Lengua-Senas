import { useEffect, useRef } from 'react'
import type { FrameAnalysis } from '../../api/types'

interface Props {
  analysis: FrameAnalysis | null
  showMasks: boolean
}

/** Dibuja sobre el video las cajas de las manos, la letra reconocida y (opcional) la máscara. */
export function DetectionOverlay({ analysis, showMasks }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return

    canvas.width = canvas.clientWidth
    canvas.height = canvas.clientHeight
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    if (!analysis) return

    const sx = canvas.width / analysis.width
    const sy = canvas.height / analysis.height

    for (const hand of analysis.hands) {
      if (showMasks && hand.mask) {
        const img = new Image()
        img.onload = () => {
          ctx.globalAlpha = 0.35
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
          ctx.globalAlpha = 1
        }
        img.src = `data:image/png;base64,${hand.mask.png_base64}`
      }

      const { x1, y1, x2, y2 } = hand.box
      ctx.strokeStyle = '#22c55e'
      ctx.lineWidth = 3
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)

      if (hand.prediction) {
        const label = `${hand.prediction.letter} ${(hand.prediction.confidence * 100).toFixed(0)}%`
        ctx.font = 'bold 20px system-ui'
        const textWidth = ctx.measureText(label).width
        ctx.fillStyle = '#22c55e'
        ctx.fillRect(x1 * sx, y1 * sy - 28, textWidth + 12, 28)
        ctx.fillStyle = '#052e16'
        ctx.fillText(label, x1 * sx + 6, y1 * sy - 8)
      }
    }
  }, [analysis, showMasks])

  return <canvas ref={canvasRef} className="overlay" />
}
