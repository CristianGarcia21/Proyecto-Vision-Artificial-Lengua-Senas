import { useEffect, useRef } from 'react'
import type { Box } from '../../api/types'
import { composeOverlay, type OverlayLayer } from './lab'

interface Props {
  photoUrl: string
  width: number
  height: number
  layers: OverlayLayer[]
  highlight?: number | null
  /** Caja de la mano que usó el segmentador, en píxeles de la imagen. */
  box?: Box | null
  alt: string
  className?: string
}

/** La foto con las máscaras superpuestas en color (nunca en blanco y negro). */
export function MaskFigure({ photoUrl, width, height, layers, highlight = null, box, alt, className }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const context = canvasRef.current?.getContext('2d')
    if (!context) return
    const pixels = composeOverlay(width, height, layers, { highlight })
    context.putImageData(new ImageData(pixels, width, height), 0, 0)
  }, [width, height, layers, highlight])

  return (
    <div className={`mask-figure ${className ?? ''}`} style={{ aspectRatio: `${width} / ${height}` }}>
      <img src={photoUrl} alt={alt} width={width} height={height} />
      <canvas ref={canvasRef} width={width} height={height} aria-hidden="true" />
      {box && (
        <span
          className="mask-figure__box"
          aria-hidden="true"
          style={{
            left: `${(box.x1 / width) * 100}%`,
            top: `${(box.y1 / height) * 100}%`,
            width: `${((box.x2 - box.x1) / width) * 100}%`,
            height: `${((box.y2 - box.y1) / height) * 100}%`,
          }}
        />
      )}
    </div>
  )
}
