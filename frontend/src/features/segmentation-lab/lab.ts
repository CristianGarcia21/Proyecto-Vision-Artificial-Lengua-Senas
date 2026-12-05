/**
 * Lógica pura del laboratorio de segmentación (#13): filas de la tabla de IoU, colores de la
 * vista panóptica y composición de máscaras sobre la foto.
 */
import type { SceneSegment, SegmentationComparison } from '../../api/types'

export interface ComparisonRow {
  method: string
  iou: number | null
  coverage: number
  isReference: boolean
}

/** Una fila por método, en el orden del backend, para que cada método no cambie de lugar. */
export function comparisonRows(comparison: SegmentationComparison): ComparisonRow[] {
  return comparison.masks.map((mask) => ({
    method: mask.method,
    iou: comparison.iou_vs_reference[mask.method] ?? null,
    coverage: mask.coverage,
    isReference: mask.method === comparison.reference,
  }))
}

/**
 * Paleta categórica validada para daltonismo (skill dataviz, orden fijo). Solo se usa en la
 * vista panóptica, donde cada segmento necesita su propio color; el resto de la app usa el
 * único acento de Deletrea.
 */
export const SEGMENT_PALETTE = [
  '#257de0',
  '#f47230',
  '#00b894',
  '#f2a600',
  '#ee7fac',
  '#008a17',
  '#6a4ce2',
  '#ec4647',
] as const

/** Desde el noveno segmento: un gris neutro, en vez de inventar o repetir colores. */
export const OTHER_COLOR = '#8a8a90'

export interface SegmentStyle {
  color: string
  /** Los segmentos *stuff* (fondo, cielo, pared) llevan trama: el tipo no depende solo del color. */
  hatch: boolean
}

export function segmentStyles(segments: SceneSegment[]): SegmentStyle[] {
  return segments.map((segment, i) => ({
    color: SEGMENT_PALETTE[i] ?? OTHER_COLOR,
    hatch: segment.kind === 'stuff',
  }))
}

export type Rgb = [number, number, number]

export function hexToRgb(hex: string): Rgb {
  const value = Number.parseInt(hex.replace('#', ''), 16)
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255]
}

export interface OverlayLayer {
  /** Píxeles RGBA de la máscara decodificada (blanco = activa). */
  data: Uint8ClampedArray
  rgb: Rgb
  hatch?: boolean
}

export interface OverlayOptions {
  alpha?: number
  /** Índice de la capa resaltada; las demás se atenúan. */
  highlight?: number | null
}

const HATCH_PERIOD = 10
const HATCH_STRIPE = 4
const HATCH_FAINT = 0.35
const DIMMED = 0.2

/**
 * Compone las máscaras en una sola imagen RGBA transparente para superponerla a la foto.
 * Si dos máscaras se cruzan, gana la última.
 */
export function composeOverlay(
  width: number,
  height: number,
  layers: OverlayLayer[],
  { alpha = 0.55, highlight = null }: OverlayOptions = {},
): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(width * height * 4)
  layers.forEach((layer, index) => {
    const base = highlight === null || highlight === index ? alpha : alpha * DIMMED
    const [r, g, b] = layer.rgb
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4
        if (layer.data[i] < 128) continue
        const faint = layer.hatch && (x + y) % HATCH_PERIOD >= HATCH_STRIPE
        out[i] = r
        out[i + 1] = g
        out[i + 2] = b
        out[i + 3] = Math.round(255 * base * (faint ? HATCH_FAINT : 1))
      }
    }
  })
  return out
}
