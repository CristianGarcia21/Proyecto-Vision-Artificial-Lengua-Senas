import { describe, expect, it } from 'vitest'
import type { SceneSegment, SegmentationComparison } from '../../api/types'
import {
  OTHER_COLOR,
  SEGMENT_PALETTE,
  comparisonRows,
  composeOverlay,
  hexToRgb,
  segmentStyles,
} from './lab'

const mask = (method: string, coverage: number) => ({ method, coverage, png_base64: '' })

describe('comparisonRows', () => {
  const comparison: SegmentationComparison = {
    box: null,
    reference: 'sam',
    masks: [mask('hsv', 0.12), mask('sam', 0.1), mask('kmeans', 0.2)],
    iou_vs_reference: { hsv: 0.61, sam: 1, kmeans: 0.33 },
  }

  it('conserva el orden del backend y marca la referencia', () => {
    const rows = comparisonRows(comparison)
    expect(rows.map((r) => r.method)).toEqual(['hsv', 'sam', 'kmeans'])
    expect(rows.map((r) => r.isReference)).toEqual([false, true, false])
  })

  it('toma el IoU y la cobertura de cada método', () => {
    const [hsv] = comparisonRows(comparison)
    expect(hsv.iou).toBe(0.61)
    expect(hsv.coverage).toBe(0.12)
  })

  it('deja el IoU en null si el backend no lo envió', () => {
    const rows = comparisonRows({ ...comparison, iou_vs_reference: {} })
    expect(rows[0].iou).toBeNull()
  })
})

describe('segmentStyles', () => {
  const segment = (kind: 'thing' | 'stuff', label = 'x'): SceneSegment => ({
    label,
    kind,
    instance_id: null,
    score: null,
    mask: mask('fake', 0.5),
  })

  it('asigna los colores de la paleta en orden fijo', () => {
    const styles = segmentStyles([segment('thing'), segment('stuff'), segment('thing')])
    expect(styles.map((s) => s.color)).toEqual(SEGMENT_PALETTE.slice(0, 3))
  })

  it('marca los segmentos stuff con trama y los thing sin ella', () => {
    const styles = segmentStyles([segment('thing'), segment('stuff')])
    expect(styles.map((s) => s.hatch)).toEqual([false, true])
  })

  it('no repite colores: desde el noveno segmento usa el gris de "otros"', () => {
    const styles = segmentStyles(Array.from({ length: 10 }, () => segment('thing')))
    expect(new Set(styles.slice(0, 8).map((s) => s.color)).size).toBe(8)
    expect(styles[8].color).toBe(OTHER_COLOR)
    expect(styles[9].color).toBe(OTHER_COLOR)
  })
})

describe('hexToRgb', () => {
  it('convierte un color hexadecimal a RGB', () => {
    expect(hexToRgb('#2346ff')).toEqual([0x23, 0x46, 0xff])
  })
})

/** Máscara RGBA como la decodifica el navegador: blanco donde está activa. */
function maskPixels(active: boolean[]): Uint8ClampedArray {
  const data = new Uint8ClampedArray(active.length * 4)
  active.forEach((on, i) => {
    const v = on ? 255 : 0
    data.set([v, v, v, 255], i * 4)
  })
  return data
}

const pixel = (data: Uint8ClampedArray, i: number) => Array.from(data.slice(i * 4, i * 4 + 4))

describe('composeOverlay', () => {
  const red: [number, number, number] = [255, 0, 0]
  const blue: [number, number, number] = [0, 0, 255]

  it('pinta el color con la opacidad dada donde la máscara está activa', () => {
    const out = composeOverlay(2, 1, [{ data: maskPixels([true, false]), rgb: red }], {
      alpha: 0.5,
    })
    expect(pixel(out, 0)).toEqual([255, 0, 0, 128])
    expect(pixel(out, 1)).toEqual([0, 0, 0, 0])
  })

  it('con trama, alterna franjas diagonales opacas y tenues', () => {
    const width = 10
    const out = composeOverlay(
      width,
      1,
      [{ data: maskPixels(Array(width).fill(true)), rgb: red, hatch: true }],
      { alpha: 0.5 },
    )
    const alphas = Array.from({ length: width }, (_, i) => out[i * 4 + 3])
    expect(new Set(alphas).size).toBe(2)
    expect(Math.max(...alphas)).toBe(128)
    expect(Math.min(...alphas)).toBeGreaterThan(0)
  })

  it('al resaltar una capa, atenúa las demás', () => {
    const layers = [
      { data: maskPixels([true, false]), rgb: red },
      { data: maskPixels([false, true]), rgb: blue },
    ]
    const out = composeOverlay(2, 1, layers, { alpha: 0.5, highlight: 1 })
    expect(out[3]).toBeLessThan(128)
    expect(pixel(out, 1)).toEqual([0, 0, 255, 128])
  })

  it('si dos capas se cruzan, gana la última', () => {
    const layers = [
      { data: maskPixels([true]), rgb: red },
      { data: maskPixels([true]), rgb: blue },
    ]
    expect(pixel(composeOverlay(1, 1, layers, { alpha: 1 }), 0)).toEqual([0, 0, 255, 255])
  })
})
