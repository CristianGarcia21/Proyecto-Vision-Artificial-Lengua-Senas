import { useState } from 'react'
import { api } from '../../api/httpClient'
import type { SceneSegmentation, SegmentationComparison } from '../../api/types'

const toDataUrl = (png: string) => `data:image/png;base64,${png}`

/**
 * Laboratorio: sube una imagen y compara lado a lado los métodos de segmentación de la mano
 * (HSV, K-means, semántica...) con su IoU, y la segmentación de la escena (instancias/panóptica).
 */
export function SegmentationLabPage() {
  const [imageUrl, setImageUrl] = useState<string | null>(null)
  const [comparison, setComparison] = useState<SegmentationComparison | null>(null)
  const [scene, setScene] = useState<SceneSegmentation | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleFile(file: File) {
    setImageUrl(URL.createObjectURL(file))
    setLoading(true)
    setError(null)
    try {
      const [cmp, scn] = await Promise.all([api.compareSegmentation(file), api.segmentScene(file)])
      setComparison(cmp)
      setScene(scn)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Error al segmentar')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="lab">
      <div className="toolbar">
        <input
          type="file"
          accept="image/*"
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) void handleFile(file)
          }}
        />
        {loading && <span className="muted">Procesando…</span>}
        {error && <span className="error">{error}</span>}
      </div>

      {imageUrl && (
        <>
          <h3>Mano: comparación de métodos</h3>
          <div className="grid">
            <figure>
              <img src={imageUrl} alt="Original" />
              <figcaption>Original</figcaption>
            </figure>
            {comparison?.masks.map((mask) => (
              <figure key={mask.method}>
                <img src={toDataUrl(mask.png_base64)} alt={mask.method} />
                <figcaption>
                  {mask.method} · IoU vs {comparison.reference}:{' '}
                  {comparison.iou_vs_reference[mask.method]?.toFixed(3)}
                </figcaption>
              </figure>
            ))}
          </div>

          <h3>Escena: {scene?.method}</h3>
          <div className="grid">
            {scene?.segments.map((segment, i) => (
              <figure key={`${segment.label}-${i}`}>
                <img src={toDataUrl(segment.mask.png_base64)} alt={segment.label} />
                <figcaption>
                  {segment.label} ({segment.kind}
                  {segment.instance_id !== null ? ` #${segment.instance_id}` : ''})
                </figcaption>
              </figure>
            ))}
          </div>
        </>
      )}
    </section>
  )
}
