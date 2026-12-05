import { useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent } from 'react'
import { api } from '../../api/httpClient'
import type { SceneSegmentation, SegmentationComparison } from '../../api/types'
import { comparisonRows, hexToRgb, segmentStyles, type OverlayLayer } from './lab'
import { decodeMask, type DecodedMask } from './decodeMask'
import { MaskFigure } from './MaskFigure'

const ACCENT = hexToRgb('#2346ff')

const number = (value: number, digits: number) =>
  value.toLocaleString('es-CO', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const percent = (value: number) => `${number(value * 100, 1)} %`

const KIND_LABEL = { thing: 'Objeto · thing', stuff: 'Región · stuff' } as const

interface Props {
  onBack: () => void
}

/**
 * Laboratorio (#13): sube una foto y compara los métodos de segmentación de la mano (IoU y
 * cobertura contra una referencia elegida) y la segmentación panóptica de la escena.
 */
export function SegmentationLabPage({ onBack }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [photoUrl, setPhotoUrl] = useState<string | null>(null)
  const [reference, setReference] = useState<string | null>(null)
  const [comparison, setComparison] = useState<SegmentationComparison | null>(null)
  const [scene, setScene] = useState<SceneSegmentation | null>(null)
  const [handMasks, setHandMasks] = useState<Record<string, DecodedMask>>({})
  const [sceneMasks, setSceneMasks] = useState<DecodedMask[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [hovered, setHovered] = useState<number | null>(null)
  const [pinned, setPinned] = useState<number | null>(null)
  const [dragging, setDragging] = useState(false)
  const request = useRef(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const openPicker = () => inputRef.current?.click()

  useEffect(() => () => {
    if (photoUrl) URL.revokeObjectURL(photoUrl)
  }, [photoUrl])

  async function analyze(image: File, ref: string | null, withScene: boolean) {
    const id = ++request.current
    setLoading(true)
    setError(null)
    try {
      const [cmp, scn] = await Promise.all([
        api.compareSegmentation(image, ref ?? undefined),
        withScene ? api.segmentScene(image) : Promise.resolve(null),
      ])
      const [hand, sceneDecoded] = await Promise.all([
        Promise.all(cmp.masks.map((m) => decodeMask(m.png_base64))),
        scn ? Promise.all(scn.segments.map((s) => decodeMask(s.mask.png_base64))) : null,
      ])
      if (id !== request.current) return // llegó una respuesta más nueva
      setComparison(cmp)
      setHandMasks(Object.fromEntries(cmp.masks.map((m, i) => [m.method, hand[i]])))
      if (scn && sceneDecoded) {
        setScene(scn)
        setSceneMasks(sceneDecoded)
        setHovered(null)
        setPinned(null)
      }
    } catch (err) {
      if (id === request.current) {
        setError(err instanceof Error ? err.message : 'No se pudo segmentar la foto')
      }
    } finally {
      if (id === request.current) setLoading(false)
    }
  }

  function chooseFile(next: File | undefined) {
    if (!next || !next.type.startsWith('image/')) {
      if (next) setError('Ese archivo no es una imagen')
      return
    }
    setFile(next)
    setPhotoUrl(URL.createObjectURL(next))
    setReference(null)
    setComparison(null)
    setScene(null)
    void analyze(next, null, true)
  }

  function chooseReference(method: string) {
    if (!file || method === (reference ?? comparison?.reference)) return
    setReference(method)
    void analyze(file, method, false)
  }

  function onDrop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    chooseFile(event.dataTransfer.files[0])
  }

  const rows = useMemo(() => (comparison ? comparisonRows(comparison) : []), [comparison])
  const styles = useMemo(() => segmentStyles(scene?.segments ?? []), [scene])

  const handLayers = useMemo(() => {
    const layers: Record<string, OverlayLayer[]> = {}
    for (const [method, mask] of Object.entries(handMasks)) {
      layers[method] = [{ data: mask.data, rgb: ACCENT }]
    }
    return layers
  }, [handMasks])

  const sceneLayers = useMemo<OverlayLayer[]>(
    () =>
      sceneMasks.map((mask, i) => ({
        data: mask.data,
        rgb: hexToRgb(styles[i]?.color ?? '#8a8a90'),
        hatch: styles[i]?.hatch,
      })),
    [sceneMasks, styles],
  )

  const firstMask = Object.values(handMasks)[0] ?? sceneMasks[0]
  const highlight = pinned ?? hovered
  const currentReference = comparison?.reference

  return (
    <div className="lab">
      <header className="topbar">
        <h1 className="brand">
          Laboratorio <span className="brand__sub">de segmentación</span>
        </h1>
        <div className="topbar__actions">
          {photoUrl && (
            <button type="button" className="pill" onClick={openPicker}>
              Cambiar foto
            </button>
          )}
          <button type="button" className="pill" onClick={onBack}>
            Volver a Deletrea
          </button>
        </div>
      </header>

      <input
        ref={inputRef}
        className="visually-hidden"
        tabIndex={-1}
        aria-hidden="true"
        type="file"
        accept="image/*"
        onChange={(e) => {
          chooseFile(e.target.files?.[0])
          e.target.value = ''
        }}
      />

      <main className="lab__main" aria-busy={loading}>
        <p className="lab__status" role="status">
          {loading ? 'Segmentando…' : ''}
        </p>
        {error && (
          <p className="lab__error" role="alert">
            No se pudo segmentar la foto ({error}). Revisa que el backend esté corriendo y
            vuelve a intentarlo.
          </p>
        )}

        {!photoUrl && (
          <div
            className="lab-drop"
            data-dragging={dragging}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <span className="lab-drop__title">Sube una foto de una mano</span>
            <span className="lab-drop__hint">
              Arrástrala aquí o elige un archivo. La mano se segmenta con cada método activo
              del backend y la escena completa con el segmentador panóptico.
            </span>
            <button type="button" className="pill pill--primary" onClick={openPicker}>
              Elegir foto
            </button>
          </div>
        )}

        {photoUrl && comparison && firstMask && (
          <section className="lab-section" aria-labelledby="lab-hand" data-stale={loading}>
            <div className="lab-section__head">
              <div>
                <h2 id="lab-hand">Mano</h2>
                <p className="lab-section__sub">
                  Segmentación semántica: cada método marca los píxeles de la mano.
                </p>
              </div>
              {rows.length > 1 && (
                <div className="lab-reference">
                  <span className="lab-reference__label" id="lab-ref-label">
                    Comparar contra
                  </span>
                  <div className="segmented" role="group" aria-labelledby="lab-ref-label">
                    {rows.map((row) => (
                      <button
                        key={row.method}
                        type="button"
                        aria-pressed={row.method === currentReference}
                        onClick={() => chooseReference(row.method)}
                      >
                        {row.method}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="lab-figures">
              <figure>
                <div className="mask-figure" style={{ aspectRatio: `${firstMask.width} / ${firstMask.height}` }}>
                  <img src={photoUrl} alt="Foto original" width={firstMask.width} height={firstMask.height} />
                </div>
                <figcaption>
                  <span className="lab-figures__name">Original</span>
                </figcaption>
              </figure>
              {rows.map((row) => {
                const mask = handMasks[row.method]
                if (!mask) return null
                return (
                  <figure key={row.method}>
                    <MaskFigure
                      photoUrl={photoUrl}
                      width={mask.width}
                      height={mask.height}
                      layers={handLayers[row.method]}
                      box={comparison.box}
                      alt={`Máscara de ${row.method} sobre la foto`}
                    />
                    <figcaption>
                      <span className="lab-figures__name">{row.method}</span>
                      <span className="lab-figures__value">
                        {row.isReference ? 'Referencia' : row.iou !== null ? `IoU ${number(row.iou, 3)}` : '—'}
                      </span>
                    </figcaption>
                  </figure>
                )
              })}
            </div>

            <table className="lab-table">
              <caption>
                IoU = intersección ÷ unión con la máscara de <strong>{currentReference}</strong>.
                1 es idéntica y 0 no se toca. Cobertura = parte de la foto marcada como mano.
              </caption>
              <thead>
                <tr>
                  <th scope="col">Método</th>
                  <th scope="col">IoU contra {currentReference}</th>
                  <th scope="col" className="lab-table__num">
                    Cobertura
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.method} data-reference={row.isReference}>
                    <th scope="row">{row.method}</th>
                    <td>
                      {row.isReference ? (
                        <span className="lab-table__ref">Referencia</span>
                      ) : row.iou === null ? (
                        '—'
                      ) : (
                        <span className="lab-bar">
                          <span className="lab-bar__track" aria-hidden="true">
                            <span className="lab-bar__fill" style={{ transform: `scaleX(${row.iou})` }} />
                          </span>
                          <span className="lab-bar__value">{number(row.iou, 3)}</span>
                        </span>
                      )}
                    </td>
                    <td className="lab-table__num">{percent(row.coverage)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {rows.length === 1 && (
              <p className="lab-note">
                Solo hay un método activo. Para comparar, arranca el backend con varios, por
                ejemplo <code translate="no">LSC_HAND_SEGMENTERS=["hsv","fake"]</code>.
              </p>
            )}
          </section>
        )}

        {photoUrl && scene && sceneMasks[0] && (
          <section className="lab-section" aria-labelledby="lab-scene">
            <div className="lab-section__head">
              <div>
                <h2 id="lab-scene">Escena</h2>
                <p className="lab-section__sub">
                  Segmentación panóptica con <strong>{scene.method}</strong>: cada objeto
                  (instancia) y cada región de fondo con su color.
                </p>
              </div>
            </div>

            <div className="lab-scene">
              <MaskFigure
                className="lab-scene__figure"
                photoUrl={photoUrl}
                width={sceneMasks[0].width}
                height={sceneMasks[0].height}
                layers={sceneLayers}
                highlight={highlight}
                alt="Segmentos de la escena sobre la foto"
              />

              <div className="lab-legend">
                <ul aria-label="Segmentos" onMouseLeave={() => setHovered(null)}>
                  {scene.segments.map((segment, i) => (
                    <li key={`${segment.label}-${i}`}>
                      <button
                        type="button"
                        aria-pressed={pinned === i}
                        data-dimmed={highlight !== null && highlight !== i}
                        onMouseEnter={() => setHovered(i)}
                        onFocus={() => setHovered(i)}
                        onBlur={() => setHovered(null)}
                        onClick={() => setPinned(pinned === i ? null : i)}
                      >
                        <span
                          className="lab-legend__swatch"
                          data-hatch={styles[i]?.hatch}
                          style={{ '--swatch': styles[i]?.color } as CSSProperties}
                          aria-hidden="true"
                        />
                        <span className="lab-legend__label">
                          {segment.label}
                          {segment.instance_id !== null && ` #${segment.instance_id}`}
                        </span>
                        <span className="lab-legend__kind">{KIND_LABEL[segment.kind]}</span>
                        <span className="lab-legend__num">{percent(segment.mask.coverage)}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="lab-legend__hint">
                  Pasa el cursor por un segmento para resaltarlo; tócalo para fijarlo. Las
                  regiones (stuff) llevan trama diagonal.
                </p>
              </div>
            </div>
          </section>
        )}
      </main>
    </div>
  )
}
