import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../api/httpClient'
import { captureFrame } from '../camera/captureFrame'
import { useWebcam } from '../camera/useWebcam'
import { CameraIcon } from '../recognition/icons'
import { loadPreferences } from '../recognition/preferences'
import {
  CAPTURE_LETTERS,
  completedLetters,
  nextLetter,
  senaUrl,
  toPersonSlug,
  type Counts,
} from './session'

const PERSON_KEY = 'deletrea:capture-person'
const TARGET_KEY = 'deletrea:capture-target'
const TARGETS = [5, 10, 20]
const ADVANCE_MS = 700
const TIPS = [
  'Cambia un poco la distancia a la cámara.',
  'Gira levemente la mano.',
  'Prueba con otra luz o con otro fondo.',
  'Acerca o aleja la mano dentro del marco.',
]

function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key)
  } catch {
    return null
  }
}

function writeStorage(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value)
  } catch {
    // Sin almacenamiento: se vuelve a pedir en la próxima visita.
  }
}

function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))
}

/**
 * Fotos propias del alfabeto (#19): pide una seña, la persona toma unas fotos y pasa a la
 * siguiente. Cada foto se guarda en backend/data/propias/<persona>/<letra>/ (solo para evaluar).
 */
export function CapturePage({ onBack }: { onBack: () => void }) {
  const webcam = useWebcam()
  const { start, videoRef } = webcam
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const advanceRef = useRef<number | undefined>(undefined)
  // Igual que En vivo: el frame va volteado solo si la persona lo eligió en Detalles.
  const [mirror] = useState(() => loadPreferences(window.localStorage).mirrorSent)

  const [person, setPerson] = useState(() => readStorage(PERSON_KEY) ?? '')
  const [draft, setDraft] = useState(person)
  const [target, setTarget] = useState(() => {
    const saved = Number(readStorage(TARGET_KEY))
    return TARGETS.includes(saved) ? saved : TARGETS[0]
  })
  // La meta solo decide la letra inicial al cargar: cambiarla después no debe recargar.
  const targetRef = useRef(target)
  const [counts, setCounts] = useState<Counts>({})
  const [letter, setLetter] = useState(CAPTURE_LETTERS[0])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [announcement, setAnnouncement] = useState('')
  const [flash, setFlash] = useState(0)
  const [aspect, setAspect] = useState('4 / 3')
  const [missingImage, setMissingImage] = useState(false)

  useEffect(() => {
    void start()
  }, [start])

  useEffect(() => () => window.clearTimeout(advanceRef.current), [])

  useEffect(() => {
    targetRef.current = target
  }, [target])

  // Al elegir persona se cargan sus fotos y se salta a la primera letra incompleta.
  useEffect(() => {
    if (!person) return
    let cancelled = false
    api
      .captures(person)
      .then(({ letters }) => {
        if (cancelled) return
        setCounts(letters)
        setLetter(nextLetter(letters, CAPTURE_LETTERS.at(-1)!, targetRef.current) ?? CAPTURE_LETTERS[0])
        setError(null)
      })
      .catch(() => !cancelled && setError('No se pudo conectar con el backend. ¿Está encendido?'))
    return () => {
      cancelled = true
    }
  }, [person, targetRef])

  const count = counts[letter] ?? 0
  const done = completedLetters(counts, target)
  const allDone = done === CAPTURE_LETTERS.length

  const goTo = useCallback((next: string) => {
    window.clearTimeout(advanceRef.current)
    setMissingImage(false)
    setLetter(next)
  }, [])

  const takePhoto = useCallback(async () => {
    const video = videoRef.current
    if (!person || busy || !video || webcam.status !== 'active') return
    canvasRef.current ??= document.createElement('canvas')
    // Resolución completa: el backend recorta el marco del centro.
    const blob = await captureFrame(video, canvasRef.current, video.videoWidth, 0.92, mirror)
    if (!blob) return
    setBusy(true)
    setFlash((n) => n + 1)
    try {
      const saved = await api.saveCapture(person, letter, blob)
      const updated = { ...counts, [letter]: saved.count }
      setCounts(updated)
      setError(null)
      if (saved.count >= target) {
        const next = nextLetter(updated, letter, target)
        setAnnouncement(next ? `Listo la ${letter}. Sigue la ${next}.` : 'Listo, tienes todas las letras.')
        if (next && next !== letter) advanceRef.current = window.setTimeout(() => goTo(next), ADVANCE_MS)
      } else {
        setAnnouncement(`Foto ${saved.count} de ${target} de la ${letter}.`)
      }
    } catch {
      setError('No se pudo guardar la foto. Revisa que el backend esté encendido.')
    } finally {
      setBusy(false)
    }
  }, [busy, counts, goTo, letter, mirror, person, target, videoRef, webcam.status])

  const undo = useCallback(async () => {
    if (!person || busy || count === 0) return
    setBusy(true)
    try {
      const result = await api.deleteLastCapture(person, letter)
      setCounts((c) => ({ ...c, [letter]: result.count }))
      setAnnouncement(`Se borró la última foto de la ${letter}.`)
    } catch {
      setError('No se pudo borrar la foto.')
    } finally {
      setBusy(false)
    }
  }, [busy, count, letter, person])

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.code !== 'Space' || event.repeat || isTyping(event.target)) return
      event.preventDefault()
      void takePhoto()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [takePhoto])

  function choosePerson(event: React.FormEvent) {
    event.preventDefault()
    const slug = toPersonSlug(draft)
    if (!slug) return
    writeStorage(PERSON_KEY, slug)
    setDraft(slug)
    setPerson(slug)
  }

  function chooseTarget(value: number) {
    writeStorage(TARGET_KEY, String(value))
    setTarget(value)
  }

  const canShoot = Boolean(person) && webcam.status === 'active' && !busy

  return (
    <div className="capture">
      <header className="topbar">
        <h1 className="brand">
          Fotos propias <span className="brand__sub">para evaluar el modelo</span>
        </h1>
        <button type="button" className="pill" onClick={onBack}>
          Volver a Deletrea
        </button>
      </header>

      <main className="capture__main">
        <div
          className="capture-stage"
          style={{ aspectRatio: aspect }}
        >
          <video
            ref={videoRef}
            muted
            playsInline
            aria-label="Vista de la cámara"
            onLoadedMetadata={(e) => setAspect(`${e.currentTarget.videoWidth} / ${e.currentTarget.videoHeight}`)}
          />
          {webcam.status === 'error' ? (
            <div className="camera__permission">
              <CameraIcon size={32} />
              <p>Necesitamos la cámara para tomar las fotos</p>
              <button type="button" className="pill" onClick={() => void start()}>
                Permitir cámara
              </button>
            </div>
          ) : (
            <>
              {/* Mismo recuadro que guarda el backend: 60 % del lado menor, centrado. */}
              <div className="capture-guide" aria-hidden="true">
                <span />
                <span />
                <span />
                <span />
              </div>
              <span className="chip-dark capture-stage__chip">
                <span>
                  <strong>{letter}</strong> · {Math.min(count, target)} de {target}
                </span>
              </span>
            </>
          )}
          {flash > 0 && <div key={flash} className="capture-flash" aria-hidden="true" />}
        </div>

        <aside className="capture-panel" aria-label="Sesión de fotos">
          {!person ? (
            <form className="capture-person" onSubmit={choosePerson}>
              <h2>¿Quién va a hacer las señas?</h2>
              <p className="note">
                Las fotos se guardan en <code>backend/data/propias/&lt;nombre&gt;/</code>, una carpeta por
                letra. Son solo para probar el modelo: nunca se usan para entrenar ni se suben al repo.
              </p>
              <label className="field">
                <span className="label">Tu nombre</span>
                <input
                  className="text-input"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder="cristian"
                  autoComplete="off"
                  spellCheck={false}
                  autoFocus
                />
              </label>
              {draft && toPersonSlug(draft) !== draft && (
                <p className="note">
                  Carpeta: <code>{toPersonSlug(draft) || '—'}</code>
                </p>
              )}
              <button type="submit" className="pill pill--primary" disabled={!toPersonSlug(draft)}>
                Empezar
              </button>
            </form>
          ) : (
            <>
              <div className="capture-who">
                <span className="note">
                  Fotos de <strong>{person}</strong>
                </span>
                <button type="button" className="link-button" onClick={() => setPerson('')}>
                  Cambiar
                </button>
              </div>

              <section className="sign-card" aria-labelledby="sign-label">
                <span className="label" id="sign-label">
                  {allDone ? 'Completaste el alfabeto' : 'Haz la seña'}
                </span>
                <div className="sign-card__body">
                  <span className="sign-card__letter" aria-live="polite">
                    {letter}
                  </span>
                  {missingImage ? (
                    <p className="note sign-card__missing">
                      Falta el dibujo de referencia. Genéralo con <code>python scripts/alfabeto_insor.py</code>
                    </p>
                  ) : (
                    <img
                      key={letter}
                      className="sign-card__image"
                      src={senaUrl(letter)}
                      alt={`Seña de la letra ${letter} en el alfabeto manual de la LSC`}
                      width={200}
                      height={200}
                      onError={() => setMissingImage(true)}
                    />
                  )}
                </div>
                <ol className="shots" aria-label={`${Math.min(count, target)} de ${target} fotos`}>
                  {Array.from({ length: target }, (_, i) => (
                    <li key={i} data-filled={i < count} />
                  ))}
                </ol>
                <p className="note">{TIPS[count % TIPS.length]}</p>
              </section>

              <div className="capture-actions">
                <button
                  type="button"
                  className="pill pill--primary capture-shoot"
                  onClick={() => void takePhoto()}
                  disabled={!canShoot}
                >
                  Tomar foto <kbd>Espacio</kbd>
                </button>
                <div className="capture-actions__row">
                  <button type="button" className="pill" onClick={() => void undo()} disabled={busy || count === 0}>
                    Deshacer última
                  </button>
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => goTo(nextLetter(counts, letter, target) ?? letter)}
                    disabled={allDone}
                  >
                    Saltar letra
                  </button>
                </div>
              </div>

              <p className="visually-hidden" role="status">
                {announcement}
              </p>
              {error && (
                <p className="error" role="alert">
                  {error}
                </p>
              )}

              <section className="capture-progress" aria-labelledby="progress-label">
                <div className="capture-progress__header">
                  <span className="label" id="progress-label">
                    {done} de {CAPTURE_LETTERS.length} letras
                  </span>
                  <div className="segmented segmented--small" role="group" aria-label="Fotos por letra">
                    {TARGETS.map((t) => (
                      <button key={t} type="button" aria-pressed={t === target} onClick={() => chooseTarget(t)}>
                        {t}
                      </button>
                    ))}
                  </div>
                </div>
                <ul className="capture-letters">
                  {CAPTURE_LETTERS.map((l) => {
                    const n = counts[l] ?? 0
                    const state = n >= target ? 'done' : n > 0 ? 'partial' : 'empty'
                    return (
                      <li key={l}>
                        <button
                          type="button"
                          data-state={state}
                          aria-current={l === letter ? 'step' : undefined}
                          aria-label={`${l}: ${n} fotos`}
                          onClick={() => goTo(l)}
                        >
                          {l}
                          <small>{n}</small>
                        </button>
                      </li>
                    )
                  })}
                </ul>
              </section>

              {allDone && (
                <p className="note">
                  Para medir el modelo con tus fotos, desde <code>backend/</code>:{' '}
                  <code>
                    python -m training.evaluate_classifier runs/mnv3l_r1_strong/best.pt data/propias/{person}
                  </code>
                </p>
              )}
            </>
          )}
        </aside>
      </main>
    </div>
  )
}
