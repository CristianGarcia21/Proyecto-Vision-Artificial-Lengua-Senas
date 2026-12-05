import { useEffect, useRef, useState } from 'react'
import type { FrameAnalysis } from '../../api/types'
import { ALPHABET, isMotion } from '../guide/guide'
import { CloseIcon } from './icons'
import { toSentenceCase } from './phrase'
import type { Preferences } from './preferences'

interface Props {
  open: boolean
  onClose: () => void
  analysis: FrameAnalysis | null
  receivedFps: number
  prefs: Preferences
  onPrefsChange: (patch: Partial<Preferences>) => void
  text: string
  onOpenLab: () => void
  onOpenCapture: () => void
  onOpenGuide: (letter?: string | null) => void
}

const percent = (value: number) => `${Math.round(value * 100)} %`

/** Panel lateral con datos técnicos y ajustes, para la exposición (spec §5.3). */
export function DetailsSheet({
  open,
  onClose,
  analysis,
  receivedFps,
  prefs,
  onPrefsChange,
  text,
  onOpenLab,
  onOpenCapture,
  onOpenGuide,
}: Props) {
  const [copied, setCopied] = useState(false)
  const prediction = analysis?.hands[0]?.prediction ?? null

  const closeRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), 2000)
    return () => window.clearTimeout(timer)
  }, [copied])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(toSentenceCase(text))
      setCopied(true)
    } catch {
      // Sin permiso de portapapeles: no hay nada más que hacer.
    }
  }

  return (
    <aside className="sheet" data-open={open} aria-label="Detalles" inert={!open}>
      <div className="sheet__header">
        <h2 className="sheet__title">Detalles</h2>
        <button
          ref={closeRef}
          type="button"
          className="pill pill--icon"
          aria-label="Cerrar detalles"
          onClick={onClose}
        >
          <CloseIcon />
        </button>
      </div>

      <section className="sheet__section" aria-labelledby="det-confianza">
        <h3 id="det-confianza">Confianza</h3>
        {prediction ? (
          <>
            <div className="big-letter">
              <strong>{prediction.letter}</strong>
              <span>{percent(prediction.confidence)}</span>
            </div>
            <ul className="bars">
              {prediction.top_k.map(([letter, score]) => (
                <li key={letter}>
                  <span>{letter}</span>
                  <span className="bar" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={score} aria-label={`Confianza de ${letter}`}>
                    <span style={{ width: `${score * 100}%` }} />
                  </span>
                  <span>{percent(score)}</span>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <p className="note">Sin mano detectada.</p>
        )}
      </section>

      <section className="sheet__section" aria-labelledby="det-rendimiento">
        <h3 id="det-rendimiento">Rendimiento</h3>
        <dl className="stats">
          <dt>Respuestas por segundo</dt>
          <dd>{receivedFps}</dd>
          <dt>Latencia del modelo</dt>
          <dd>{analysis ? `${analysis.latency_ms.toFixed(1)} ms` : '–'}</dd>
          <dt>Frames descartados</dt>
          <dd>{analysis?.dropped_frames ?? 0}</dd>
        </dl>
      </section>

      <section className="sheet__section" aria-labelledby="det-ajustes">
        <h3 id="det-ajustes">Ajustes</h3>
        <label className="switch">
          Mostrar máscara de la mano
          <input
            type="checkbox"
            checked={prefs.showMask}
            onChange={(e) => onPrefsChange({ showMask: e.target.checked })}
          />
        </label>
        <label className="field">
          <span className="field__row">
            FPS objetivo <span>{prefs.fps}</span>
          </span>
          <input
            type="range"
            min={5}
            max={15}
            step={1}
            value={prefs.fps}
            onChange={(e) => onPrefsChange({ fps: Number(e.target.value) })}
          />
        </label>
        <label className="field">
          <span className="field__row">
            Umbral de confianza <span>{percent(prefs.minConfidence)}</span>
          </span>
          <input
            type="range"
            min={0.3}
            max={0.9}
            step={0.05}
            value={prefs.minConfidence}
            onChange={(e) => onPrefsChange({ minConfidence: Number(e.target.value) })}
          />
        </label>
      </section>

      <section className="sheet__section" aria-labelledby="det-alfabeto">
        <div className="sheet__row">
          <h3 id="det-alfabeto">Alfabeto</h3>
          <button type="button" className="link-button link-button--accent" onClick={() => onOpenGuide()}>
            Ver todas las señas
          </button>
        </div>
        <p className="note">Toca una letra para ver cómo se hace.</p>
        <ul className="letter-grid" aria-label="Letras del alfabeto">
          {ALPHABET.map((letter) => (
            <li key={letter}>
              <button
                type="button"
                data-motion={isMotion(letter)}
                aria-label={`Seña de la letra ${letter}${isMotion(letter) ? ', con movimiento' : ''}`}
                onClick={() => onOpenGuide(letter)}
              >
                {letter}
              </button>
            </li>
          ))}
        </ul>
        <p className="note letter-grid__legend">
          <span className="letter-grid__swatch" aria-hidden="true" />
          Con movimiento: la cámara no la lee, usa los botones.
        </p>
      </section>

      <section className="sheet__section">
        <button type="button" className="pill" onClick={() => void copy()} disabled={!text.trim()}>
          {copied ? 'Copiado' : 'Copiar texto'}
        </button>
        <span className="visually-hidden" role="status">
          {copied ? 'Texto copiado' : ''}
        </span>
        <button type="button" className="link-button" onClick={onOpenLab}>
          Laboratorio de segmentación
        </button>
        <button type="button" className="link-button" onClick={onOpenCapture}>
          Tomar fotos propias
        </button>
      </section>
    </aside>
  )
}
