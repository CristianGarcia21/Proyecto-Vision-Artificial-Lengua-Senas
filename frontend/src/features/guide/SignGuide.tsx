import { useEffect, useRef, useState } from 'react'
import { BackIcon, MotionIcon, SearchIcon } from '../recognition/icons'
import { ALPHABET, MOTION_LETTERS, isMotion, searchLetters, signImageUrl, type GuideFilter } from './guide'

interface Props {
  /** Letra abierta en el detalle (viene de la dirección `#/alfabeto/<letra>`). */
  letter: string | null
  onSelect: (letter: string | null) => void
  onClose: () => void
  /** Escribe una letra con movimiento en la frase y vuelve a Deletrea. */
  onWriteLetter: (letter: string) => void
  /** Vuelve a la Pizarra para practicar una letra que lee la cámara. */
  onPractice: () => void
}

const FILTERS: { id: GuideFilter; label: string; count: number }[] = [
  { id: 'all', label: 'Todas', count: ALPHABET.length },
  { id: 'camera', label: 'Cámara', count: ALPHABET.length - MOTION_LETTERS.length },
  { id: 'motion', label: 'Con movimiento', count: MOTION_LETTERS.length },
]

const SOURCE = 'Dibujos: Diccionario Básico de la LSC, INSOR y MEN (2006), anexo «Alfabeto manual».'

/**
 * Guía de señas (#38): una capa sobre la vista En vivo, para que la frase y la cámara sigan
 * igual al volver. Buscador, filtros, detalle de la letra y una tarjeta por letra.
 */
export function SignGuide({ letter, onSelect, onClose, onWriteLetter, onPractice }: Props) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<GuideFilter>('all')
  const backRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    backRef.current?.focus()
    // La guía tiene su propio desplazamiento: la página de atrás se queda quieta.
    const root = document.documentElement
    const previous = root.style.overflow
    root.style.overflow = 'hidden'
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      root.style.overflow = previous
    }
  }, [onClose])

  const visible = searchLetters(query, filter)
  // Al buscar una sola letra, su detalle se abre solo.
  const shown = query.trim() && visible.length === 1 ? visible[0] : letter
  const resultText =
    visible.length === 0 ? 'Sin resultados' : visible.length === 1 ? '1 letra' : `${visible.length} letras`

  return (
    <div className="guide" role="dialog" aria-modal="true" aria-labelledby="guide-title">
      <header className="topbar guide__topbar">
        <div className="guide__brand">
          <button ref={backRef} type="button" className="pill pill--round" aria-label="Volver a Deletrea" onClick={onClose}>
            <BackIcon />
          </button>
          <span className="brand" translate="no">
            Deletrea
          </span>
        </div>
        <span className="guide__context">Alfabeto de la Lengua de Señas Colombiana</span>
      </header>

      <main className="guide__main">
        <section className="guide__intro" aria-labelledby="guide-title">
          <h1 id="guide-title" className="guide__title">
            Guía de señas
          </h1>
          <p className="guide__lead">Busca una letra para ver cómo se hace con la mano.</p>

          <div className="guide__controls">
            <label className="guide-search">
              <span className="visually-hidden">Buscar letra</span>
              <SearchIcon />
              <input
                type="search"
                name="letra"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Escribe una letra, por ejemplo L…"
                autoComplete="off"
                spellCheck={false}
                maxLength={3}
              />
            </label>
            <div className="segmented" role="group" aria-label="Filtrar letras">
              {FILTERS.map((f) => (
                <button key={f.id} type="button" aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}>
                  {f.label} <span className="guide__count">{f.count}</span>
                </button>
              ))}
            </div>
          </div>
        </section>

        {shown && visible.length > 0 && (
          <LetterDetail
            key={shown}
            letter={shown}
            onWrite={() => onWriteLetter(shown)}
            onPractice={onPractice}
            onClear={() => {
              setQuery('')
              setFilter('all')
              onSelect(null)
            }}
          />
        )}

        <section className="guide__letters" aria-label="Letras">
          <p className="guide__result" aria-live="polite">
            {resultText}
          </p>
          {visible.length === 0 && (
            <div className="guide__empty">
              <span className="guide__empty-title">No hay ninguna letra «{query.trim()}»</span>
              <span>Escribe una sola letra, de la A a la Z.</span>
            </div>
          )}
          <ul className="guide-grid">
            {visible.map((l) => {
              const motion = isMotion(l)
              return (
                <li key={l}>
                  <button
                    type="button"
                    className="guide-card"
                    aria-pressed={l === shown}
                    aria-label={`Letra ${l}, ${motion ? 'con movimiento' : 'la lee la cámara'}`}
                    onClick={() => onSelect(l)}
                  >
                    <span className="guide-card__tile">
                      <SignImage letter={l} alt="" lazy />
                      {motion && (
                        <span className="guide-card__motion" aria-hidden="true">
                          <MotionIcon size={15} />
                        </span>
                      )}
                    </span>
                    <span className="guide-card__label">
                      <span className="guide-card__letter">{l}</span>
                      <span className="guide-card__note" data-motion={motion}>
                        {motion ? 'Con movimiento' : 'Cámara'}
                      </span>
                    </span>
                  </button>
                </li>
              )
            })}
          </ul>
          <p className="guide__source">{SOURCE} Uso académico.</p>
        </section>
      </main>
    </div>
  )
}

function LetterDetail({
  letter,
  onWrite,
  onPractice,
  onClear,
}: {
  letter: string
  onWrite: () => void
  onPractice: () => void
  onClear: () => void
}) {
  const motion = isMotion(letter)
  return (
    <section className="guide-detail" aria-label={`Seña de la letra ${letter}`}>
      <figure className="guide-detail__figure">
        <div className="guide-detail__image">
          <SignImage
            letter={letter}
            alt={`Dibujo de la mano haciendo la letra ${letter}${motion ? ', con una flecha que indica el movimiento' : ''}`}
          />
        </div>
        <figcaption>
          {motion ? 'La flecha muestra el movimiento. ' : ''}
          {SOURCE}
        </figcaption>
      </figure>

      <div className="guide-detail__body">
        <div className="guide-detail__heading">
          <span className="guide-detail__letter">{letter}</span>
          <span className="guide-detail__chip" data-motion={motion}>
            {motion ? 'Con movimiento' : 'La lee la cámara'}
          </span>
        </div>
        <p className="guide-detail__tip">
          {motion
            ? `La cámara no la lee porque tiene movimiento. Escríbela con el botón «${letter}» de la barra.`
            : 'La cámara la reconoce: sostenla un momento dentro del marco y se escribe sola.'}
        </p>
        <div className="guide-detail__actions">
          {motion ? (
            <button type="button" className="pill pill--primary" onClick={onWrite}>
              Escribir «{letter}»
            </button>
          ) : (
            <button type="button" className="pill pill--primary" onClick={onPractice}>
              Practicar en la Pizarra
            </button>
          )}
          <button type="button" className="pill pill--tall" onClick={onClear}>
            Ver todas
          </button>
        </div>
      </div>
    </section>
  )
}

/** El dibujo del INSOR; si no se generó (no está en el repo), muestra la letra y cómo generarlo. */
function SignImage({ letter, alt, lazy = false }: { letter: string; alt: string; lazy?: boolean }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <span className="sign-missing" role={alt ? 'img' : undefined} aria-label={alt || undefined}>
        <span className="sign-missing__letter" aria-hidden="true">
          {letter}
        </span>
        {alt && (
          <span className="sign-missing__hint">
            Falta el dibujo. Genéralo con <code translate="no">python scripts/alfabeto_insor.py</code>.
          </span>
        )}
      </span>
    )
  }
  return (
    <img
      src={signImageUrl(letter)}
      alt={alt}
      width={400}
      height={400}
      loading={lazy ? 'lazy' : undefined}
      onError={() => setFailed(true)}
    />
  )
}
