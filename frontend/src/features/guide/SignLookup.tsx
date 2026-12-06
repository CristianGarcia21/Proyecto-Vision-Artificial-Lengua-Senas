import { useEffect, useId, useRef, useState, type RefObject } from 'react'
import { SearchIcon } from '../recognition/icons'
import { isMotion, lookupLetter } from './guide'
import { SignImage } from './SignImage'

interface LookupProps {
  /** `inline`: siempre visible (Pizarra). `panel`: dentro del panel de Cámara. */
  variant: 'inline' | 'panel'
  inputRef?: RefObject<HTMLInputElement | null>
  onOpenGuide: (letter: string) => void
}

/**
 * «¿Cómo era?» (#61): escribes una letra y ves su seña sin salir de la vista En vivo. La cámara
 * sigue leyendo, así que se puede copiar el dibujo frente a ella.
 */
export function SignLookup({ variant, inputRef, onOpenGuide }: LookupProps) {
  const [query, setQuery] = useState('')
  const result = lookupLetter(query)
  const resultId = useId()
  const labelId = useId()

  return (
    <div className={`lookup lookup--${variant}`}>
      <span className="label lookup__label" id={labelId}>
        ¿Cómo era?
      </span>
      <div className="lookup__body">
        <input
          ref={inputRef}
          className="lookup__key"
          type="text"
          name="letra-consulta"
          value={query}
          // Funciona como una tecla: cada letra nueva reemplaza a la anterior.
          onChange={(e) => setQuery(e.target.value.trim().slice(-1))}
          onFocus={(e) => e.target.select()}
          placeholder="A"
          aria-labelledby={labelId}
          aria-describedby={resultId}
          autoComplete="off"
          autoCapitalize="characters"
          spellCheck={false}
          enterKeyHint="done"
        />

        <div className="lookup__tile">
          {result.status === 'found' ? (
            <SignImage
              key={result.letter}
              letter={result.letter}
              alt={`Dibujo de la mano haciendo la letra ${result.letter}`}
            />
          ) : (
            <SearchIcon />
          )}
        </div>

        <div className="lookup__text" id={resultId} aria-live="polite">
          {result.status === 'found' && (
            <>
              <span className="lookup__title">Letra {result.letter}</span>
              <span className="lookup__note">
                {isMotion(result.letter)
                  ? `Con movimiento: escríbela con el botón «${result.letter}» de la barra.`
                  : 'La lee la cámara: sostenla dentro del marco.'}
              </span>
              <button
                type="button"
                className="link-button lookup__link"
                onClick={() => onOpenGuide(result.letter)}
              >
                Ver en la guía
              </button>
            </>
          )}
          {result.status === 'empty' && (
            <span className="lookup__note">Escribe una letra y te muestro su seña.</span>
          )}
          {result.status === 'none' && (
            <span className="lookup__note">
              No hay ninguna letra «{result.query}». Escribe de la A a la Z.
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

interface PopoverProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  onOpenGuide: (letter: string) => void
}

/**
 * Modo Cámara: un botón que despliega «¿Cómo era?» hacia arriba. No es modal: no oscurece el
 * fondo ni pausa el reconocimiento. Se cierra con Escape, con el mismo botón o tocando fuera.
 */
export function SignLookupPopover({ open, onOpenChange, onOpenGuide }: PopoverProps) {
  const anchorRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const panelId = useId()

  useEffect(() => {
    if (!open) return
    inputRef.current?.focus()
    const onPointerDown = (e: PointerEvent) => {
      if (!anchorRef.current?.contains(e.target as Node)) onOpenChange(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      onOpenChange(false)
      triggerRef.current?.focus()
    }
    document.addEventListener('pointerdown', onPointerDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, onOpenChange])

  return (
    <div className="lookup-anchor" ref={anchorRef}>
      <div
        id={panelId}
        className="lookup-panel glass-dark"
        data-open={open}
        role="group"
        aria-label="¿Cómo era? Consulta la seña de una letra"
      >
        <SignLookup
          variant="panel"
          inputRef={inputRef}
          onOpenGuide={(letter) => {
            onOpenChange(false)
            onOpenGuide(letter)
          }}
        />
      </div>
      <button
        ref={triggerRef}
        type="button"
        className="pill lookup-trigger"
        aria-expanded={open}
        aria-controls={panelId}
        aria-keyshortcuts="/"
        onClick={() => onOpenChange(!open)}
      >
        <SearchIcon />
        ¿Cómo era?
        <kbd className="lookup-trigger__key" aria-hidden="true">
          /
        </kbd>
      </button>
    </div>
  )
}
