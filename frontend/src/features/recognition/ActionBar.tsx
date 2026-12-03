import { BackspaceIcon, SpeakerIcon } from './icons'
import { MOTION_LETTERS } from './shortcuts'
import type { Speech } from './useSpeech'

interface Props {
  variant: 'board' | 'camera'
  speech: Speech
  canSpeak: boolean
  onSpeak: () => void
  onSpace: () => void
  onDelete: () => void
  onLetter: (letter: string) => void
}

/** Barra de acciones de la frase (spec §5.1, §8). */
export function ActionBar({ variant, speech, canSpeak, onSpeak, onSpace, onDelete, onLetter }: Props) {
  const camera = variant === 'camera'

  return (
    <div className="action-dock">
      <div
        role="toolbar"
        aria-label="Acciones de la frase"
        className={camera ? 'action-bar action-bar--camera' : 'action-bar glass-light'}
      >
        {speech.speaking ? (
          <button type="button" className="pill pill--primary" onClick={speech.stop}>
            <span className="speak-bars" aria-hidden="true">
              <span />
              <span />
              <span />
            </span>
            Detener
          </button>
        ) : (
          <button
            type="button"
            className="pill pill--primary"
            onClick={onSpeak}
            disabled={!speech.available || !canSpeak}
          >
            <SpeakerIcon size={22} />
            Decir en voz alta
          </button>
        )}
        <button type="button" className="pill pill--tall" onClick={onSpace}>
          Espacio
        </button>
        <button type="button" className="pill pill--icon" aria-label="Borrar última letra" onClick={onDelete}>
          <BackspaceIcon size={22} />
        </button>
        <span className="action-bar__sep" aria-hidden="true" />
        {!camera && <span className="action-bar__label">Con movimiento</span>}
        {MOTION_LETTERS.map((letter) => (
          <button
            key={letter}
            type="button"
            className="pill pill--letter"
            aria-label={`Escribir ${letter}`}
            onClick={() => onLetter(letter)}
          >
            {letter}
          </button>
        ))}
        {!speech.available && (
          <p className="action-bar__notice" role="status">
            Tu navegador no tiene voz en español
          </p>
        )}
      </div>
    </div>
  )
}
