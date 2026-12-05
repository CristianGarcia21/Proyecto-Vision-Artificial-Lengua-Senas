import { useEffect, useRef, useState } from 'react'
import { toSentenceCase } from './phrase'

export type ReadingStatus = 'no-hand' | 'low-confidence' | 'reading'

interface Props {
  text: string
  pending: { letter: string; progress: number } | null
  alternative: string | null
  status: ReadingStatus
  variant: 'board' | 'camera'
  onClearAll: () => void
  /** Abre la guía en la seña de la letra que se está leyendo. */
  onHowTo: (letter: string) => void
}

type Arrival = 'commit' | 'insert' | null

/**
 * La frase en tipo oración, con la letra que se está sosteniendo llenándose al final (spec §7).
 * El texto recién agregado se envuelve en un <span> con la animación que le corresponde.
 */
export function PhraseDisplay({ text, pending, alternative, status, variant, onClearAll, onHowTo }: Props) {
  // Estado derivado de los cambios del texto (patrón de React para comparar con el render previo).
  const [track, setTrack] = useState({ prev: text, freshFrom: text.length, arrival: null as Arrival, key: 0 })
  if (track.prev !== text) {
    const grew = text.length > track.prev.length && text.startsWith(track.prev)
    setTrack({
      prev: text,
      freshFrom: grew ? track.prev.length : text.length,
      arrival: grew ? (text.length - track.prev.length === 1 ? 'commit' : 'insert') : null,
      key: track.key + 1,
    })
  }

  // Si la candidata se pierde sin escribirse, se mantiene 200 ms vaciándose.
  const [ghost, setGhost] = useState<string | null>(null)
  const [prevPending, setPrevPending] = useState({ pending, textLength: text.length })
  if (prevPending.pending !== pending) {
    if (pending === null && prevPending.pending && prevPending.textLength === text.length) {
      setGhost(prevPending.pending.letter)
    } else if (pending) {
      setGhost(null)
    }
    setPrevPending({ pending, textLength: text.length })
  }
  useEffect(() => {
    if (ghost === null) return
    const timer = window.setTimeout(() => setGhost(null), 200)
    return () => window.clearTimeout(timer)
  }, [ghost])

  const phraseRef = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    const el = phraseRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [text])

  const sentence = toSentenceCase(text)
  const stable = sentence.slice(0, track.freshFrom)
  const fresh = sentence.slice(track.freshFrom)
  const shown = pending ?? (ghost ? { letter: ghost, progress: 0 } : null)
  const shownLetter = shown ? toSentenceCase(text + shown.letter).slice(-1) : ''
  const camera = variant === 'camera'

  return (
    <div className={camera ? 'phrase-block phrase-block--camera glass-dark' : 'phrase-block'}>
      <div className="phrase-header">
        <span className="label" id="phrase-label">
          Estoy diciendo
        </span>
        {text && (
          <button type="button" className="link-button" onClick={onClearAll}>
            Borrar todo
          </button>
        )}
      </div>

      <p
        ref={phraseRef}
        className={camera ? 'phrase phrase--camera' : 'phrase'}
        aria-live="polite"
        aria-labelledby="phrase-label"
      >
        {!text && !shown && <span className="phrase__placeholder">Tu frase aparecerá aquí</span>}
        {stable}
        {fresh && (
          <span key={track.key} className={track.arrival === 'commit' ? 'just-committed' : 'inserted'}>
            {fresh}
          </span>
        )}
        {shown && (
          <span className={pending ? 'pending' : 'pending pending--leaving'} aria-hidden="true">
            {shownLetter}
            <span
              className="pending__fill"
              style={{ clipPath: `inset(${100 - shown.progress * 100}% 0 0 0)` }}
            >
              {shownLetter}
            </span>
          </span>
        )}
      </p>

      {!camera && <CandidateLine pending={pending} alternative={alternative} status={status} onHowTo={onHowTo} />}
    </div>
  )
}

function CandidateLine({
  pending,
  alternative,
  status,
  onHowTo,
}: Pick<Props, 'pending' | 'alternative' | 'status' | 'onHowTo'>) {
  if (status === 'no-hand') return <p className="candidate-line">Pon la mano dentro del marco</p>
  if (status === 'low-confidence') return <p className="candidate-line">No reconozco la seña</p>
  if (!pending) {
    return <p className="candidate-line">Escrita. Retira la mano un momento para repetir la letra.</p>
  }
  return (
    <p className="candidate-line">
      <span className="candidate-line__letter">{pending.letter}</span>
      Sostén la seña para escribirla
      {alternative && (
        <span>
          · también podría ser <strong>{alternative}</strong>
        </span>
      )}
      <button type="button" className="link-button link-button--accent" onClick={() => onHowTo(pending.letter)}>
        ¿Cómo se hace?
      </button>
    </p>
  )
}
