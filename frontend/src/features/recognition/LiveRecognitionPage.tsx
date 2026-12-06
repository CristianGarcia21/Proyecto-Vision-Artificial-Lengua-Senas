import { useCallback, useEffect, useRef, useState } from 'react'
import type { FrameAnalysis } from '../../api/types'
import { useWebcam } from '../camera/useWebcam'
import { SignGuide } from '../guide/SignGuide'
import { SignLookup, SignLookupPopover } from '../guide/SignLookup'
import { SignStrip } from '../guide/SignStrip'
import { useGuideRoute } from '../guide/useGuideRoute'
import { ActionBar } from './ActionBar'
import { CameraView } from './CameraView'
import { DetailsSheet } from './DetailsSheet'
import { BookIcon } from './icons'
import { appendLetter, appendSpace, deleteLast, insertText, toSentenceCase } from './phrase'
import { PhraseDisplay, type ReadingStatus } from './PhraseDisplay'
import { usePreferences, type ViewMode } from './preferences'
import { shortcutFor } from './shortcuts'
import { useLiveRecognition } from './useLiveRecognition'
import { useSpeech } from './useSpeech'
import { editText, initialWordState, letterProgress, nextWordState } from './wordBuilder'

const STABLE_FRAMES = 8
const ALTERNATIVE_MIN = 0.15
const UNDO_MS = 5000

const QUICK_PHRASES = [
  'Hola',
  'Gracias',
  'No puedo hablar, uso señas',
  '¿Me puede escribir?',
  'Necesito ayuda',
]

const MODES: { id: ViewMode; label: string }[] = [
  { id: 'board', label: 'Pizarra' },
  { id: 'camera', label: 'Cámara' },
]

function readingStatus(analysis: FrameAnalysis | null, minConfidence: number): ReadingStatus {
  const prediction = analysis?.hands[0]?.prediction
  if (!analysis?.hands.length || !prediction) return 'no-hand'
  return prediction.confidence < minConfidence ? 'low-confidence' : 'reading'
}

/** Vista En vivo "Deletrea" (spec docs/superpowers/specs/2026-12-03-interfaz-design.md). */
export function LiveRecognitionPage({
  onOpenLab,
  onOpenCapture,
}: {
  onOpenLab: () => void
  onOpenCapture: () => void
}) {
  const webcam = useWebcam()
  const speech = useSpeech()
  const [prefs, setPrefs] = usePreferences()
  const [wordState, setWordState] = useState(initialWordState)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const [undo, setUndo] = useState<string | null>(null)
  const guide = useGuideRoute()
  const guideOpen = guide.route !== null
  // «¿Cómo era?» (#61): en Pizarra el campo está siempre visible; en Cámara vive en un panel.
  const [lookupOpen, setLookupOpen] = useState(false)
  const lookupInputRef = useRef<HTMLInputElement>(null)

  const wordOptions = { stableFrames: STABLE_FRAMES, minConfidence: prefs.minConfidence }
  const { minConfidence } = prefs

  const { analysis, status: socketStatus, fps } = useLiveRecognition(
    webcam.videoRef,
    // Con la guía abierta no se reconoce: practicar una seña no debe escribir letras sin verlas.
    webcam.status === 'active' && !guideOpen,
    { fps: prefs.fps, mirror: prefs.mirrorSent },
    (result) => {
      const prediction = result.hands[0]?.prediction ?? null
      setWordState((state) =>
        nextWordState(state, prediction, { stableFrames: STABLE_FRAMES, minConfidence }),
      )
    },
  )

  const text = wordState.text
  const edit = useCallback((change: (t: string) => string) => setWordState((s) => editText(s, change)), [])
  const canSpeak = text.trim() !== ''

  const speak = useCallback(() => {
    if (speech.speaking) speech.stop()
    else if (canSpeak) speech.speak(toSentenceCase(text))
  }, [speech, canSpeak, text])

  const clearAll = () => {
    setUndo(text)
    edit(() => '')
  }

  useEffect(() => {
    if (undo === null) return
    const timer = window.setTimeout(() => setUndo(null), UNDO_MS)
    return () => window.clearTimeout(timer)
  }, [undo])

  useEffect(() => {
    if (guideOpen) return // los atajos son de la frase, no de la guía
    const onKey = (e: KeyboardEvent) => {
      const target = e.target instanceof HTMLElement ? e.target.tagName : ''
      const action = shortcutFor(e.key, target, { ctrl: e.ctrlKey, meta: e.metaKey, alt: e.altKey })
      if (!action) return
      e.preventDefault()
      if (action.kind === 'space') edit(appendSpace)
      else if (action.kind === 'delete') edit(deleteLast)
      else if (action.kind === 'speak') speak()
      else if (action.kind === 'lookup') {
        if (prefs.mode === 'camera') setLookupOpen(true)
        else lookupInputRef.current?.focus()
      } else edit((t) => appendLetter(t, action.letter))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [edit, speak, guideOpen, prefs.mode])

  const prediction = analysis?.hands[0]?.prediction ?? null
  const second = prediction?.top_k[1]
  const alternative = second && second[1] >= ALTERNATIVE_MIN ? second[0] : null
  const mode = prefs.mode
  const camera = mode === 'camera'

  const actionBar = (
    <ActionBar
      variant={mode}
      speech={speech}
      canSpeak={canSpeak}
      onSpeak={speak}
      onSpace={() => edit(appendSpace)}
      onDelete={() => edit(deleteLast)}
      onLetter={(letter) => edit((t) => appendLetter(t, letter))}
    />
  )

  const openGuide = (letter: string | null = null) => {
    setDetailsOpen(false)
    setLookupOpen(false)
    guide.open(letter)
  }

  return (
    <>
      <div className={`live live--${mode}`} inert={guideOpen}>
        <header className="topbar">
          <h1 className="brand" translate="no">
            Deletrea
          </h1>
          <div className="topbar__actions">
            <nav className="segmented" aria-label="Modo de vista">
              {MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  aria-pressed={mode === m.id}
                  onClick={() => setPrefs({ mode: m.id })}
                >
                  {m.label}
                </button>
              ))}
            </nav>
            <button type="button" className="pill" onClick={() => openGuide()}>
              <BookIcon size={18} />
              Alfabeto
            </button>
            <button
              type="button"
              className="pill"
              aria-expanded={detailsOpen}
              onClick={() => setDetailsOpen((open) => !open)}
            >
              Detalles
            </button>
          </div>
        </header>

        {!camera && <SignStrip onOpenGuide={openGuide} />}

        <main className="live__main">
          <CameraView
            webcam={webcam}
            analysis={analysis}
            socketStatus={socketStatus}
            mirrorSent={prefs.mirrorSent}
            showMask={prefs.showMask}
            onToggleMirror={() => setPrefs({ mirrorSent: !prefs.mirrorSent })}
            variant={mode}
          />

          <section className="live__phrase-column" key={mode} aria-label="Frase">
            {camera && (
              <SignLookupPopover open={lookupOpen} onOpenChange={setLookupOpen} onOpenGuide={openGuide} />
            )}

            <PhraseDisplay
              text={text}
              pending={letterProgress(wordState, wordOptions)}
              alternative={alternative}
              status={readingStatus(analysis, minConfidence)}
              variant={mode}
              onClearAll={clearAll}
              onHowTo={(letter) => openGuide(letter)}
            />

            {!camera && (
              <div className="quick-phrases">
                <span className="label" id="quick-label">
                  Frases rápidas
                </span>
                <ul className="quick-phrases__list" aria-labelledby="quick-label">
                  {QUICK_PHRASES.map((phrase) => (
                    <li key={phrase}>
                      <button type="button" className="pill" onClick={() => edit((t) => insertText(t, phrase))}>
                        {phrase}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {!camera && <SignLookup variant="inline" inputRef={lookupInputRef} onOpenGuide={openGuide} />}

            {camera && actionBar}
          </section>
        </main>

        {!camera && actionBar}

        {undo !== null && (
          <div className="toast" role="status">
            Frase borrada
            <button
              type="button"
              className="pill"
              onClick={() => {
                edit(() => undo)
                setUndo(null)
              }}
            >
              Deshacer
            </button>
          </div>
        )}

        <DetailsSheet
          open={detailsOpen}
          onClose={() => setDetailsOpen(false)}
          analysis={analysis}
          receivedFps={fps}
          prefs={prefs}
          onPrefsChange={setPrefs}
          text={text}
          onOpenLab={onOpenLab}
          onOpenCapture={onOpenCapture}
          onOpenGuide={openGuide}
        />
      </div>

      {guide.route && (
        <SignGuide
          letter={guide.route.letter}
          onSelect={guide.select}
          onClose={guide.close}
          onWriteLetter={(letter) => {
            edit((t) => appendLetter(t, letter))
            guide.close()
          }}
          onPractice={() => {
            setPrefs({ mode: 'board' })
            guide.close()
          }}
        />
      )}
    </>
  )
}
