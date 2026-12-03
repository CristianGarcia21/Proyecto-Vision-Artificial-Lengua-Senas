import { useState } from 'react'
import { useWebcam } from '../camera/useWebcam'
import { DetectionOverlay } from './DetectionOverlay'
import { PredictionPanel } from './PredictionPanel'
import { useLiveRecognition } from './useLiveRecognition'
import { initialWordState, nextWordState } from './wordBuilder'

const WORD_OPTIONS = { stableFrames: 8, minConfidence: 0.6 }

export function LiveRecognitionPage() {
  const webcam = useWebcam()
  const [showMasks, setShowMasks] = useState(false)
  const [wordState, setWordState] = useState(initialWordState)
  const { analysis, status, fps } = useLiveRecognition(
    webcam.videoRef,
    webcam.status === 'active',
    { fps: 10, mirror: false },
    (result) => {
      const prediction = result.hands[0]?.prediction ?? null
      setWordState((state) => nextWordState(state, prediction, WORD_OPTIONS))
    },
  )

  return (
    <section className="live">
      <div className="toolbar">
        {webcam.status === 'active' ? (
          <button type="button" onClick={webcam.stop}>
            Detener cámara
          </button>
        ) : (
          <button type="button" onClick={webcam.start} disabled={webcam.status === 'starting'}>
            Iniciar cámara
          </button>
        )}
        <label>
          <input
            type="checkbox"
            checked={showMasks}
            onChange={(e) => setShowMasks(e.target.checked)}
          />
          Mostrar máscara
        </label>
        <span className={`badge badge-${status}`}>WebSocket: {status}</span>
        {webcam.error && <span className="error">{webcam.error}</span>}
      </div>

      <div className="stage">
        <div className="video-wrapper">
          <video ref={webcam.videoRef} muted playsInline />
          <DetectionOverlay analysis={analysis} showMask={showMasks} flip />
        </div>
        <PredictionPanel
          analysis={analysis}
          fps={fps}
          word={wordState.text}
          onClearWord={() => setWordState(initialWordState)}
        />
      </div>
    </section>
  )
}
