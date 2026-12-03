import { useEffect } from 'react'
import type { SocketStatus } from '../../api/recognitionSocket'
import type { FrameAnalysis } from '../../api/types'
import type { useWebcam } from '../camera/useWebcam'
import { DetectionOverlay } from './DetectionOverlay'
import { CameraIcon, FlipIcon } from './icons'

interface Props {
  webcam: ReturnType<typeof useWebcam>
  analysis: FrameAnalysis | null
  socketStatus: SocketStatus
  mirrorSent: boolean
  showMask: boolean
  onToggleMirror: () => void
  variant: 'board' | 'camera'
}

function statusOf(webcam: Props['webcam'], socketStatus: SocketStatus, analysis: FrameAnalysis | null) {
  if (webcam.status === 'starting' || webcam.status === 'idle') return { text: 'Iniciando cámara…', dot: '' }
  if (socketStatus !== 'open') return { text: 'Sin conexión · reintentando…', dot: 'status-dot--off' }
  if (!analysis?.hands.length) return { text: 'Sin mano', dot: '' }
  return { text: 'Mano detectada', dot: 'status-dot--on' }
}

/**
 * Video de la cámara con el marco de la mano, el estado y el botón de voltear.
 * La estructura es la misma en las dos variantes para que el <video> no se desmonte al cambiar
 * de modo (spec §5.2).
 */
export function CameraView({
  webcam,
  analysis,
  socketStatus,
  mirrorSent,
  showMask,
  onToggleMirror,
  variant,
}: Props) {
  const { start } = webcam
  useEffect(() => {
    void start()
  }, [start])

  const status = statusOf(webcam, socketStatus, analysis)
  const fullscreen = variant === 'camera'

  return (
    <div className={fullscreen ? 'camera-column camera-column--fullscreen' : 'camera-column'}>
      <div className={fullscreen ? 'camera camera--fullscreen' : 'camera camera--board'}>
        <video ref={webcam.videoRef} muted playsInline aria-label="Vista de la cámara" />
        {/* La vista previa va en espejo; si el frame enviado no va volteado, el dibujo se voltea. */}
        <DetectionOverlay analysis={analysis} showMask={showMask} flip={!mirrorSent} />

        {webcam.status === 'error' ? (
          <div className="camera__permission">
            <CameraIcon size={32} />
            <p>Necesitamos la cámara para leer tus señas</p>
            <button type="button" className="pill" onClick={() => void webcam.start()}>
              Permitir cámara
            </button>
          </div>
        ) : (
          <div className="camera__chrome">
            <span className="chip-dark" role="status">
              <span className={`status-dot ${status.dot}`} aria-hidden="true" />
              {status.text}
            </span>
            <button
              type="button"
              className="icon-button-dark"
              aria-label="Voltear cámara"
              aria-pressed={mirrorSent}
              onClick={onToggleMirror}
            >
              <FlipIcon />
            </button>
          </div>
        )}
      </div>
      {!fullscreen && (
        <p className="camera__hint">
          Pon la mano dentro del marco. La seña se escribe sola cuando la sostienes un momento.
        </p>
      )}
    </div>
  )
}
