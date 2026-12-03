import { useEffect, useRef, useState, type RefObject } from 'react'
import { RecognitionSocket, type SocketStatus } from '../../api/recognitionSocket'
import type { FrameAnalysis } from '../../api/types'
import { config } from '../../config'
import { captureFrame } from '../camera/captureFrame'

/**
 * Mientras `enabled` sea true, envía frames de la cámara al backend a `config.targetFps`
 * y expone el último análisis recibido.
 */
export function useLiveRecognition(
  videoRef: RefObject<HTMLVideoElement | null>,
  enabled: boolean,
  onAnalysis?: (analysis: FrameAnalysis) => void,
) {
  const [analysis, setAnalysis] = useState<FrameAnalysis | null>(null)
  const [status, setStatus] = useState<SocketStatus>('closed')
  const [fps, setFps] = useState(0)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  // Se guarda en una ref para no reconectar el WebSocket cada vez que cambie el callback.
  const onAnalysisRef = useRef(onAnalysis)
  useEffect(() => {
    onAnalysisRef.current = onAnalysis
  }, [onAnalysis])

  useEffect(() => {
    if (!enabled) return

    let received = 0
    const socket = new RecognitionSocket({
      onResult: (result) => {
        received += 1
        setAnalysis(result)
        onAnalysisRef.current?.(result)
      },
      onStatus: setStatus,
    })
    socket.connect()

    const sendTimer = window.setInterval(async () => {
      const video = videoRef.current
      if (!video) return
      canvasRef.current ??= document.createElement('canvas')
      const frame = await captureFrame(video, canvasRef.current, config.captureWidth, config.jpegQuality)
      if (frame) socket.send(frame)
    }, 1000 / config.targetFps)

    const fpsTimer = window.setInterval(() => {
      setFps(received)
      received = 0
    }, 1000)

    return () => {
      window.clearInterval(sendTimer)
      window.clearInterval(fpsTimer)
      socket.close()
      setAnalysis(null)
    }
  }, [enabled, videoRef])

  return { analysis, status, fps }
}
