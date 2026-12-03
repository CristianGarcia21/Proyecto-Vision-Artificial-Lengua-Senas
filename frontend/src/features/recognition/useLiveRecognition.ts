import { useEffect, useRef, useState, type RefObject } from 'react'
import { RecognitionSocket, type SocketStatus } from '../../api/recognitionSocket'
import type { FrameAnalysis } from '../../api/types'
import { config } from '../../config'
import { captureFrame } from '../camera/captureFrame'

export interface LiveRecognitionOptions {
  /** Frames por segundo que se envían al backend. */
  fps: number
  /** Voltear el frame antes de enviarlo. */
  mirror: boolean
}

/**
 * Mientras `enabled` sea true, envía frames de la cámara al backend y expone el último análisis.
 * Cambiar `fps` o `mirror` reinicia solo el envío, no la conexión.
 */
export function useLiveRecognition(
  videoRef: RefObject<HTMLVideoElement | null>,
  enabled: boolean,
  options: LiveRecognitionOptions,
  onAnalysis?: (analysis: FrameAnalysis) => void,
) {
  const [analysis, setAnalysis] = useState<FrameAnalysis | null>(null)
  const [status, setStatus] = useState<SocketStatus>('closed')
  const [fps, setFps] = useState(0)
  const [socket, setSocket] = useState<RecognitionSocket | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const receivedRef = useRef(0)
  // Se guarda en una ref para no reconectar el WebSocket cada vez que cambie el callback.
  const onAnalysisRef = useRef(onAnalysis)
  useEffect(() => {
    onAnalysisRef.current = onAnalysis
  }, [onAnalysis])

  useEffect(() => {
    if (!enabled) return

    const next = new RecognitionSocket({
      onResult: (result) => {
        receivedRef.current += 1
        setAnalysis(result)
        onAnalysisRef.current?.(result)
      },
      onStatus: setStatus,
    })
    next.connect()
    setSocket(next)

    const fpsTimer = window.setInterval(() => {
      setFps(receivedRef.current)
      receivedRef.current = 0
    }, 1000)

    return () => {
      window.clearInterval(fpsTimer)
      next.close()
      setSocket(null)
      setAnalysis(null)
    }
  }, [enabled])

  const { fps: targetFps, mirror } = options
  useEffect(() => {
    if (!socket) return
    const sendTimer = window.setInterval(async () => {
      const video = videoRef.current
      if (!video) return
      canvasRef.current ??= document.createElement('canvas')
      const frame = await captureFrame(
        video,
        canvasRef.current,
        config.captureWidth,
        config.jpegQuality,
        mirror,
      )
      if (frame) socket.send(frame)
    }, 1000 / targetFps)
    return () => window.clearInterval(sendTimer)
  }, [socket, targetFps, mirror, videoRef])

  return { analysis, status, fps }
}
