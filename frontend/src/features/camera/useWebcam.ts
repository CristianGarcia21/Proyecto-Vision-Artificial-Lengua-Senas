import { useCallback, useEffect, useRef, useState } from 'react'

export type WebcamStatus = 'idle' | 'starting' | 'active' | 'error'

/** Enciende la cámara web y la conecta a un elemento <video>. */
export function useWebcam() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  // Cada llamada a start/stop invalida las anteriores: si un getUserMedia pendiente termina
  // después de un stop (o de otro start), su stream se cierra en vez de quedar abierto.
  const requestRef = useRef(0)
  const [status, setStatus] = useState<WebcamStatus>('idle')
  const [error, setError] = useState<string | null>(null)

  const stop = useCallback(() => {
    requestRef.current += 1
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    setStatus('idle')
  }, [])

  const start = useCallback(async () => {
    if (streamRef.current) return
    const request = ++requestRef.current
    setStatus('starting')
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      if (request !== requestRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setStatus('active')
    } catch (err) {
      if (request !== requestRef.current) return
      setError(err instanceof Error ? err.message : 'No se pudo abrir la cámara')
      setStatus('error')
    }
  }, [])

  useEffect(() => stop, [stop])

  return { videoRef, status, error, start, stop }
}
