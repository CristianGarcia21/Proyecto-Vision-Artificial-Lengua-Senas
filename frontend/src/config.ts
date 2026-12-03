/** Configuración del frontend. Las rutas son relativas: el proxy (Vite o nginx) llega al backend. */
export const config = {
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL ?? '',
  wsUrl(path: string): string {
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
    return `${protocol}://${window.location.host}${path}`
  },
  /** Frames por segundo que se envían al backend en el modo en vivo. */
  targetFps: 10,
  /** Ancho al que se reduce cada frame antes de enviarlo (menos datos, menos latencia). */
  captureWidth: 640,
  jpegQuality: 0.7,
} as const
