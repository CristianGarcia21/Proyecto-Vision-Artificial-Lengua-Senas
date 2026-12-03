import { config } from '../config'
import type { FrameAnalysis } from './types'

export type SocketStatus = 'connecting' | 'open' | 'closed' | 'error'

interface Handlers {
  onResult: (analysis: FrameAnalysis) => void
  onStatus: (status: SocketStatus) => void
}

/** Espera antes de reintentar la conexión: 2 s, 4 s, 8 s y luego 16 s como máximo. */
export function reconnectDelay(attempt: number): number {
  return Math.min(2000 * 2 ** attempt, 16000)
}

/**
 * Envía frames JPEG al backend por WebSocket y recibe el análisis de cada uno.
 * Si la conexión se cae sin que se haya llamado a `close()`, reintenta sola.
 */
export class RecognitionSocket {
  private socket: WebSocket | null = null
  private readonly handlers: Handlers
  private attempts = 0
  private retryTimer: number | null = null
  private closedByUser = false

  constructor(handlers: Handlers) {
    this.handlers = handlers
  }

  connect(): void {
    this.closedByUser = false
    this.open()
  }

  private open(): void {
    this.handlers.onStatus('connecting')
    const socket = new WebSocket(config.wsUrl('/ws/recognize'))
    socket.binaryType = 'arraybuffer'
    socket.onopen = () => {
      this.attempts = 0
      this.handlers.onStatus('open')
    }
    socket.onclose = () => {
      if (this.socket !== socket) return
      this.socket = null
      if (this.closedByUser) {
        this.handlers.onStatus('closed')
        return
      }
      this.handlers.onStatus('connecting')
      this.retryTimer = window.setTimeout(() => {
        this.retryTimer = null
        if (!this.closedByUser) this.open()
      }, reconnectDelay(this.attempts))
      this.attempts += 1
    }
    socket.onerror = () => this.handlers.onStatus('error')
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data as string) as FrameAnalysis | { error: string }
      if (!('error' in data)) this.handlers.onResult(data)
    }
    this.socket = socket
  }

  /** Solo envía si el canal está libre: así no se acumulan frames viejos en el navegador. */
  send(frame: Blob): boolean {
    const socket = this.socket
    if (!socket || socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 0) return false
    void frame.arrayBuffer().then((buffer) => socket.send(buffer))
    return true
  }

  close(): void {
    this.closedByUser = true
    if (this.retryTimer !== null) window.clearTimeout(this.retryTimer)
    this.retryTimer = null
    const socket = this.socket
    this.socket = null
    socket?.close()
    this.handlers.onStatus('closed')
  }
}
