import { config } from '../config'
import type { FrameAnalysis } from './types'

export type SocketStatus = 'connecting' | 'open' | 'closed' | 'error'

interface Handlers {
  onResult: (analysis: FrameAnalysis) => void
  onStatus: (status: SocketStatus) => void
}

/** Envía frames JPEG al backend por WebSocket y recibe el análisis de cada uno. */
export class RecognitionSocket {
  private socket: WebSocket | null = null
  private readonly handlers: Handlers

  constructor(handlers: Handlers) {
    this.handlers = handlers
  }

  connect(): void {
    this.handlers.onStatus('connecting')
    const socket = new WebSocket(config.wsUrl('/ws/recognize'))
    socket.binaryType = 'arraybuffer'
    socket.onopen = () => this.handlers.onStatus('open')
    socket.onclose = () => this.handlers.onStatus('closed')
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
    this.socket?.close()
    this.socket = null
  }
}
