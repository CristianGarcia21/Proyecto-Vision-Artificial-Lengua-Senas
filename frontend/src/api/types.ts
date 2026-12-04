/**
 * Contrato con el backend. Refleja `backend/src/lsc_vision/api/schemas.py`.
 * Si cambias uno, cambia el otro en el mismo PR.
 */

export interface Box {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface LetterPrediction {
  letter: string
  confidence: number
  top_k: [string, number][]
}

export interface Mask {
  method: string
  coverage: number
  png_base64: string
}

export interface Hand {
  box: Box
  confidence: number
  prediction: LetterPrediction | null
  mask: Mask | null
}

export interface FrameAnalysis {
  width: number
  height: number
  hands: Hand[]
  latency_ms: number
  dropped_frames: number
}

export interface SegmentationComparison {
  box: Box | null
  reference: string
  masks: Mask[]
  iou_vs_reference: Record<string, number>
}

export interface SceneSegment {
  label: string
  kind: 'thing' | 'stuff'
  instance_id: number | null
  score: number | null
  mask: Mask
}

export interface SceneSegmentation {
  method: string
  segments: SceneSegment[]
}

/** Fotos propias del alfabeto (#19). */
export interface Captures {
  person: string
  letters: Record<string, number>
}

export interface CaptureCount {
  letter: string
  count: number
}

export interface Health {
  status: string
  version: string
  adapters: Record<string, unknown>
}
