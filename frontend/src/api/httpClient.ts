import { config } from '../config'
import type { CaptureCount, Captures, FrameAnalysis, Health, SceneSegmentation, SegmentationComparison } from './types'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${config.apiBaseUrl}${path}`, init)
  if (!response.ok) {
    const detail = await response.text()
    throw new ApiError(response.status, detail || response.statusText)
  }
  return (await response.json()) as T
}

function postImage<T>(path: string, image: Blob): Promise<T> {
  const form = new FormData()
  form.append('file', image, 'image.jpg')
  return request<T>(path, { method: 'POST', body: form })
}

export const api = {
  health: () => request<Health>('/api/health'),
  analyze: (image: Blob) => postImage<FrameAnalysis>('/api/analyze', image),
  /** `reference`: método contra el que se mide el IoU; sin él, el backend usa el primero. */
  compareSegmentation: (image: Blob, reference?: string) =>
    postImage<SegmentationComparison>(
      reference
        ? `/api/segmentation/compare?reference=${encodeURIComponent(reference)}`
        : '/api/segmentation/compare',
      image,
    ),
  segmentScene: (image: Blob) => postImage<SceneSegmentation>('/api/scene/segment', image),
  captures: (person: string) => request<Captures>(`/api/captures/${encodeURIComponent(person)}`),
  saveCapture: (person: string, letter: string, image: Blob) =>
    postImage<CaptureCount>(`/api/captures/${encodeURIComponent(person)}/${letter}`, image),
  deleteLastCapture: (person: string, letter: string) =>
    request<CaptureCount>(`/api/captures/${encodeURIComponent(person)}/${letter}/last`, {
      method: 'DELETE',
    }),
}
