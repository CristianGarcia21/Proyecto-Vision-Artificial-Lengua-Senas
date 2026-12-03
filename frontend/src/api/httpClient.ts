import { config } from '../config'
import type { FrameAnalysis, Health, SceneSegmentation, SegmentationComparison } from './types'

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
  compareSegmentation: (image: Blob) =>
    postImage<SegmentationComparison>('/api/segmentation/compare', image),
  segmentScene: (image: Blob) => postImage<SceneSegmentation>('/api/scene/segment', image),
}
