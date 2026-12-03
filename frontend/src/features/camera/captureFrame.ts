/** Captura el frame actual del video, lo reduce a `width` píxeles de ancho y lo codifica en JPEG. */
export function captureFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  width: number,
  quality: number,
): Promise<Blob | null> {
  if (!video.videoWidth) return Promise.resolve(null)
  const scale = Math.min(1, width / video.videoWidth)
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality))
}
