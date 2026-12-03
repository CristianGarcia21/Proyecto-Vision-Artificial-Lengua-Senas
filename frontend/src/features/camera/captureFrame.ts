/**
 * Captura el frame actual del video, lo reduce a `width` píxeles de ancho y lo codifica en JPEG.
 * Con `mirror`, el frame se voltea horizontalmente antes de enviarlo al modelo.
 */
export function captureFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  width: number,
  quality: number,
  mirror = false,
): Promise<Blob | null> {
  if (!video.videoWidth) return Promise.resolve(null)
  const scale = Math.min(1, width / video.videoWidth)
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  const ctx = canvas.getContext('2d')
  if (ctx) {
    if (mirror) ctx.setTransform(-1, 0, 0, 1, canvas.width, 0)
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    ctx.setTransform(1, 0, 0, 1, 0, 0)
  }
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality))
}
