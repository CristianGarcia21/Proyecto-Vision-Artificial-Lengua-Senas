export interface DecodedMask {
  width: number
  height: number
  data: Uint8ClampedArray
}

/** Decodifica el PNG en base64 de una máscara a píxeles RGBA. */
export async function decodeMask(pngBase64: string): Promise<DecodedMask> {
  const blob = await (await fetch(`data:image/png;base64,${pngBase64}`)).blob()
  const bitmap = await createImageBitmap(blob)
  const canvas = document.createElement('canvas')
  canvas.width = bitmap.width
  canvas.height = bitmap.height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('El navegador no permite dibujar en canvas')
  context.drawImage(bitmap, 0, 0)
  bitmap.close()
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height)
  return { width: canvas.width, height: canvas.height, data }
}
