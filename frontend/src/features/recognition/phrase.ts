/**
 * Edición de la frase, sin dependencias de React. El texto interno guarda lo que llega del
 * modelo (mayúsculas); `toSentenceCase` es solo para mostrarlo y para la voz.
 */

/** Minúsculas con la primera letra en mayúscula (salta signos iniciales como ¿ o ¡). */
export function toSentenceCase(text: string): string {
  const lower = text.toLocaleLowerCase('es')
  const first = lower.search(/\p{L}/u)
  if (first === -1) return lower
  return lower.slice(0, first) + lower[first].toLocaleUpperCase('es') + lower.slice(first + 1)
}

/** Agrega un espacio, salvo al inicio o si ya hay uno al final. */
export function appendSpace(text: string): string {
  if (text === '' || text.endsWith(' ')) return text
  return `${text} `
}

/** Quita el último carácter. */
export function deleteLast(text: string): string {
  return text.slice(0, -1)
}

/** Frase rápida: reemplaza si no hay texto; si hay, se agrega separada por un espacio. */
export function insertText(text: string, addition: string): string {
  const trimmed = text.trimEnd()
  if (trimmed === '') return addition
  return `${trimmed} ${addition}`
}

/** Letra escrita a mano (las que tienen movimiento). */
export function appendLetter(text: string, letter: string): string {
  return text + letter
}
