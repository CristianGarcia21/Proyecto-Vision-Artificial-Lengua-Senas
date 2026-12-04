/** Lógica de la sesión de fotos propias (#19), sin React para poder probarla. */

/** Las 21 letras estáticas que reconoce el modelo, en el orden en que se piden. */
export const CAPTURE_LETTERS = 'A B C D E F I K L M N O P Q R T U V W X Y'.split(' ')

export type Counts = Record<string, number>

/** Nombre de la carpeta de la persona: minúsculas, sin tildes ni espacios (lo valida el backend). */
export function toPersonSlug(name: string): string {
  return name
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .trim()
    .replace(/\s+/g, '-')
    .replace(/[^a-z0-9_-]/g, '')
    .replace(/^[-_]+/, '')
    .slice(0, 32)
}

/** La siguiente letra (después de `current`, dando la vuelta) que no llega a la meta. */
export function nextLetter(counts: Counts, current: string, target: number): string | null {
  const start = CAPTURE_LETTERS.indexOf(current)
  for (let step = 1; step <= CAPTURE_LETTERS.length; step++) {
    const letter = CAPTURE_LETTERS[(start + step) % CAPTURE_LETTERS.length]
    if ((counts[letter] ?? 0) < target) return letter
  }
  return null
}

export function completedLetters(counts: Counts, target: number): number {
  return CAPTURE_LETTERS.filter((l) => (counts[l] ?? 0) >= target).length
}

/** Dibujo de referencia generado por scripts/alfabeto_insor.py (no se sube al repo). */
export function senaUrl(letter: string): string {
  return `/senas/${letter.toLowerCase()}.png`
}
