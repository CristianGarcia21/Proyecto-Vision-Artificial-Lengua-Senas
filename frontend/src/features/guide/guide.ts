/** Lógica de la guía de señas (#38), sin React para poder probarla. */

export const ALPHABET = 'A B C D E F G H I J K L M N Ñ O P Q R S T U V W X Y Z'.split(' ')

/** Letras con movimiento: el modelo no las reconoce y se escriben con los botones. */
export const MOTION_LETTERS = ['G', 'H', 'J', 'Ñ', 'S', 'Z']

export const isMotion = (letter: string) => MOTION_LETTERS.includes(letter)

export type GuideFilter = 'all' | 'camera' | 'motion'

/** Nombre del PNG y de la dirección: la letra en minúscula, y "enie" para la Ñ. */
export const letterSlug = (letter: string) => (letter === 'Ñ' ? 'enie' : letter.toLowerCase())

export function letterFromSlug(slug: string): string | null {
  return ALPHABET.find((letter) => letterSlug(letter) === slug) ?? null
}

/** Dibujo del INSOR que genera scripts/alfabeto_insor.py (no se sube al repo). */
export const signImageUrl = (letter: string) => `/senas/${letterSlug(letter)}.png`

const GUIDE_PREFIX = '#/alfabeto'

export const guideHash = (letter: string | null) =>
  letter ? `${GUIDE_PREFIX}/${letterSlug(letter)}` : GUIDE_PREFIX

/** `#/alfabeto` → guía sin letra; `#/alfabeto/l` → guía en la L; otra dirección → null. */
export function parseGuideHash(hash: string): { letter: string | null } | null {
  if (hash !== GUIDE_PREFIX && !hash.startsWith(`${GUIDE_PREFIX}/`)) return null
  const slug = hash.slice(GUIDE_PREFIX.length + 1)
  return { letter: slug ? letterFromSlug(slug) : null }
}

/** Quita tildes (Á → A) pero conserva la Ñ, que es otra letra. */
function normalizeLetter(text: string): string {
  return text
    .trim()
    .toUpperCase()
    .normalize('NFC')
    .split('Ñ')
    .map((part) => part.normalize('NFD').replace(/[̀-ͯ]/g, ''))
    .join('Ñ')
}

export function searchLetters(query: string, filter: GuideFilter): string[] {
  const byFilter = ALPHABET.filter((letter) =>
    filter === 'all' ? true : filter === 'motion' ? isMotion(letter) : !isMotion(letter),
  )
  const q = normalizeLetter(query)
  return q ? byFilter.filter((letter) => letter === q) : byFilter
}

export type LookupResult =
  | { status: 'empty' }
  | { status: 'found'; letter: string }
  | { status: 'none'; query: string }

/** «¿Cómo era?» (#61): la letra que se escribió, sin tildes y distinguiendo la Ñ. */
export function lookupLetter(query: string): LookupResult {
  const q = query.trim()
  if (!q) return { status: 'empty' }
  const [letter] = searchLetters(q, 'all')
  return letter ? { status: 'found', letter } : { status: 'none', query: q }
}
