/** Atajos de teclado de la vista En vivo (spec §8). */

/** Letras de la LSC con movimiento: el modelo no las reconoce, se escriben a mano. */
export const MOTION_LETTERS = ['G', 'H', 'J', 'Ñ', 'S', 'Z'] as const

export type ShortcutAction =
  | { kind: 'space' }
  | { kind: 'delete' }
  | { kind: 'speak' }
  | { kind: 'letter'; letter: string }
  | { kind: 'lookup' }

const IGNORED_TARGETS = new Set(['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'])

export function shortcutFor(
  key: string,
  targetTag: string,
  modifiers: { ctrl: boolean; meta: boolean; alt: boolean },
): ShortcutAction | null {
  if (IGNORED_TARGETS.has(targetTag) || modifiers.ctrl || modifiers.meta || modifiers.alt) return null
  if (key === ' ') return { kind: 'space' }
  if (key === 'Backspace') return { kind: 'delete' }
  if (key === 'Enter') return { kind: 'speak' }
  if (key === '/') return { kind: 'lookup' } // «¿Cómo era?» (#61)
  const letter = key.toLocaleUpperCase('es')
  if ((MOTION_LETTERS as readonly string[]).includes(letter)) return { kind: 'letter', letter }
  return null
}
