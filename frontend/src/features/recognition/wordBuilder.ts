/**
 * Arma palabras a partir de las letras reconocidas frame a frame.
 *
 * Una letra se agrega solo si se mantiene estable durante `stableFrames` frames seguidos con
 * confianza suficiente. Para repetir una letra (p. ej. "LL") hay que retirar la mano un momento.
 * Es una función pura: fácil de probar y sin dependencias de React.
 */

export interface WordBuilderState {
  text: string
  candidate: string | null
  streak: number
  lastCommitted: string | null
}

export interface WordBuilderOptions {
  stableFrames: number
  minConfidence: number
}

export interface LetterReading {
  letter: string
  confidence: number
}

export const initialWordState: WordBuilderState = {
  text: '',
  candidate: null,
  streak: 0,
  lastCommitted: null,
}

export function nextWordState(
  state: WordBuilderState,
  reading: LetterReading | null,
  options: WordBuilderOptions,
): WordBuilderState {
  if (!reading || reading.confidence < options.minConfidence) {
    return { ...state, candidate: null, streak: 0, lastCommitted: null }
  }

  const streak = reading.letter === state.candidate ? state.streak + 1 : 1
  const shouldCommit = streak === options.stableFrames && reading.letter !== state.lastCommitted

  return {
    text: shouldCommit ? state.text + reading.letter : state.text,
    candidate: reading.letter,
    streak,
    lastCommitted: shouldCommit ? reading.letter : state.lastCommitted,
  }
}

/**
 * Cuánto falta para confirmar la letra que se está sosteniendo (0 a 1).
 * `null` si no hay candidata o si esa letra ya se escribió.
 */
export function letterProgress(
  state: WordBuilderState,
  options: WordBuilderOptions,
): { letter: string; progress: number } | null {
  if (state.candidate === null || state.candidate === state.lastCommitted) return null
  return { letter: state.candidate, progress: Math.min(state.streak / options.stableFrames, 1) }
}

/**
 * Edita el texto a mano (espacio, borrar, letras manuales). Conserva la racha y la última letra
 * confirmada para que borrar no vuelva a escribir la letra que se sigue sosteniendo.
 */
export function editText(state: WordBuilderState, edit: (text: string) => string): WordBuilderState {
  return { ...state, text: edit(state.text) }
}
