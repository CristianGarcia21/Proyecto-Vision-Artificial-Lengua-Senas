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
