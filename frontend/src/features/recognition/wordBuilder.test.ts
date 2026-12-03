import { describe, expect, it } from 'vitest'
import { initialWordState, nextWordState, type LetterReading } from './wordBuilder'

const options = { stableFrames: 3, minConfidence: 0.6 }

function feed(readings: (LetterReading | null)[]) {
  return readings.reduce((state, reading) => nextWordState(state, reading, options), initialWordState)
}

const a = { letter: 'A', confidence: 0.9 }
const b = { letter: 'B', confidence: 0.9 }

describe('nextWordState', () => {
  it('agrega una letra cuando se mantiene estable', () => {
    expect(feed([a, a, a]).text).toBe('A')
  })

  it('no agrega letras inestables', () => {
    expect(feed([a, b, a, b]).text).toBe('')
  })

  it('no repite la letra mientras la mano no se retire', () => {
    expect(feed([a, a, a, a, a, a]).text).toBe('A')
  })

  it('permite repetir la letra después de retirar la mano', () => {
    expect(feed([a, a, a, null, a, a, a]).text).toBe('AA')
  })

  it('ignora lecturas con baja confianza', () => {
    const weak = { letter: 'A', confidence: 0.2 }
    expect(feed([weak, weak, weak]).text).toBe('')
  })

  it('forma palabras', () => {
    expect(feed([a, a, a, b, b, b]).text).toBe('AB')
  })
})
