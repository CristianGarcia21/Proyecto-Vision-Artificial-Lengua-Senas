import { describe, expect, it } from 'vitest'
import {
  editText,
  initialWordState,
  letterProgress,
  nextWordState,
  type LetterReading,
} from './wordBuilder'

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

describe('letterProgress', () => {
  it('progreso crece con los frames estables', () => {
    expect(letterProgress(feed([a]), options)).toEqual({ letter: 'A', progress: 1 / 3 })
    expect(letterProgress(feed([a, a]), options)?.progress).toBeCloseTo(2 / 3)
  })

  it('sin progreso cuando la letra ya se confirmó o no hay mano', () => {
    expect(letterProgress(feed([a, a, a]), options)).toBeNull()
    expect(letterProgress(feed([a, null]), options)).toBeNull()
  })
})

describe('editText', () => {
  it('editText no vuelve a escribir la letra sostenida', () => {
    const borrado = editText(feed([a, a, a]), (t) => t.slice(0, -1))
    expect(borrado.text).toBe('')
    expect(nextWordState(borrado, a, options).text).toBe('')
  })
})
