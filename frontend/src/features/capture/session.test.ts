import { describe, expect, it } from 'vitest'
import { CAPTURE_LETTERS, completedLetters, nextLetter, senaUrl, toPersonSlug } from './session'

const counts = (filled: Record<string, number> = {}) =>
  Object.fromEntries(CAPTURE_LETTERS.map((l) => [l, filled[l] ?? 0]))

describe('toPersonSlug', () => {
  it('pasa el nombre a minúsculas sin tildes ni espacios', () => {
    expect(toPersonSlug('  José Ñañez ')).toBe('jose-nanez')
  })

  it('quita símbolos y guiones al inicio', () => {
    expect(toPersonSlug('-¡Ana!/../')).toBe('ana')
  })

  it('corta a 32 caracteres', () => {
    expect(toPersonSlug('a'.repeat(40))).toHaveLength(32)
  })
})

describe('nextLetter', () => {
  it('pasa a la siguiente letra que aún no llega a la meta', () => {
    expect(nextLetter(counts({ B: 5 }), 'A', 5)).toBe('C')
  })

  it('vuelve al inicio cuando llega al final', () => {
    expect(nextLetter(counts({ Y: 5 }), 'Y', 5)).toBe('A')
  })

  it('devuelve null cuando todas están completas', () => {
    const all = Object.fromEntries(CAPTURE_LETTERS.map((l) => [l, 5]))
    expect(nextLetter(all, 'C', 5)).toBeNull()
  })

  it('puede quedarse en la misma letra si es la única que falta', () => {
    const all = Object.fromEntries(CAPTURE_LETTERS.map((l) => [l, l === 'M' ? 2 : 5]))
    expect(nextLetter(all, 'M', 5)).toBe('M')
  })
})

it('completedLetters cuenta las letras que llegaron a la meta', () => {
  expect(completedLetters(counts({ A: 5, B: 7, C: 4 }), 5)).toBe(2)
})

it('senaUrl usa el archivo en minúscula de public/senas', () => {
  expect(senaUrl('K')).toBe('/senas/k.png')
})
