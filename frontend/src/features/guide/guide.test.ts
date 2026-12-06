import { describe, expect, it } from 'vitest'
import {
  ALPHABET,
  MOTION_LETTERS,
  guideHash,
  isMotion,
  letterFromSlug,
  letterSlug,
  lookupLetter,
  parseGuideHash,
  searchLetters,
  signImageUrl,
} from './guide'

describe('alfabeto', () => {
  it('tiene las 27 letras de la LSC, con la Ñ después de la N', () => {
    expect(ALPHABET).toHaveLength(27)
    expect(ALPHABET.slice(13, 16)).toEqual(['N', 'Ñ', 'O'])
  })

  it('marca las 6 letras con movimiento', () => {
    expect(MOTION_LETTERS).toEqual(['G', 'H', 'J', 'Ñ', 'S', 'Z'])
    expect(isMotion('J')).toBe(true)
    expect(isMotion('L')).toBe(false)
  })
})

describe('letterSlug', () => {
  it('usa la letra en minúscula y "enie" para la Ñ, como los PNG del script', () => {
    expect(letterSlug('L')).toBe('l')
    expect(letterSlug('Ñ')).toBe('enie')
    expect(signImageUrl('Ñ')).toBe('/senas/enie.png')
  })

  it('vuelve de la dirección a la letra', () => {
    expect(letterFromSlug('enie')).toBe('Ñ')
    expect(letterFromSlug('l')).toBe('L')
    expect(letterFromSlug('ll')).toBeNull()
  })
})

describe('parseGuideHash', () => {
  it('reconoce la guía sin letra', () => {
    expect(parseGuideHash('#/alfabeto')).toEqual({ letter: null })
  })

  it('reconoce la guía con una letra', () => {
    expect(parseGuideHash('#/alfabeto/enie')).toEqual({ letter: 'Ñ' })
  })

  it('ignora otras direcciones y letras que no existen', () => {
    expect(parseGuideHash('')).toBeNull()
    expect(parseGuideHash('#/captura')).toBeNull()
    expect(parseGuideHash('#/alfabeto/xx')).toEqual({ letter: null })
  })

  it('es la inversa de guideHash', () => {
    expect(parseGuideHash(guideHash('Ñ'))).toEqual({ letter: 'Ñ' })
    expect(guideHash(null)).toBe('#/alfabeto')
  })
})

describe('searchLetters', () => {
  it('sin búsqueda muestra todas las letras del filtro', () => {
    expect(searchLetters('', 'all')).toEqual(ALPHABET)
    expect(searchLetters('', 'motion')).toEqual(MOTION_LETTERS)
    expect(searchLetters('', 'camera')).toHaveLength(21)
  })

  it('encuentra la letra escrita, sin importar mayúsculas, espacios o tildes', () => {
    expect(searchLetters(' l ', 'all')).toEqual(['L'])
    expect(searchLetters('á', 'all')).toEqual(['A'])
  })

  it('distingue la Ñ de la N', () => {
    expect(searchLetters('ñ', 'all')).toEqual(['Ñ'])
    expect(searchLetters('n', 'all')).toEqual(['N'])
  })

  it('respeta el filtro al buscar', () => {
    expect(searchLetters('g', 'camera')).toEqual([])
  })

  it('no encuentra nada con texto que no es una letra', () => {
    expect(searchLetters('7', 'all')).toEqual([])
    expect(searchLetters('hola', 'all')).toEqual([])
  })
})

describe('lookupLetter', () => {
  it('sin texto queda vacío', () => {
    expect(lookupLetter('')).toEqual({ status: 'empty' })
    expect(lookupLetter('  ')).toEqual({ status: 'empty' })
  })

  it('encuentra la letra sin importar mayúsculas, tildes ni la Ñ', () => {
    expect(lookupLetter('l')).toEqual({ status: 'found', letter: 'L' })
    expect(lookupLetter('ñ')).toEqual({ status: 'found', letter: 'Ñ' })
    expect(lookupLetter('á')).toEqual({ status: 'found', letter: 'A' })
  })

  it('avisa cuando no es una letra', () => {
    expect(lookupLetter('7')).toEqual({ status: 'none', query: '7' })
    expect(lookupLetter(' 7 ')).toEqual({ status: 'none', query: '7' })
  })
})
