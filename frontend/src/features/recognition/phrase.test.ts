import { describe, expect, it } from 'vitest'
import { appendLetter, appendSpace, deleteLast, insertText, toSentenceCase } from './phrase'

describe('toSentenceCase', () => {
  it('pasa a minúsculas y pone mayúscula inicial', () => {
    expect(toSentenceCase('HOLA, ME LLAMO CAMI')).toBe('Hola, me llamo cami')
  })

  it('salta signos iniciales de pregunta y exclamación', () => {
    expect(toSentenceCase('¿ME PUEDE ESCRIBIR?')).toBe('¿Me puede escribir?')
  })

  it('texto vacío', () => {
    expect(toSentenceCase('')).toBe('')
  })
})

describe('edición', () => {
  it('appendSpace no agrega espacios al inicio ni dobles', () => {
    expect(appendSpace('')).toBe('')
    expect(appendSpace('HOLA ')).toBe('HOLA ')
    expect(appendSpace('HOLA')).toBe('HOLA ')
  })

  it('deleteLast quita el último carácter y tolera vacío', () => {
    expect(deleteLast('')).toBe('')
    expect(deleteLast('HOLA')).toBe('HOL')
  })

  it('insertText reemplaza si está vacío y si no agrega con un espacio', () => {
    expect(insertText('', 'Gracias')).toBe('Gracias')
    expect(insertText('   ', 'Gracias')).toBe('Gracias')
    expect(insertText('HOLA  ', 'Gracias')).toBe('HOLA Gracias')
  })

  it('appendLetter concatena sin espacio', () => {
    expect(appendLetter('CA', 'S')).toBe('CAS')
  })
})
