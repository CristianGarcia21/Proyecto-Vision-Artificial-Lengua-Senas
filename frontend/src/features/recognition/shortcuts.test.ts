import { describe, expect, it } from 'vitest'
import { shortcutFor } from './shortcuts'

const none = { ctrl: false, meta: false, alt: false }

describe('shortcutFor', () => {
  it('espacio, borrar y hablar', () => {
    expect(shortcutFor(' ', 'BODY', none)).toEqual({ kind: 'space' })
    expect(shortcutFor('Backspace', 'BODY', none)).toEqual({ kind: 'delete' })
    expect(shortcutFor('Enter', 'BODY', none)).toEqual({ kind: 'speak' })
  })

  it('letras con movimiento sin importar mayúsculas', () => {
    expect(shortcutFor('ñ', 'BODY', none)).toEqual({ kind: 'letter', letter: 'Ñ' })
    expect(shortcutFor('Z', 'BODY', none)).toEqual({ kind: 'letter', letter: 'Z' })
  })

  it('otras teclas no hacen nada', () => {
    expect(shortcutFor('a', 'BODY', none)).toBeNull()
  })

  it('se ignora con el foco en un botón o campo', () => {
    expect(shortcutFor(' ', 'BUTTON', none)).toBeNull()
    expect(shortcutFor('s', 'INPUT', none)).toBeNull()
  })

  it('se ignora con modificadores', () => {
    expect(shortcutFor('s', 'BODY', { ...none, ctrl: true })).toBeNull()
  })
})

describe('atajo de «¿Cómo era?»', () => {
  it('la barra inclinada abre la consulta de una seña', () => {
    expect(shortcutFor('/', 'BODY', none)).toEqual({ kind: 'lookup' })
  })

  it('no se dispara mientras se escribe en un campo', () => {
    expect(shortcutFor('/', 'INPUT', none)).toBeNull()
  })
})
