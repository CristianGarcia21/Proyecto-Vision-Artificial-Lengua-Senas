import { describe, expect, it } from 'vitest'
import { pickVoice } from './useSpeech'

describe('pickVoice', () => {
  it('sin voces devuelve null', () => {
    expect(pickVoice([])).toBeNull()
  })

  it('prefiere español de Colombia', () => {
    expect(pickVoice([{ lang: 'en-US' }, { lang: 'es-ES' }, { lang: 'es-CO' }])).toEqual({ lang: 'es-CO' })
  })

  it('si no hay es-CO, cualquier español (también con guion bajo)', () => {
    expect(pickVoice([{ lang: 'en-US' }, { lang: 'es_MX' }])).toEqual({ lang: 'es_MX' })
  })

  it('sin español devuelve null', () => {
    expect(pickVoice([{ lang: 'en-US' }])).toBeNull()
  })
})
