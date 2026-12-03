import { describe, expect, it } from 'vitest'
import { DEFAULT_PREFERENCES, loadPreferences, savePreferences } from './preferences'

const storage = (value: string | null) => ({ getItem: () => value })

describe('loadPreferences', () => {
  it('sin nada guardado devuelve los valores por defecto', () => {
    expect(loadPreferences(storage(null))).toEqual(DEFAULT_PREFERENCES)
  })

  it('JSON dañado devuelve los valores por defecto', () => {
    expect(loadPreferences(storage('{roto'))).toEqual(DEFAULT_PREFERENCES)
  })

  it('almacenamiento que lanza error devuelve los valores por defecto', () => {
    const throwing = {
      getItem: () => {
        throw new Error('privado')
      },
    }
    expect(loadPreferences(throwing)).toEqual(DEFAULT_PREFERENCES)
  })

  it('combina con los valores por defecto y limita los rangos', () => {
    expect(loadPreferences(storage('{"mode":"camera","fps":99}'))).toEqual({
      ...DEFAULT_PREFERENCES,
      mode: 'camera',
      fps: 15,
    })
    expect(loadPreferences(storage('{"minConfidence":0.1,"fps":1}'))).toEqual({
      ...DEFAULT_PREFERENCES,
      minConfidence: 0.3,
      fps: 5,
    })
  })

  it('ignora valores de tipo equivocado', () => {
    expect(loadPreferences(storage('{"mode":"otro","mirrorSent":"si","fps":"x"}'))).toEqual(
      DEFAULT_PREFERENCES,
    )
  })
})

describe('savePreferences', () => {
  it('no lanza si el almacenamiento falla', () => {
    const throwing = {
      setItem: () => {
        throw new Error('lleno')
      },
    }
    expect(() => savePreferences(throwing, DEFAULT_PREFERENCES)).not.toThrow()
  })
})
