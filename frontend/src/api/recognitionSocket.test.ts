import { describe, expect, it } from 'vitest'
import { reconnectDelay } from './recognitionSocket'

describe('reconnectDelay', () => {
  it('empieza en 2 s, se duplica y se queda en 16 s', () => {
    expect([0, 1, 2, 3, 4, 10].map(reconnectDelay)).toEqual([2000, 4000, 8000, 16000, 16000, 16000])
  })
})
