import { useCallback, useState } from 'react'

/** Preferencias de la vista En vivo que se guardan entre visitas. */

export type ViewMode = 'board' | 'camera'

export interface Preferences {
  mode: ViewMode
  /** Si el frame que se envía al modelo va volteado (la vista previa siempre va en espejo). */
  mirrorSent: boolean
  showMask: boolean
  fps: number
  minConfidence: number
}

export const DEFAULT_PREFERENCES: Preferences = {
  mode: 'board',
  mirrorSent: false,
  showMask: false,
  fps: 10,
  minConfidence: 0.6,
}

const KEY = 'deletrea:prefs'

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max)

export function loadPreferences(storage: Pick<Storage, 'getItem'>): Preferences {
  try {
    const raw = storage.getItem(KEY)
    if (!raw) return DEFAULT_PREFERENCES
    const data: unknown = JSON.parse(raw)
    if (typeof data !== 'object' || data === null) return DEFAULT_PREFERENCES
    const saved = data as Record<string, unknown>
    const prefs = { ...DEFAULT_PREFERENCES }
    if (saved.mode === 'board' || saved.mode === 'camera') prefs.mode = saved.mode
    if (typeof saved.mirrorSent === 'boolean') prefs.mirrorSent = saved.mirrorSent
    if (typeof saved.showMask === 'boolean') prefs.showMask = saved.showMask
    if (typeof saved.fps === 'number' && Number.isFinite(saved.fps)) prefs.fps = clamp(saved.fps, 5, 15)
    if (typeof saved.minConfidence === 'number' && Number.isFinite(saved.minConfidence)) {
      prefs.minConfidence = clamp(saved.minConfidence, 0.3, 0.9)
    }
    return prefs
  } catch {
    return DEFAULT_PREFERENCES
  }
}

export function savePreferences(storage: Pick<Storage, 'setItem'>, prefs: Preferences): void {
  try {
    storage.setItem(KEY, JSON.stringify(prefs))
  } catch {
    // Sin almacenamiento (modo privado, cuota llena): la preferencia dura solo esta visita.
  }
}

function browserStorage(): Storage | null {
  try {
    return window.localStorage
  } catch {
    return null
  }
}

export function usePreferences(): [Preferences, (patch: Partial<Preferences>) => void] {
  const [prefs, setPrefs] = useState(() => {
    const storage = browserStorage()
    return storage ? loadPreferences(storage) : DEFAULT_PREFERENCES
  })

  const update = useCallback((patch: Partial<Preferences>) => {
    setPrefs((current) => {
      const next = { ...current, ...patch }
      const storage = browserStorage()
      if (storage) savePreferences(storage, next)
      return next
    })
  }, [])

  return [prefs, update]
}
