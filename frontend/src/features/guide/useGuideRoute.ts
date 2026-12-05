import { useCallback, useEffect, useRef, useState } from 'react'
import { guideHash, parseGuideHash } from './guide'

/**
 * La guía vive en la dirección (`#/alfabeto` o `#/alfabeto/l`): se puede compartir el enlace a
 * una letra y el botón Atrás del navegador la cierra.
 */
export function useGuideRoute() {
  const [route, setRoute] = useState(() => parseGuideHash(window.location.hash))
  // Si la guía se abrió desde la app, cerrarla es volver atrás en el historial.
  const openedHere = useRef(false)
  // Al cerrar, el foco vuelve al botón que abrió la guía (la vista de atrás estuvo inerte).
  const opener = useRef<HTMLElement | null>(null)

  useEffect(() => {
    const onHashChange = () => setRoute(parseGuideHash(window.location.hash))
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    if (route !== null || !opener.current) return
    opener.current.focus()
    opener.current = null
  }, [route])

  const open = useCallback((letter: string | null = null) => {
    openedHere.current = true
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
    window.location.hash = guideHash(letter)
  }, [])

  /** Cambia la letra sin llenar el historial de entradas. */
  const select = useCallback((letter: string | null) => {
    window.history.replaceState(null, '', guideHash(letter))
    setRoute({ letter })
  }, [])

  const close = useCallback(() => {
    if (openedHere.current) {
      openedHere.current = false
      window.history.back()
    } else {
      window.history.replaceState(null, '', window.location.pathname + window.location.search)
      setRoute(null)
    }
  }, [])

  return { route, open, select, close }
}
