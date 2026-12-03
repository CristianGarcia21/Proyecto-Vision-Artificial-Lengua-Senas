import { useCallback, useEffect, useState } from 'react'

/** Voz en español con la Web Speech API del navegador (spec §8). */

const normalize = (lang: string) => lang.toLowerCase().replace('_', '-')

/** Primero es-CO; si no hay, cualquier español; si no, null. */
export function pickVoice<V extends { lang: string }>(voices: readonly V[]): V | null {
  return (
    voices.find((v) => normalize(v.lang).startsWith('es-co')) ??
    voices.find((v) => normalize(v.lang).startsWith('es')) ??
    null
  )
}

export interface Speech {
  available: boolean
  speaking: boolean
  speak: (text: string) => void
  stop: () => void
}

export function useSpeech(): Speech {
  const synth = typeof window !== 'undefined' ? window.speechSynthesis : undefined
  const [voice, setVoice] = useState<SpeechSynthesisVoice | null>(null)
  const [speaking, setSpeaking] = useState(false)

  useEffect(() => {
    if (!synth) return
    // Las voces suelen cargar después del primer render: se vuelve a elegir con `voiceschanged`.
    const choose = () => setVoice(pickVoice(synth.getVoices()))
    choose()
    synth.addEventListener('voiceschanged', choose)
    return () => {
      synth.removeEventListener('voiceschanged', choose)
      synth.cancel()
    }
  }, [synth])

  const speak = useCallback(
    (text: string) => {
      if (!synth || !voice) return
      synth.cancel()
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.voice = voice
      utterance.lang = voice.lang
      utterance.rate = 0.95
      utterance.onstart = () => setSpeaking(true)
      utterance.onend = () => setSpeaking(false)
      utterance.onerror = () => setSpeaking(false)
      synth.speak(utterance)
    },
    [synth, voice],
  )

  const stop = useCallback(() => {
    synth?.cancel()
    setSpeaking(false)
  }, [synth])

  return { available: Boolean(synth && voice), speaking, speak, stop }
}
