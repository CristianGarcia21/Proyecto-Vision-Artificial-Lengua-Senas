import { useState } from 'react'
import { signImageUrl } from './guide'

/** El dibujo del INSOR; si no se generó (no está en el repo), muestra la letra y cómo generarlo. */
export function SignImage({ letter, alt, lazy = false }: { letter: string; alt: string; lazy?: boolean }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <span className="sign-missing" role={alt ? 'img' : undefined} aria-label={alt || undefined}>
        <span className="sign-missing__letter" aria-hidden="true">
          {letter}
        </span>
        {alt && (
          <span className="sign-missing__hint">
            Falta el dibujo. Genéralo con <code translate="no">python scripts/alfabeto_insor.py</code>.
          </span>
        )}
      </span>
    )
  }
  return (
    <img
      src={signImageUrl(letter)}
      alt={alt}
      width={400}
      height={400}
      loading={lazy ? 'lazy' : undefined}
      onError={() => setFailed(true)}
    />
  )
}
