import { ALPHABET, isMotion } from './guide'
import { SignImage } from './SignImage'

/**
 * Tira con el dibujo de cada letra, siempre a la vista en Pizarra: sirve de chuleta para
 * practicar sin abrir la guía. Tocar una letra abre la guía en ella.
 */
export function SignStrip({ onOpenGuide }: { onOpenGuide: (letter: string) => void }) {
  return (
    <nav className="sign-strip" aria-label="Alfabeto de referencia">
      <ul className="sign-strip__list">
        {ALPHABET.map((letter) => (
          <li key={letter}>
            <button
              type="button"
              className="sign-strip__item"
              data-motion={isMotion(letter)}
              onClick={() => onOpenGuide(letter)}
              aria-label={`Letra ${letter}${isMotion(letter) ? ', con movimiento' : ''}: ver la seña`}
            >
              <span className="sign-strip__image">
                <SignImage letter={letter} alt="" lazy />
              </span>
              <span className="sign-strip__letter" aria-hidden="true">
                {letter}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </nav>
  )
}
