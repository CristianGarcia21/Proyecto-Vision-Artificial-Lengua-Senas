# Interfaz "Deletrea" (vista En vivo): plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Objetivo:** reemplazar la vista En vivo actual por la interfaz "Deletrea". Tiene dos vistas, Pizarra y Cámara; la letra se va llenando mientras se sostiene la seña; hay voz en español, letras manuales, frases rápidas y un panel Detalles para la exposición.

**Arquitectura:**
- Toda la lógica nueva va en módulos `.ts` puros con tests (vitest, entorno node): frase, preferencias, atajos de teclado, elección de voz y espera de reconexión.
- Los componentes React solo componen esos módulos.
- El backend y el contrato (`api/types.ts`) no cambian.

**Stack:** React 19, Vite 8, TypeScript 7, vitest y oxlint. Sin dependencias nuevas: CSS puro, Web Speech API y `localStorage`.

**Spec:** `docs/superpowers/specs/2026-12-03-interfaz-design.md`. Las secciones citadas como §N son de ese documento.

## Restricciones globales

- No se agregan dependencias a `package.json`.
- `api/types.ts` y el backend no se tocan.
- Hay un solo color de acento, `#2346FF`. Los tokens de color son exactamente los de §6.1.
- Letras: la frase usa **Atkinson Hyperlegible Next 700** y todo lo demás **Geist 400/500/600**, desde Google Fonts con `display=swap`.
- Ningún objetivo táctil mide menos de 44 px. Las letras manuales son de 48 px y los botones de la barra de 56 px.
- Toda transición declara propiedades exactas; nunca `transition: all`. Curvas: `--ease-out: cubic-bezier(0.23, 1, 0.32, 1)` y `--ease-drawer: cubic-bezier(0.32, 0.72, 0, 1)`.
- Los textos de la interfaz van en español, con los mismos textos de §5 y §8.
- Cada commit lleva solo la autoría del usuario, sin líneas de coautoría.
- Al terminar cada tarea deben pasar `npm run lint`, `npm test` y `npm run build`, desde `frontend/`.

## Puntos de atención en la revisión

1. **Las voces del navegador cargan tarde:** `speechSynthesis.getVoices()` suele devolver `[]` al principio. `useSpeech` tiene que volver a elegir la voz con el evento `voiceschanged`, y `pickVoice([])` devuelve `null` sin fallar (test en la tarea 5).
2. **El backend se cae a mitad de la sesión:** el socket se reconecta sin duplicar sockets ni temporizadores, y deja de reintentar al desmontar (test de `reconnectDelay` en la tarea 6; revisión del ciclo de vida en el código).
3. **Borrar mientras se sostiene la letra recién confirmada:** no debe volver a escribirse. `editText` conserva `lastCommitted` (test en la tarea 2).
4. **`localStorage` corrupto o no disponible:** en modo privado `getItem` puede lanzar error, o el JSON puede venir dañado. En ambos casos se usan los valores por defecto (tests en la tarea 3).
5. **Frase muy larga** (más de 120 caracteres o una palabra sin espacios): no debe desbordar la pantalla ni tapar la barra. Se usa `overflow-wrap: anywhere` y el área de la frase hace scroll interno con `max-height` (revisión manual en la tarea 10).

---

## Estructura de archivos

| Archivo | Acción | Qué hace |
|---|---|---|
| `frontend/index.html` | Modificar | Título "Deletrea" y fuentes |
| `frontend/src/index.css` | Reescribir | Tokens, píldoras, vidrio, transiciones y layout de las dos vistas |
| `frontend/src/features/recognition/wordBuilder.ts` | Modificar | Agrega `letterProgress` y `editText` |
| `frontend/src/features/recognition/phrase.ts` | Crear | Edición de texto pura y tipo oración |
| `frontend/src/features/recognition/preferences.ts` | Crear | Preferencias guardadas, puras más el hook `usePreferences` |
| `frontend/src/features/recognition/shortcuts.ts` | Crear | Tecla → acción |
| `frontend/src/features/recognition/useSpeech.ts` | Crear | `pickVoice`, puro, más el hook de voz |
| `frontend/src/api/recognitionSocket.ts` | Modificar | Reconexión con espera creciente |
| `frontend/src/features/camera/captureFrame.ts` | Modificar | Parámetro `mirror` |
| `frontend/src/features/recognition/useLiveRecognition.ts` | Modificar | FPS y espejo configurables, sin reconectar al cambiarlos |
| `frontend/src/features/recognition/CameraView.tsx` | Crear | Video, overlay, estado, voltear, panel de permiso |
| `frontend/src/features/recognition/DetectionOverlay.tsx` | Modificar | Esquinas blancas y máscara azul, sin texto |
| `frontend/src/features/recognition/PhraseDisplay.tsx` | Crear | Frase con la letra que se llena |
| `frontend/src/features/recognition/ActionBar.tsx` | Crear | Barra de acciones, variantes clara y oscura |
| `frontend/src/features/recognition/DetailsSheet.tsx` | Crear | Panel Detalles; reemplaza a `PredictionPanel.tsx` |
| `frontend/src/features/recognition/PredictionPanel.tsx` | Borrar | — |
| `frontend/src/features/recognition/LiveRecognitionPage.tsx` | Reescribir | Arma todo: modos, teclado, deshacer |
| `frontend/src/App.tsx` | Modificar | Sin encabezado propio; cambia entre En vivo y Laboratorio |

Tests: `*.test.ts` junto a cada módulo puro (`wordBuilder`, `phrase`, `preferences`, `shortcuts`, `useSpeech`, `recognitionSocket`).

---

### Tarea 1: tokens, fuentes y estilos base

**Archivos:** modificar `frontend/index.html`; reescribir `frontend/src/index.css`.

**Interfaces producidas** (clases CSS que usan las tareas siguientes):
- **Tokens** en `:root`: `--ink`, `--canvas`, `--muted`, `--fill`, `--fill-hover`, `--accent`, `--accent-ghost`, `--accent-on-dark`, `--camera`, `--danger`, `--ease-out`, `--ease-drawer`, con los valores de §6.1.
- `.pill` (fondo `--fill`, radio 999 px, 48 px de alto mínimo) y sus modificadores `.pill--primary` (fondo `--ink`, texto blanco, 56 px), `.pill--icon` (cuadrada) y `.pill--letter` (círculo de 48 px).
- `.glass-light` y `.glass-dark`, con los valores de §6.1 y el fallback para `prefers-reduced-transparency` de §9.
- Una regla para `button`: `transition: transform 140ms var(--ease-out), background-color 160ms ease`, `:active { transform: scale(0.97) }` y hover solo dentro de `@media (hover:hover) and (pointer:fine)`.
- `:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px }`.
- `.phrase` con la tipografía de la frase de §6.2 (`clamp(48px, 7vw, 96px)`, 700, interlineado 1.02, −0.035em, `overflow-wrap: anywhere`). El modificador `.phrase--camera` la deja en `clamp(40px, 5.5vw, 72px)`, interlineado 1.04 y −0.03em.
- Layout: `.live` (contenedor), `.live--board` y `.live--camera`, y el corte a < 900 px de §5.1.
- Se conservan las clases que usa `SegmentationLabPage.tsx`, adaptadas a los tokens nuevos sobre fondo claro.

- [ ] **Paso 1:** en `index.html`, cambiar el `<title>` a `Deletrea · Lengua de Señas Colombiana` y agregar los `<link>` de Google Fonts: `preconnect` y `css2?family=Geist:wght@400;500;600&family=Atkinson+Hyperlegible+Next:wght@500;700&display=swap`.
- [ ] **Paso 2:** reescribir `index.css` con los tokens y las clases de arriba. Cada clase que use la frase o la barra debe coincidir con los bocetos: radios 32/999, espaciado 8/12/14/18/24/40/56.
- [ ] **Paso 3:** ejecutar `npm run build` y `npm run lint`. Resultado esperado: sin errores.
- [ ] **Paso 4:** hacer commit con `git commit -m "feat(ui): tokens y estilos base del diseño Deletrea (#11)"`.

---

### Tarea 2: progreso de la letra y edición del texto en `wordBuilder`

**Archivos:** modificar `frontend/src/features/recognition/wordBuilder.ts` y `wordBuilder.test.ts`.

**Interfaces producidas:**
- `letterProgress(state: WordBuilderState, options: WordBuilderOptions): { letter: string; progress: number } | null`
  - Devuelve `null` si `candidate` es `null` o si `candidate === lastCommitted` (la letra ya se escribió).
  - Si no, `progress = Math.min(streak / options.stableFrames, 1)`.
- `editText(state: WordBuilderState, edit: (text: string) => string): WordBuilderState`
  - Devuelve el estado con `text` editado.
  - **Conserva** `candidate`, `streak` y `lastCommitted`.

- [ ] **Paso 1:** escribir los tests que fallan, en `wordBuilder.test.ts` (reusando `feed`, `a` y `b`):
```ts
it('progreso crece con los frames estables', () => {
  expect(letterProgress(feed([a]), options)).toEqual({ letter: 'A', progress: 1 / 3 })
  expect(letterProgress(feed([a, a]), options)?.progress).toBeCloseTo(2 / 3)
})
it('sin progreso cuando la letra ya se confirmó o no hay mano', () => {
  expect(letterProgress(feed([a, a, a]), options)).toBeNull()
  expect(letterProgress(feed([a, null]), options)).toBeNull()
})
it('editText no vuelve a escribir la letra sostenida', () => {
  const borrado = editText(feed([a, a, a]), (t) => t.slice(0, -1))
  expect(borrado.text).toBe('')
  expect(nextWordState(borrado, a, options).text).toBe('')
})
```
- [ ] **Paso 2:** ejecutar `npm test -- wordBuilder`. Resultado esperado: FALLA porque `letterProgress` y `editText` no existen.
- [ ] **Paso 3:** implementar las dos funciones en `wordBuilder.ts`.
- [ ] **Paso 4:** ejecutar `npm test -- wordBuilder`. Resultado esperado: PASA, con los tests anteriores también en verde.
- [ ] **Paso 5:** hacer commit con `git commit -m "feat(reconocimiento): progreso de la letra y edición del texto (#11)"`.

---

### Tarea 3: `phrase.ts` y `preferences.ts`

**Archivos:** crear `frontend/src/features/recognition/phrase.ts`, `phrase.test.ts`, `preferences.ts` y `preferences.test.ts`.

**Interfaces producidas, en `phrase.ts`:**
- `toSentenceCase(text: string): string`: pasa todo a minúsculas y pone en mayúscula la primera letra del texto (salta signos iniciales como `¿` o `¡`).
- `appendSpace(text: string): string`: agrega `' '`, salvo si el texto está vacío o ya termina en espacio.
- `deleteLast(text: string): string`: quita el último carácter.
- `insertText(text: string, addition: string): string`: si `text` está vacío o solo tiene espacios, devuelve `addition`. Si no, devuelve `text` (sin espacios al final) + `' '` + `addition`. Es la regla de las frases rápidas de §8.
- `appendLetter(text: string, letter: string): string`: concatena sin espacio (letras manuales G H J Ñ S Z).

**Interfaces producidas, en `preferences.ts`:**
- `type ViewMode = 'board' | 'camera'`
- `interface Preferences { mode: ViewMode; mirrorSent: boolean; showMask: boolean; fps: number; minConfidence: number }`
- `DEFAULT_PREFERENCES: Preferences = { mode: 'board', mirrorSent: false, showMask: false, fps: 10, minConfidence: 0.6 }`
- `loadPreferences(storage: Pick<Storage, 'getItem'>): Preferences`
  - Lee la clave `'deletrea:prefs'` y la combina con los valores por defecto.
  - Limita `fps` a 5–15 y `minConfidence` a 0,3–0,9.
  - Ante cualquier excepción o JSON inválido, devuelve los valores por defecto.
- `savePreferences(storage: Pick<Storage, 'setItem'>, prefs: Preferences): void`: ignora las excepciones.
- `usePreferences(): [Preferences, (patch: Partial<Preferences>) => void]`: usa `window.localStorage` y guarda en cada cambio.

- [ ] **Paso 1:** escribir los tests que fallan.
```ts
// phrase.test.ts
expect(toSentenceCase('HOLA, ME LLAMO CAMI')).toBe('Hola, me llamo cami')
expect(toSentenceCase('¿ME PUEDE ESCRIBIR?')).toBe('¿Me puede escribir?')
expect(toSentenceCase('')).toBe('')
expect(appendSpace('')).toBe('')
expect(appendSpace('HOLA ')).toBe('HOLA ')
expect(appendSpace('HOLA')).toBe('HOLA ')
expect(deleteLast('')).toBe('')
expect(insertText('', 'Gracias')).toBe('Gracias')
expect(insertText('HOLA  ', 'Gracias')).toBe('HOLA Gracias')
expect(appendLetter('CA', 'S')).toBe('CAS')
// preferences.test.ts
const storage = (value: string | null) => ({ getItem: () => value })
expect(loadPreferences(storage(null))).toEqual(DEFAULT_PREFERENCES)
expect(loadPreferences(storage('{roto'))).toEqual(DEFAULT_PREFERENCES)
expect(loadPreferences({ getItem: () => { throw new Error('privado') } })).toEqual(DEFAULT_PREFERENCES)
expect(loadPreferences(storage('{"mode":"camera","fps":99}'))).toEqual({ ...DEFAULT_PREFERENCES, mode: 'camera', fps: 15 })
expect(() => savePreferences({ setItem: () => { throw new Error('lleno') } }, DEFAULT_PREFERENCES)).not.toThrow()
```
- [ ] **Paso 2:** ejecutar `npm test -- phrase preferences`. Resultado esperado: FALLA porque los módulos no existen.
- [ ] **Paso 3:** implementar los dos módulos con las firmas de arriba.
- [ ] **Paso 4:** ejecutar `npm test`. Resultado esperado: PASA.
- [ ] **Paso 5:** hacer commit con `git commit -m "feat(reconocimiento): edición de la frase y preferencias guardadas (#11)"`.

---

### Tarea 4: atajos de teclado

**Archivos:** crear `frontend/src/features/recognition/shortcuts.ts` y `shortcuts.test.ts`.

**Interfaces producidas:**
- `type ShortcutAction = { kind: 'space' } | { kind: 'delete' } | { kind: 'speak' } | { kind: 'letter'; letter: string }`
- `MOTION_LETTERS = ['G', 'H', 'J', 'Ñ', 'S', 'Z'] as const` (también la usa `ActionBar`).
- `shortcutFor(key: string, targetTag: string, modifiers: { ctrl: boolean; meta: boolean; alt: boolean }): ShortcutAction | null`
  - Devuelve `null` si `targetTag` es `INPUT`, `TEXTAREA`, `SELECT` o `BUTTON` (§8), o si hay un modificador presionado.
  - Mapeo: `' '` → space, `'Backspace'` → delete, `'Enter'` → speak, y `g h j ñ s z` (sin importar mayúsculas) → la letra en mayúscula.

- [ ] **Paso 1:** escribir los tests que fallan:
```ts
const none = { ctrl: false, meta: false, alt: false }
expect(shortcutFor(' ', 'BODY', none)).toEqual({ kind: 'space' })
expect(shortcutFor('ñ', 'BODY', none)).toEqual({ kind: 'letter', letter: 'Ñ' })
expect(shortcutFor('a', 'BODY', none)).toBeNull()
expect(shortcutFor(' ', 'BUTTON', none)).toBeNull()
expect(shortcutFor('s', 'BODY', { ...none, ctrl: true })).toBeNull()
```
- [ ] **Paso 2:** ejecutar `npm test -- shortcuts`. Resultado esperado: FALLA.
- [ ] **Paso 3:** implementar `shortcuts.ts`.
- [ ] **Paso 4:** ejecutar `npm test -- shortcuts`. Resultado esperado: PASA.
- [ ] **Paso 5:** hacer commit con `git commit -m "feat(reconocimiento): atajos de teclado (#11)"`.

---

### Tarea 5: voz en español

**Archivos:** crear `frontend/src/features/recognition/useSpeech.ts` y `useSpeech.test.ts`.

**Interfaces producidas:**
- `pickVoice<V extends { lang: string }>(voices: readonly V[]): V | null`: la primera voz cuyo `lang` empiece por `es-CO` (sin importar mayúsculas ni el separador `_`); si no hay, la primera `es`; si tampoco, `null`.
- `useSpeech(): { available: boolean; speaking: boolean; speak: (text: string) => void; stop: () => void }`
  - `available` es `false` si no existe `window.speechSynthesis` o si `pickVoice` devuelve `null`.
  - Vuelve a elegir la voz con el evento `voiceschanged`.
  - `speak` cancela lo que se esté diciendo y dice `text` con la voz elegida, `lang` igual al de la voz y `rate` 0,95.
  - `speaking` se mantiene con `onstart`, `onend` y `onerror`.

- [ ] **Paso 1:** escribir los tests que fallan:
```ts
expect(pickVoice([])).toBeNull()
expect(pickVoice([{ lang: 'en-US' }, { lang: 'es-ES' }, { lang: 'es-CO' }])).toEqual({ lang: 'es-CO' })
expect(pickVoice([{ lang: 'en-US' }, { lang: 'es_MX' }])).toEqual({ lang: 'es_MX' })
expect(pickVoice([{ lang: 'en-US' }])).toBeNull()
```
- [ ] **Paso 2:** ejecutar `npm test -- useSpeech`. Resultado esperado: FALLA.
- [ ] **Paso 3:** implementar `pickVoice` y `useSpeech`. El hook no se prueba en node; se verifica a mano en la tarea 10.
- [ ] **Paso 4:** ejecutar `npm test -- useSpeech`. Resultado esperado: PASA.
- [ ] **Paso 5:** hacer commit con `git commit -m "feat(reconocimiento): voz en español con Web Speech API (#11)"`.

---

### Tarea 6: reconexión del socket, FPS configurable y espejo

**Archivos:** modificar `frontend/src/api/recognitionSocket.ts`, `frontend/src/features/camera/captureFrame.ts` y `frontend/src/features/recognition/useLiveRecognition.ts`. Test nuevo: `frontend/src/api/recognitionSocket.test.ts`.

**Interfaces producidas:**
- `reconnectDelay(attempt: number): number` en `recognitionSocket.ts`. Devuelve `Math.min(2000 * 2 ** attempt, 16000)`, es decir 2 s, 4 s, 8 s, 16 s, 16 s…
- `RecognitionSocket`:
  - si se cierra sin que se haya llamado a `close()`, reintenta conectar tras `reconnectDelay(intentos)` y pone el estado `'connecting'`;
  - en `onopen` reinicia el contador de intentos;
  - `close()` cancela el temporizador pendiente y no vuelve a reconectar.
- `captureFrame(video, canvas, width, quality, mirror = false)`: con `mirror`, dibuja con `ctx.setTransform(-1, 0, 0, 1, canvas.width, 0)` y después restaura la transformación.
- `useLiveRecognition(videoRef, enabled, options: { fps: number; mirror: boolean }, onAnalysis?)`
  - El socket depende solo de `enabled`.
  - El temporizador de envío está en **otro** `useEffect`, que depende de `options.fps` y `options.mirror`, para que cambiarlos no reconecte.
  - Devuelve lo mismo que hoy: `{ analysis, status, fps }`.
- Se borra `config.targetFps` de `config.ts`; su valor por defecto ahora es `DEFAULT_PREFERENCES.fps`.

- [ ] **Paso 1:** escribir el test que falla:
```ts
expect([0, 1, 2, 3, 4, 10].map(reconnectDelay)).toEqual([2000, 4000, 8000, 16000, 16000, 16000])
```
- [ ] **Paso 2:** ejecutar `npm test -- recognitionSocket`. Resultado esperado: FALLA.
- [ ] **Paso 3:** implementar `reconnectDelay` y la reconexión en `RecognitionSocket`.
- [ ] **Paso 4:** agregar `mirror` a `captureFrame` y separar los efectos de `useLiveRecognition` como se describe arriba.
- [ ] **Paso 5:** ejecutar `npm test`, `npm run lint` y `npm run build`. Resultado esperado: todo pasa. (Hasta la tarea 10, `LiveRecognitionPage` pasa `{ fps: 10, mirror: false }`.)
- [ ] **Paso 6:** hacer commit con `git commit -m "feat(reconocimiento): reconexión del socket, FPS configurable y espejo (#11)"`.

---

### Tarea 7: `CameraView` y overlay nuevo

**Archivos:** crear `frontend/src/features/recognition/CameraView.tsx`; modificar `DetectionOverlay.tsx`.

**Interfaces:**
- **Consume:** `useWebcam()` (hoy), `SocketStatus` y `FrameAnalysis`.
- **Produce:** `CameraView(props: { webcam: ReturnType<typeof useWebcam>; analysis: FrameAnalysis | null; socketStatus: SocketStatus; mirrorSent: boolean; showMask: boolean; onToggleMirror: () => void; variant: 'board' | 'camera' })`.

**Comportamiento** (§5.1, §5.2, §8 "Estados y mensajes"):
- Enciende la cámara al montar (`webcam.start()` en un efecto) y ya no tiene botón "Iniciar cámara".
- **Vista previa en espejo siempre:** `<video>` con `transform: scaleX(-1)`. El canvas del overlay lleva `scaleX(-1)` **solo si** `mirrorSent` es `false`, porque con espejo las cajas ya llegan volteadas desde el modelo.
- **Pastilla de estado**, en este orden de prioridad:
  - socket distinto de `'open'` → "Sin conexión" (punto `--muted`);
  - sin manos → "Sin mano" (punto gris);
  - con mano → "Mano detectada" (punto `--accent` con halo).
- Botón de voltear con `aria-label="Voltear cámara"`.
- **Si `webcam.status === 'error'`:** el video se reemplaza por un panel con "Necesitamos la cámara para leer tus señas" y el botón "Permitir cámara", que llama a `webcam.start`.
- **Variantes:**
  - `board`: radio 32 px, proporción 3:4 (4:3 en pantallas < 900 px), línea de ayuda debajo: "Pon la mano dentro del marco. La seña se escribe sola cuando la sostienes un momento."
  - `camera`: ocupa todo el fondo.
- **`DetectionOverlay`:**
  - dibuja solo las 4 esquinas de la caja, en blanco `#FFFFFF`, de 4 px de grosor, con brazos del 15 % del lado menor y extremos redondeados;
  - con `showMask`, la máscara va en `rgba(35,70,255,0.35)`: la máscara PNG se tiñe dibujándola con `globalCompositeOperation = 'source-in'` sobre un canvas auxiliar;
  - se quita la etiqueta de texto de la letra.

- [ ] **Paso 1:** implementar `CameraView` y los cambios de `DetectionOverlay`.
- [ ] **Paso 2:** ejecutar `npm run lint` y `npm run build`. Resultado esperado: sin errores.
- [ ] **Paso 3:** hacer commit con `git commit -m "feat(ui): vista de cámara con estados, espejo y overlay nuevo (#11)"`.

---

### Tarea 8: `PhraseDisplay` y `ActionBar`

**Archivos:** crear `frontend/src/features/recognition/PhraseDisplay.tsx` y `ActionBar.tsx`.

**Interfaces:**
- **Consume:** `toSentenceCase` (tarea 3), `letterProgress` (tarea 2), `MOTION_LETTERS` (tarea 4) y `useSpeech` (tarea 5).
- **Produce:**
  - `PhraseDisplay(props: { text: string; pending: { letter: string; progress: number } | null; alternative: string | null; status: 'no-hand' | 'low-confidence' | 'reading'; variant: 'board' | 'camera'; onClearAll: () => void })`
  - `ActionBar(props: { variant: 'board' | 'camera'; speech: ReturnType<typeof useSpeech>; canSpeak: boolean; onSpeak: () => void; onSpace: () => void; onDelete: () => void; onLetter: (letter: string) => void })`

**Comportamiento de `PhraseDisplay`** (§5.1, §7):
- Muestra la etiqueta "Estoy diciendo" y, a su derecha, el botón de texto **"Borrar todo"**, que llama a `onClearAll` y solo aparece si hay texto.
- **La frase:**
  - va en `<p className="phrase" aria-live="polite">` con el texto `toSentenceCase(text)`;
  - si hay `pending`, al final va un `<span aria-hidden="true">` con la letra en el caso que le toca (`toSentenceCase(text + letter).slice(-1)`, así sale en mayúscula si es la primera), color `--accent-ghost` (`rgba(255,255,255,0.22)` en `camera`) y una copia encima en `--accent` (`--accent-on-dark` en `camera`);
  - la copia lleva `style={{ clipPath: \`inset(${100 - progress * 100}% 0 0 0)\` }}` y `transition: clip-path 100ms linear`;
  - si la frase está vacía y no hay `pending`, se muestra el marcador "Tu frase aparecerá aquí" en `--muted`.
- **Candidata perdida** (`pending` pasa a `null` sin que el texto crezca): el `<span>` se mantiene 200 ms con la copia vaciándose (`transition: clip-path 200ms var(--ease-out)`) y después se quita.
- **Al confirmar una letra** (el texto crece en 1): el último carácter recibe por 160 ms la clase `.just-committed` (`scale(1.04) → 1`, `--ease-out`).
- **Texto agregado a mano:** entra con `opacity 0 → 1` y `translateY(4px) → 0` en 180 ms, aplicado con `@starting-style` a un `<span>` por inserción.
- **Línea de la candidata:**
  - `reading`: letra en `--accent` + "Sostén la seña para escribirla" + " · también podría ser **X**" si hay `alternative`;
  - `no-hand`: "Pon la mano dentro del marco";
  - `low-confidence`: "No reconozco la seña".
  - En la variante `camera` esta línea no se muestra.
- La frase tiene `max-height: 50vh` con scroll interno, que se desplaza solo hacia el final al crecer.

**Comportamiento de `ActionBar`** (§5.1, §7, §8):
- Lleva `role="toolbar"` y `aria-label="Acciones de la frase"`.
- **Botón principal:**
  - dice "Decir en voz alta";
  - si `speech.speaking`, cambia a "Detener" con 3 barras de onda (animación de `scaleY` de 600 ms en bucle, quieta con movimiento reducido) y llama a `speech.stop`;
  - se desactiva con `!speech.available || !canSpeak`;
  - si `!speech.available`, muestra debajo el aviso "Tu navegador no tiene voz en español".
- Después: Espacio, Borrar (solo icono, `aria-label="Borrar última letra"`), un separador, la etiqueta "Con movimiento" (solo en `board`) y las 6 letras.
- Variante `board`: `.glass-light` con `position: sticky; bottom: 0`. Variante `camera`: botón principal blanco y el resto en vidrio oscuro.

- [ ] **Paso 1:** implementar `PhraseDisplay` y `ActionBar`, con sus estilos en `index.css`.
- [ ] **Paso 2:** ejecutar `npm run lint` y `npm run build`. Resultado esperado: sin errores.
- [ ] **Paso 3:** hacer commit con `git commit -m "feat(ui): frase con letra que se llena y barra de acciones (#11)"`.

---

### Tarea 9: panel Detalles

**Archivos:** crear `frontend/src/features/recognition/DetailsSheet.tsx`; borrar `PredictionPanel.tsx`.

**Interfaces:**
- **Consume:** `Preferences` (tarea 3) y `FrameAnalysis`.
- **Produce:** `DetailsSheet(props: { open: boolean; onClose: () => void; analysis: FrameAnalysis | null; receivedFps: number; prefs: Preferences; onPrefsChange: (patch: Partial<Preferences>) => void; text: string; onOpenLab: () => void })`.

**Comportamiento** (§5.3, §7):
- Es un `<aside aria-label="Detalles">` fijo a la derecha, de 380 px de ancho (100 % en pantallas < 600 px), sin fondo oscurecido.
- **Animación:** entra con `translateX(100%) → 0` en 300 ms `--ease-drawer` y sale en 200 ms `--ease-out`. Usa `inert` cuando está cerrado.
- Se cierra con el botón de cerrar (`aria-label="Cerrar detalles"`) o con `Escape`.
- **Secciones, en orden:**
  1. **Confianza:** letra y porcentaje, más el `top_k` como barras horizontales (`<meter>` con estilo).
  2. **Rendimiento:** respuestas/s, latencia del modelo (ms) y frames descartados.
  3. **Ajustes:**
     - interruptor "Mostrar máscara de la mano";
     - deslizador "FPS objetivo", de 5 a 15 con paso 1;
     - deslizador "Umbral de confianza", de 0,3 a 0,9 con paso 0,05.

     Todos se aplican al momento con `onPrefsChange`.
  4. **Guía de letras:** cuadrícula con las 21 letras soportadas en Atkinson 700 de 28 px, y la nota "G, H, J, Ñ, S y Z tienen movimiento: escríbelas con los botones de abajo." (Decisión: sin imágenes, para no subir fotos del dataset al repo.)
  5. **Copiar texto:** usa `navigator.clipboard.writeText(toSentenceCase(text))` y avisa "Copiado" durante 2 s.
  6. **Laboratorio:** enlace "Laboratorio de segmentación", que llama a `onOpenLab`.

- [ ] **Paso 1:** implementar `DetailsSheet` y borrar `PredictionPanel.tsx`.
- [ ] **Paso 2:** ejecutar `npm run lint` y `npm run build`. Resultado esperado: sin errores.
- [ ] **Paso 3:** hacer commit con `git commit -m "feat(ui): panel Detalles para la exposición (#11)"`.

---

### Tarea 10: armar la página, verificar y abrir el PR

**Archivos:** reescribir `frontend/src/features/recognition/LiveRecognitionPage.tsx`; modificar `frontend/src/App.tsx`.

**Interfaces:**
- **Consume:** todo lo anterior.
- **Produce:** `LiveRecognitionPage(props: { onOpenLab: () => void })`. `App` mantiene el estado `view: 'live' | 'lab'`. El laboratorio tiene un enlace "Volver a Deletrea".

**Comportamiento:**
- **Encabezado:** "Deletrea", el control segmentado Pizarra | Cámara (`<nav aria-label="Modo de vista">` con dos botones y `aria-pressed`) y el botón "Detalles".
- **El modo** sale de `prefs.mode`. El cambio hace un fundido cruzado de 200 ms y **el mismo `<video>`** se mantiene montado: se cambia la clase del contenedor, no se desmonta.
- **Estado del texto:** `wordState` con `WORD_OPTIONS = { stableFrames: 8, minConfidence: prefs.minConfidence }`.
  - Las acciones manuales usan `editText` con `appendSpace`, `deleteLast`, `appendLetter` e `insertText`.
  - `pending = letterProgress(wordState, WORD_OPTIONS)`.
  - `alternative` es el segundo `top_k` si su confianza es ≥ 0,15.
  - `status`: sin manos → `no-hand`; `prediction.confidence < minConfidence` → `low-confidence`; si no, `reading`.
- **Frases rápidas** (solo en `board`): Hola · Gracias · No puedo hablar, uso señas · ¿Me puede escribir? · Necesito ayuda. Cada una llama a `insertText`.
- **Decir:** `speech.speak(toSentenceCase(text))`. `canSpeak` vale `text.trim() !== ''`.
- **Borrar todo:** guarda el texto anterior, lo vacía y muestra durante 5 s el aviso "Frase borrada · Deshacer" (con `role="status"`). Deshacer restaura el texto.
- **Teclado:** un listener `keydown` en `window` usa `shortcutFor(e.key, (e.target as HTMLElement).tagName, …)`. Cuando hay acción, ejecuta `preventDefault()` y la acción. El listener se quita al desmontar.
- **`App.tsx`:** se quitan el encabezado viejo y el texto de health. Si `api.health()` falla, se ignora: el estado "Sin conexión" ya lo muestra la cámara.

- [ ] **Paso 1:** reescribir `LiveRecognitionPage.tsx` y ajustar `App.tsx`.
- [ ] **Paso 2:** ejecutar `npm run lint`, `npm test` y `npm run build`. Resultado esperado: todo pasa.
- [ ] **Paso 3:** revisar el código y la interfaz con la skill **web-design-guidelines** sobre `frontend/src/features/recognition/` y `index.css`, y corregir lo que reporte.
- [ ] **Paso 4: verificación manual.** Levantar `docker compose up --build` (o el backend local más `npm run dev`), abrir `http://localhost:5173` y comprobar:
  - deletrear una letra estática llena la letra y la confirma;
  - Borrar justo después no la vuelve a escribir;
  - los botones G H J Ñ S Z, las frases rápidas, Espacio y los atajos de teclado funcionan;
  - "Decir en voz alta" habla en español y "Detener" la corta;
  - el cambio Pizarra ↔ Cámara no reinicia el video y la preferencia se mantiene al recargar;
  - al detener el backend aparece "Sin conexión" y al volver a levantarlo se reconecta solo;
  - al negar el permiso de la cámara aparece el panel "Permitir cámara";
  - el panel Detalles muestra máscara, confianza y métricas, y el FPS y el umbral cambian en vivo;
  - una frase de más de 120 caracteres no tapa la barra;
  - con movimiento reducido activado en el sistema, la letra se sigue llenando pero sin escalas.
- [ ] **Paso 5:** hacer commit con `git commit -m "feat(ui): vista En vivo Deletrea con modos Pizarra y Cámara (#11)"`.
- [ ] **Paso 6:** hacer push y abrir el PR contra `main` con "Closes #11", la checklist del template y capturas de las dos vistas. Al mergear, mover #11 a Done en el tablero.
