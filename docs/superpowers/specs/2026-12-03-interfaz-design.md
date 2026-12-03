# Diseño de la interfaz: vista En vivo ("Deletrea")

- **Fecha:** 2026-12-03
- **Estado:** aprobado (bocetos), pendiente de implementar
- **Issues:** #11 (vista en vivo). Lo cubre el frente B.
- **Bocetos:** lienzo "Bocetos interfaz LSC", con las pantallas *Pizarra* y *Cámara*.

## 1. Para qué y para quién

La app la usa una persona **muda** (oye, pero no habla) para comunicarse con alguien que **no sabe señas**. La persona deletrea con el alfabeto de la LSC frente a la cámara, la app arma la frase y la **lee en voz alta**. El oyente responde hablando. La conversación es **de ida solamente**: no hay reconocimiento de voz.

Es un proyecto académico. La misma pantalla se usa en la exposición, así que los datos técnicos (confianza, latencia, máscara) tienen que poder mostrarse, pero sin estorbar el uso normal.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**
- La frase es lo principal: grande y legible a 1–2 m, para el oyente al otro lado de la mesa.
- Escribir una letra se siente directo: se ve cómo progresa mientras se sostiene la seña y cómo se confirma.
- Se puede completar cualquier palabra, aunque el modelo no reconozca las 6 letras con movimiento.
- Las frases frecuentes cuestan un toque.
- Hay un modo de detalles técnicos para la exposición.

**No objetivos**
- Reconocimiento de voz del oyente, porque la conversación es solo de ida.
- Reconocer señas completas (palabras); solo se usa el alfabeto.
- Una versión móvil nativa. Es web y funciona en un portátil; en el celular debe verse bien, pero no es el objetivo.

**Antiobjetivos** (cosas que la harían fracasar aunque funcione):
- Que parezca una plantilla genérica de IA: tarjetas oscuras con borde, degradados, emojis, crema con serif.
- Que los datos técnicos compitan con la frase en la vista normal.
- Que se agreguen letras sin querer, o que no haya forma rápida de corregir.

## 3. Restricciones

- **Modelo:** reconoce 21 letras estáticas (A B C D E F I K L M N O P Q R T U V W X Y), con 90,2 % en validación. **G, H, J, Ñ, S y Z no se reconocen.**
- **Contrato con el backend sin cambios:** WebSocket `/ws/recognize` con `FrameAnalysis` (`frontend/src/api/types.ts`). La letra viene en mayúscula en `hands[0].prediction`.
- **Lógica de confirmación existente:** `wordBuilder.ts` (función pura). Una letra se confirma tras `stableFrames` frames seguidos con confianza ≥ `minConfidence`. Para repetir una letra ("LL") hay que retirar la mano un momento.
- **Stack:** React 19 + Vite + TypeScript, sin librerías de UI ni de animación. Se mantiene así: todo con CSS y la API del navegador.
- **Voz:** Web Speech API (`speechSynthesis`), en el navegador, sin servicios externos.
- **Plazo:** semana de entrega. Nada que no quepa en 2–3 días de frontend.

## 4. Enfoques considerados

| Enfoque | Qué es | Contras | Decisión |
|---|---|---|---|
| **A · Pizarra** | La frase gigante como protagonista; cámara vertical a un lado; barra de acciones flotante. | La cámara se ve más pequeña. | **Elegido como vista principal** |
| B · Frente a frente | Pantalla partida: la mitad de arriba volteada 180° para el oyente. | Solo sirve con una tablet acostada; en portátil la pantalla queda de espaldas al oyente. | Descartado |
| C · Subtítulo | Cámara a pantalla completa, frase como subtítulo abajo. | Se lee peor de lejos; los controles quedan sobre el video. | **Se conserva como modo secundario "Cámara"** |

El usuario eligió A, más un modo con la idea de C. El primer estilo visual (azul tinta con amarillo y tarjetas con borde) se rechazó por genérico y se rehízo con el sistema de la sección 6.

## 5. Estructura de la pantalla

### 5.1 Pizarra (por defecto)

```
┌──────────────────────────────────────────────────────────────────────┐
│ Deletrea                                [Pizarra|Cámara]  (Detalles) │
│                                                                      │
│ ┌────────────┐   Estoy diciendo                                      │
│ │            │   Hola, me llamo Cami▮l        ← la letra se llena     │
│ │  cámara    │   L Sostén la seña · también podría ser U             │
│ │   3:4      │                                                       │
│ │ ⌐¬ marco   │   Frases rápidas                                      │
│ │ ● Mano  ⇋  │   (Hola) (Gracias) (No puedo hablar…) (…)             │
│ └────────────┘                                                       │
│ Pon la mano dentro del marco…                                        │
│        ╭──────────────────────────────────────────────────────╮      │
│        │ [🔊 Decir en voz alta] (Espacio) (⌫) │ G H J Ñ S Z     │      │
│        ╰──────────────────────────────────────────────────────╯      │
└──────────────────────────────────────────────────────────────────────┘
```

- **Encabezado:** marca "Deletrea", el selector **Pizarra | Cámara** (control segmentado) y el botón **Detalles**.
- **Columna de la cámara** (`flex: 0 1 400px`):
  - video en proporción 3:4 con radio de 32 px;
  - esquinas del marco de la mano en blanco;
  - abajo, sobre vidrio difuminado, la pastilla de estado ("Mano detectada", "Sin mano", "Sin conexión") y el botón de **voltear cámara**;
  - debajo, una línea de ayuda.
- **Columna de la frase:**
  - etiqueta "Estoy diciendo";
  - la **frase** con `aria-live="polite"`;
  - la línea de la **letra candidata**: la letra en azul, "Sostén la seña para escribirla" y la segunda opción del `top_k` si su confianza es ≥ 0,15;
  - las **frases rápidas**.
- **Barra de acciones** fija abajo y centrada: píldora flotante de vidrio blanco con "Decir en voz alta" (principal, negro), Espacio, Borrar (solo icono, con `aria-label`), un separador y las letras G H J Ñ S Z con la etiqueta "Con movimiento".
- **En pantallas angostas** (< 900 px): la cámara pasa arriba en 4:3 y ancho completo, la frase baja a 56 px y la barra se reparte en dos filas.

### 5.2 Cámara (modo inmersivo)

- El video ocupa todo el fondo.
- El encabezado flota sobre vidrio oscuro.
- La frase va en un panel oscuro translúcido abajo, a 72 px. Debajo queda la misma barra de acciones con estilo oscuro: el botón principal en blanco y el resto en vidrio.
- Las frases rápidas no están en este modo, para no tapar el video.
- La elección de modo se guarda en `localStorage`.

### 5.3 Panel Detalles (para la exposición)

Hoja lateral que entra desde la derecha. No bloquea: no lleva fondo oscurecido y la cámara sigue funcionando. Contiene lo que pide #11:
- **Máscara de la mano:** interruptor que dibuja la máscara en azul semitransparente (`rgba(35,70,255,0.35)`), nunca en blanco.
- **Confianza:** la letra actual con su porcentaje y el `top_k` como barras horizontales.
- **Rendimiento:** latencia (`latency_ms`), frames descartados y FPS reales.
- **Ajustes:** FPS objetivo (5–15, por defecto 10) y umbral de confianza (0,3–0,9). Se aplican al momento.
- **Guía de letras:** cuadrícula con las 21 letras soportadas y una nota sobre las 6 con movimiento. Las imágenes de referencia salen de LSC70.
- **Copiar texto:** copia la frase al portapapeles y avisa "Copiado" durante 2 s.

## 6. Sistema visual

El estilo sale de principios sacados de productos sólidos, sin copiar su identidad:
- **Apple:** un solo color interactivo, la interfaz se hace a un lado, sin sombras en los controles, espaciado entre letras negativo en los textos grandes.
- **ElevenLabs:** el botón principal es una píldora negra (es un producto de voz como el nuestro).
- **Uber:** blanco y negro con píldoras, y texto grande y legible.

### 6.1 Colores (tokens CSS)

| Token | Valor | Uso |
|---|---|---|
| `--ink` | `#0B0B0C` | texto, botón principal |
| `--canvas` | `#FFFFFF` | fondo de Pizarra |
| `--muted` | `#5C5C62` | etiquetas, ayudas (5,9:1 sobre blanco) |
| `--fill` | `#F2F2F3` | píldoras secundarias |
| `--fill-hover` | `#E8E8EA` | hover de píldoras |
| `--accent` | `#2346FF` | **único color de acento**: letra en progreso, punto de estado, foco, máscara |
| `--accent-ghost` | `#D7DCFF` | letra candidata sin llenar (Pizarra) |
| `--accent-on-dark` | `#7D93FF` | letra que se llena en modo Cámara |
| `--camera` | `#17181B` | fondo del video |
| `--glass-light` | `rgba(255,255,255,0.72)` + `blur(20px) saturate(180%)` | barra de acciones en Pizarra |
| `--glass-dark` | `rgba(11,11,12,0.62)` + `blur(24px) saturate(160%)` | paneles del modo Cámara |
| `--danger` | `#D92D20` | solo en mensajes de error |

No se usa ningún otro color. Los estados se distinguen también por texto e icono, no solo por color.

### 6.2 Tipografía

- **Atkinson Hyperlegible Next** (700) solo para la **frase**. Es una letra diseñada por el Braille Institute para leerse bien, con I, l y 1 claramente distintas. Tiene sentido para lo que lee el oyente.
- **Geist** (400, 500, 600) para todo lo demás.
- Ambas se cargan desde Google Fonts con `display=swap`.

| Rol | Tamaño | Peso | Interlineado | Espaciado entre letras |
|---|---|---|---|---|
| Frase (Pizarra) | 96 px (`clamp(48px, 7vw, 96px)`) | 700 | 1.02 | −0.035em |
| Frase (Cámara) | 72 px (`clamp(40px, 5.5vw, 72px)`) | 700 | 1.04 | −0.03em |
| Botón principal | 17 px | 600 | — | 0 |
| Texto / botones | 15–16 px | 500 | 1.45 | 0 |
| Etiquetas | 14–15 px | 500 | — | 0 |

La frase se muestra en **tipo oración**: primera letra en mayúscula y el resto en minúscula, aunque el modelo entregue mayúsculas. Los datos internos no cambian; solo cambia cómo se ve y lo que se envía a la voz.

### 6.3 Forma y espacio

- Píldoras con `border-radius: 999px` en todo lo que se toca. Paneles grandes con 32 px de radio.
- Ningún objetivo táctil mide menos de 44 px: las letras son de 48 px y los botones de la barra de 56 px.
- Espaciado en múltiplos de 4: 8, 12, 14, 18, 24, 40 y 56.
- Sin bordes de 1 px en los contenedores. La separación se logra con espacio y con el fondo `--fill`. Solo los paneles de vidrio llevan un anillo de 1 px (`rgba(…,0.06–0.08)`).

## 7. Movimiento

Cada animación tiene un propósito; si no, no existe. Se usan transiciones CSS (interrumpibles) y no keyframes, salvo la animación de demostración de los bocetos.

```css
--ease-out: cubic-bezier(0.23, 1, 0.32, 1);
--ease-drawer: cubic-bezier(0.32, 0.72, 0, 1);
```

| Momento | Qué se mueve | Valores | Propósito |
|---|---|---|---|
| **Letra en progreso** | Se llena de abajo hacia arriba la letra candidata: un `clip-path: inset(X% 0 0 0)` sobre una copia en `--accent`. | X = `100 − 100 · streak / stableFrames`, con `transition: clip-path 100ms linear`. Lo controla `wordBuilder`, no un temporizador. | Dice cuánto falta para confirmar |
| **Letra confirmada** | La letra pasa de acento a tinta, con un leve `scale(1.04) → 1`. | 160 ms `--ease-out` | Confirma que se escribió |
| **Candidata perdida** | La copia de acento se vacía. | 200 ms `--ease-out` | Señala que se soltó la seña sin confirmar |
| **Frase rápida o letra manual** | El texto nuevo entra con `opacity 0 → 1` y `translateY(4px) → 0`. | 180 ms `--ease-out` | Muestra qué se agregó |
| **Botón presionado** | `scale(0.97)` en `:active`. | 140 ms `--ease-out` | Responde al toque |
| **Hover** | Fondo `--fill → --fill-hover`. | 160 ms `ease`, solo con `@media (hover:hover) and (pointer:fine)` | — |
| **Hablando** | El botón principal cambia a "Detener" con 3 barras de onda animadas (`scaleY`). | barras de 600 ms en bucle mientras `speechSynthesis.speaking` | Estado del sistema |
| **Cambio Pizarra ↔ Cámara** | Fundido cruzado del contenido; el video no se reinicia. | 200 ms `ease` | Evita un salto brusco |
| **Panel Detalles** | Entra desde la derecha (`translateX(100%) → 0`) y sale por el mismo lado. | Entrada 300 ms `--ease-drawer`; salida 200 ms `--ease-out` | Coherencia espacial |

**Sin animación:** borrar con el teclado, el espacio con el teclado, la línea de la letra candidata (cambia en cada frame, a 10 FPS) y las métricas.

**Movimiento reducido** (`prefers-reduced-motion: reduce`): se quitan escalas y desplazamientos. La letra en progreso se sigue llenando, porque es información, pero sin transición. Se mantienen los cambios de opacidad y color.

## 8. Comportamiento

- **Decir en voz alta:**
  - Se usa `speechSynthesis` con la primera voz cuyo `lang` empiece por `es-CO`; si no hay, cualquier `es-*`; si tampoco, el botón se desactiva y muestra el aviso "Tu navegador no tiene voz en español".
  - Se lee la frase completa en tipo oración.
  - Tocar el botón mientras habla lo detiene.
  - La frase no se borra al hablar. Se borra con **"Borrar todo"**, un botón de texto discreto (`--muted`, subrayado) a la derecha de la etiqueta "Estoy diciendo", lejos de la barra de acciones. Después de borrar aparece durante 5 s el aviso "Frase borrada · Deshacer".
- **Espacio y borrar:** agregan un espacio o quitan el último carácter del texto.
- **Letras con movimiento y frases rápidas:** escriben el carácter o la frase directamente. Una frase rápida reemplaza la frase si está vacía; si no, se agrega con un espacio delante.
- **Voltear cámara:**
  - La vista previa se muestra siempre en espejo, como un selfie, que es lo natural para quien se mira.
  - El botón decide si el frame que se **envía al modelo** va volteado o no. Por defecto no se voltea, porque LSC70 no está en espejo. Medido en validación: 88,3 % normal frente a 86,3 % en espejo; la N es la letra que más cae.
  - Sirve para personas zurdas o cámaras que ya entregan la imagen invertida.
  - Se guarda en `localStorage`.
- **Teclado:**
  - `Espacio` agrega un espacio;
  - `Retroceso` borra;
  - `Enter` habla;
  - `G H J Ñ S Z` escriben su letra.

  Los atajos se ignoran si el foco está en un campo de texto **o en un botón**, para que `Espacio` y `Enter` sigan activando el botón enfocado.

### Estados y mensajes

| Estado | Pastilla sobre la cámara | Comportamiento |
|---|---|---|
| Cámara sin permiso | — | El video se reemplaza por un panel: "Necesitamos la cámara para leer tus señas" y un botón "Permitir cámara". |
| Backend caído o socket cerrado | "Sin conexión" | Reintenta cada 2 s con espera creciente. Los botones manuales y la voz siguen funcionando. |
| Sin mano | "Sin mano" (punto gris) | La línea de la candidata dice "Pon la mano dentro del marco". |
| Mano con baja confianza | "Mano detectada" | La línea dice "No reconozco la seña"; no se llena nada. |
| Sin voz en español | — | El botón principal se desactiva y muestra el aviso. |

## 9. Accesibilidad

- La frase lleva `aria-live="polite"`. La letra candidata **no** se anuncia, porque cambia en cada frame.
- Todo lo que se toca es un `<button>` o un `<a>` real. Los botones de solo icono llevan `aria-label` y la barra de acciones es `role="toolbar"`.
- El foco se ve con `outline: 3px solid var(--accent); outline-offset: 2px`.
- Contraste mínimo de 4,5:1 en todo el texto. Se revisa con la skill web-design-guidelines antes de cerrar.
- Si el navegador pide menos transparencias (`prefers-reduced-transparency`), los vidrios se vuelven sólidos (`#FFFFFF` y `#0B0B0C`).

## 10. Cómo se arma con el código actual

- `index.css`: se reemplaza el tema actual por los tokens de la sección 6, las clases de píldora y vidrio, y las transiciones.
- `features/recognition/`:
  - `wordBuilder.ts`: se agrega `progress = streak / stableFrames` (función pura, con test).
  - `phrase.ts` (nuevo, puro, con tests): tipo oración, espacio, borrar, agregar texto manual o frase rápida.
  - `useSpeech.ts` (nuevo): elección de voz, hablar y detener, y estado `speaking`.
  - `LiveRecognitionPage.tsx`: modos Pizarra y Cámara y la estructura de la sección 5.
  - `PhraseDisplay.tsx` (nuevo): la frase y la letra que se llena.
  - `ActionBar.tsx` (nuevo): la barra de acciones con sus variantes clara y oscura.
  - `DetailsSheet.tsx` (nuevo): reemplaza a `PredictionPanel.tsx` (sus métricas se pasan aquí).
  - `DetectionOverlay.tsx`: esquinas del marco en blanco y máscara en azul.
- `features/camera/`: el volteo de imagen en `captureFrame.ts`.
- **Laboratorio de segmentación:** fuera de este diseño. Solo se le aplican los tokens nuevos para que no desentone, y se llega desde Detalles.

## 11. Lo que queda a criterio de quien lo construya

- Los iconos exactos, siempre de trazo de 1,8 px, `currentColor` y sin emojis.
- Las frases rápidas definitivas. Se proponen: Hola · Gracias · No puedo hablar, uso señas · ¿Me puede escribir? · Necesito ayuda.
- El mecanismo exacto de reintento del socket.
- El orden de las letras en la guía y las imágenes que se usan.

## Decisiones tomadas por Claude (para revisar)

- Las frases rápidas no aparecen en el modo Cámara.
- La frase se muestra en tipo oración.
- La segunda opción del `top_k` se muestra solo si su confianza es ≥ 0,15.
- "Borrar todo" va junto a la frase, con "Deshacer" durante 5 s, y no en la barra principal, para evitar borrados sin querer.
- El volteo de cámara afecta solo lo que se envía al modelo; la vista previa siempre está en espejo.
- Los atajos de teclado de la sección 8.
- Reintento del socket cada 2 s con espera creciente.
