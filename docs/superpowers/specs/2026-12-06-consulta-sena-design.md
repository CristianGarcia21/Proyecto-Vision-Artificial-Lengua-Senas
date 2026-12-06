# Consulta rápida de una seña en la vista En vivo ("¿Cómo era?")

## Para qué
Si a quien deletrea se le olvida una letra, puede escribirla y ver su seña **sin salir de la vista
En vivo**: la cámara sigue leyendo, así que copia el dibujo frente a ella. La guía del #38 ya
muestra todas las señas, pero es una capa que tapa la pantalla y pausa el reconocimiento: sirve
para estudiar, no para recordar a mitad de una palabra.

## Objetivos, no objetivos y antiobjetivos
- **Objetivo:** escribir una letra y ver su dibujo, su nombre y si la lee la cámara, en un
  toque o menos.
- **No objetivo:** reemplazar la guía; dibujos nuevos; buscar palabras.
- **Antiobjetivos:** que tape la cámara, que pause el reconocimiento o que robe los atajos de
  teclado de la vista cuando no se está escribiendo en él.

## Enfoques
- **Dónde vive (decidido por Cristian):** **A, siempre visible** en la columna de la frase en
  modo **Pizarra**; **B, desplegable** desde un botón en modo **Cámara**, donde no hay espacio.
- **Cómo se construye (una sola forma sensata):** un componente `SignLookup` con dos variantes,
  que reutiliza la búsqueda (`searchLetters`) y el dibujo (`SignImage`) de la guía. Hacer otra
  búsqueda u otro set de imágenes duplicaría lo que ya existe.

## Diseño
```
Pizarra (A), debajo de las frases rápidas
┌──────────────────────────────────────────────┐
│ ¿Cómo era?                                   │
│ ┌──────────────┐   ┌────────┐  L             │
│ │ 🔍 [ l     ] │   │  ✋    │  La lee la     │
│ └──────────────┘   │ dibujo │  cámara        │
│                    └────────┘  Ver en la guía│
└──────────────────────────────────────────────┘

Cámara (B): píldora «¿Cómo era?» en el panel de la frase; el panel sale hacia arriba
desde el botón, sobre vidrio oscuro, sin oscurecer el fondo.
```
- **Campo de una letra:** el resultado aparece al escribir, sin botón de buscar (principio de
  Algolia). Quita tildes y distingue la Ñ, igual que la guía.
- **Resultado:** el dibujo del INSOR (cuadrado, fondo `--fill`, radio de 24 px), la letra
  grande en Geist 600 y una nota: «La lee la cámara» o «Con movimiento: escríbela con el botón
  «J»». Enlace «Ver en la guía», que abre esa letra en la guía del #38.
- **Estados:** vacío («Escribe una letra y te muestro la seña»); sin resultado («No hay ninguna
  letra «7»»); sin dibujo generado (la letra y cómo generarlo, como en la guía).
- **Sistema visual de Deletrea:** solo los tokens existentes y un único acento (`--accent`) en
  el foco; sin bordes de 1 px salvo el anillo de los paneles de vidrio; objetivos táctiles de
  44 px o más.
- **Panel B:** no modal (sin fondo, sin `inert`); se abre con el botón o con la tecla `/`, y el
  atajo se muestra como tecla dibujada (principio de Raycast). Se cierra con Escape, con otro
  toque al botón o al hacer clic fuera. El foco va al campo al abrir y vuelve al botón al cerrar.
- **Movimiento:** el panel B entra desde su botón (`transform-origin` abajo a la derecha),
  `scale(0.96)` y opacidad, 180 ms con `--ease-out`; con movimiento reducido, solo opacidad. El
  cambio de dibujo al escribir no se anima: pasa muchas veces.
- **Atajos:** mientras el foco está en el campo, las teclas escriben ahí y no disparan Espacio,
  Borrar ni las letras de la barra.
- **Accesibilidad:** campo con etiqueta; resultado en `aria-live="polite"`; texto alternativo
  del dibujo; navegable con teclado.

## A criterio de quien lo construya
Tamaño exacto del dibujo en cada pantalla, el texto del estado vacío y la disposición en
celulares (en A, el dibujo baja debajo del campo).
