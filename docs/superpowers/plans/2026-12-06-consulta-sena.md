# «¿Cómo era?» Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consultar la seña de una letra sin salir de la vista En vivo: siempre visible en Pizarra, panel desplegable en Cámara.

**Architecture:** Lógica pura en `guide.ts` (`lookupLetter`) y en `shortcuts.ts` (tecla `/`), un componente `SignLookup` con variantes `inline` y `panel` que reutiliza `SignImage` (sacado de `SignGuide.tsx` a su propio archivo), e integración en `LiveRecognitionPage`.

**Tech Stack:** React 19, TypeScript, Vite, vitest (entorno node), oxlint, CSS con los tokens de `index.css`.

**Spec:** `docs/superpowers/specs/2026-12-06-consulta-sena-design.md`

## Global Constraints
- Solo tokens existentes de `index.css`; único acento `--accent`; sin bordes de 1 px salvo el anillo de los paneles de vidrio.
- Objetivos táctiles ≥ 44 px. Movimiento: panel 180 ms `--ease-out`, `scale(0.96)` + opacidad, `transform-origin` abajo a la derecha; con `prefers-reduced-motion`, solo opacidad.
- No pausa el reconocimiento, no usa `inert` ni fondo oscurecido.
- Sin librerías nuevas.

## Review Focus
1. Escribir en el campo no debe disparar Espacio/Borrar/letras de la barra (ya cubierto: `shortcutFor` ignora INPUT; se agrega prueba de `/`).
2. `/` mientras la guía está abierta no debe abrir nada (los atajos ya se apagan con la guía).
3. Ñ y tildes: `ñ` → Ñ, `á` → A (reutiliza `searchLetters`).
4. Clic fuera del panel lo cierra, pero no un clic en su propio botón (no debe cerrarse y reabrirse).
5. El foco vuelve al botón al cerrar el panel con Escape.

---

### Task 1: Lógica de consulta y atajo `/`

**Files:** Modify `frontend/src/features/guide/guide.ts`, `frontend/src/features/recognition/shortcuts.ts`; Test `guide.test.ts`, `shortcuts.test.ts`.

**Interfaces — Produces:**
- `type LookupResult = { status: 'empty' } | { status: 'found'; letter: string } | { status: 'none'; query: string }`
- `lookupLetter(query: string): LookupResult`
- `ShortcutAction` gana `{ kind: 'lookup' }` para la tecla `/`.

- [ ] Pruebas: `lookupLetter('')` y `'  '` → `{status:'empty'}`; `'l'` → found L; `'ñ'` → Ñ; `'á'` → A; `'7'` → `{status:'none', query:'7'}`; `shortcutFor('/', 'DIV', sin modificadores)` → `{kind:'lookup'}`; `shortcutFor('/', 'INPUT', …)` → `null`.
- [ ] Verlas fallar (`npx vitest run`), implementar, verlas pasar.

### Task 2: `SignImage` en su propio archivo

**Files:** Create `frontend/src/features/guide/SignImage.tsx`; Modify `SignGuide.tsx`.

- [ ] Mover `SignImage` tal cual, exportarlo e importarlo en `SignGuide`. `npx tsc -b` y `npx oxlint` en verde.

### Task 3: Componente `SignLookup` e integración

**Files:** Create `frontend/src/features/guide/SignLookup.tsx`; Modify `LiveRecognitionPage.tsx`, `index.css`.

**Interfaces — Consumes:** `lookupLetter`, `isMotion`, `SignImage`, `{kind:'lookup'}`.
- `SignLookup({ variant: 'inline' | 'panel', inputRef, onOpenGuide(letter) })`.
- En Pizarra: `<SignLookup variant="inline">` debajo de las frases rápidas. `/` enfoca su campo.
- En Cámara: píldora «¿Cómo era?» con la tecla `/` dibujada; abre `<SignLookup variant="panel">` sobre el panel de la frase. `/` lo abre y enfoca el campo; Escape, otro toque al botón o clic fuera lo cierran; el foco vuelve al botón.
- Estados: vacío, encontrado (dibujo, letra, nota, «Ver en la guía»), sin resultado.

- [ ] Implementar, `npx tsc -b`, `npx oxlint`, `npx vitest run`, `npx vite build` en verde.

### Task 4: Verificación en el navegador y revisión
- [ ] Playwright: capturas de Pizarra (escritorio y celular) y Cámara (panel abierto), sin errores de consola; comprobar `/`, Escape, clic fuera y que escribir «g» en el campo no agrega G a la frase.
- [ ] Revisión con web-design-guidelines; corregir lo que salga.
- [ ] Commit, PR `Closes #61`, tarjeta a In Review.
