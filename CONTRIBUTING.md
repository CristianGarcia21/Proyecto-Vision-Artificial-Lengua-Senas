# Flujo de trabajo del equipo

El objetivo es que **los dos integrantes trabajen en paralelo sin bloquearse**. Para lograrlo:

1. El trabajo está dividido en dos **frentes** (*streams*) con dueño claro.
2. Los frentes se comunican solo mediante **contratos** fijos (puertos y DTOs).
3. Mientras un modelo real no existe, se usa su **adaptador falso**, así que nadie espera a nadie.

## Frentes

| Frente | Dueño | Qué incluye | Carpetas principales |
|---|---|---|---|
| **A · Visión de la mano** | Persona A | Datos de Roboflow, YOLO de la mano, HSV, K-means, segmentación semántica, instancias y panóptica | `infrastructure/detection/`, `infrastructure/segmentation/`, `training/` (detector y segmentación) |
| **B · Clasificación y app** | Persona B | Datos LSC70, CNN con transfer learning, inferencia asíncrona, frontend | `infrastructure/classification/`, `api/`, `frontend/`, `training/` (clasificador) |
| **Compartido** | Ambos | Integración final, evaluación, informe y presentación | `docs/` |

Cada frente toca **carpetas distintas**, así que los conflictos de merge son raros.

## Contratos (no se cambian sin avisar)

- `backend/src/lsc_vision/domain/ports.py`: interfaces que implementa cada adaptador.
- `backend/src/lsc_vision/api/schemas.py` ↔ `frontend/src/api/types.ts`: contrato de la API.

Si hay que cambiar un contrato: PR **separado y pequeño**, con etiqueta `contrato`, y aviso al
compañero antes de mezclarlo.

## Tablero

Tablero: https://github.com/users/CristianGarcia21/projects/4

Las tarjetas se arrastran entre columnas según su estado:

`Todo` → `In Progress` → `In Review` → `Done`

| Vista | Para qué |
|---|---|
| **Tablero** | Tarjetas de todo el equipo (sin épicas) |
| **Cristian · Frente B** / **jgarciarf2 · Frente A** | Solo tus tarjetas: tu día a día |
| **Épicas** | Avance de cada frente con la barra de sub-issues |
| **Tabla completa** | Todo en tabla, para ordenar y editar campos rápido |

Organización:

- **Épicas** (#28, #29, #30): una por frente. Sus sub-issues son los issues del frente.
- **Sub-issues**: los issues grandes están divididos en partes que se pueden hacer en paralelo
  (p. ej. #9 CNN → etapa 1, etapa 2, evaluación, segundo backbone).
- **Dependencias** ("bloqueado por"): marcan qué no se puede empezar hasta terminar otro.
  Si algo está bloqueado, avanza con el adaptador `fake` o toma otra tarjeta del mismo día.
- Campos: **Frente**, **Día** (1 a 7), **Prioridad** (P0 crítica, P1, P2) y **Tamaño** (S, M, L).
  Primero las P0 de tu día.

Ciclo de una tarjeta:

1. Arrástrala a `In Progress` al empezar (ya está asignada a su dueño).
2. Abre el PR con `Closes #N` y muévela a `In Review`.
3. Al mezclar el PR, el issue se cierra y la tarjeta pasa a `Done` sola.

## Ramas y commits

- `main` siempre funciona: CI en verde y la app levanta con Docker.
- Una rama por issue, creada desde `main` actualizado:
  - `feat/<n>-descripcion`: funcionalidad (p. ej. `feat/7-detector-yolo`)
  - `exp/<n>-descripcion`: experimento de ML
  - `fix/<n>-descripcion`: corrección
  - `docs/<n>-descripcion`: documentación
- Commits con [Conventional Commits](https://www.conventionalcommits.org/es/), en español:
  `feat(detector): agrega adaptador YOLO`, `fix(api): ...`, `docs: ...`, `test: ...`

```bash
git switch main && git pull
git switch -c feat/7-detector-yolo
# ... trabajo ...
git push -u origin feat/7-detector-yolo
gh pr create --fill
```

## Pull requests (sin bloquear al otro)

- PR pequeño, enlazado al issue (`Closes #N`), con la plantilla completa.
- **CI obligatorio:** lint y tests del backend y del frontend deben pasar.
- **Revisión asíncrona:** pide revisión al compañero, pero si el PR solo toca tu frente y el
  CI está en verde, puedes mezclarlo sin esperar. Los PR que cambian un **contrato**
  sí esperan la aprobación del otro.
- Mezclar con **Squash and merge** para mantener `main` limpio.
- Actualiza tu rama a menudo: `git pull --rebase origin main`.

## Datos y modelos

- **Nunca** subir datasets ni pesos al repositorio (`.gitignore` ya lo impide).
- Los pesos entrenados se comparten como *release* (ver `backend/training/README.md`):
  `gh release create models-v1 backend/models/*.pt` y `gh release download models-v1 --dir backend/models`.
- Cada experimento se documenta en un issue con la plantilla **Experimento ML**:
  hipótesis, configuración y métricas. Ese registro alimenta directamente el informe.

## Antes de abrir un PR

```bash
# backend
cd backend && ruff check src tests training && ruff format --check src tests training && pytest
# frontend
cd frontend && npm run lint && npm test && npm run build
```
