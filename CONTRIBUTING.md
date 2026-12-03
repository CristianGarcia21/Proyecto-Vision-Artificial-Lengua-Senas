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

Tablero del proyecto en GitHub Projects, columnas por `Status`:

`Todo` → `In Progress` → `Done`

- Cada issue tiene **Frente** (A, B o Compartido) y **Día** (1 a 7).
- Al empezar un issue: asignártelo y moverlo a `In Progress`.
- Al mezclar el PR con `Closes #N`, el issue se cierra y pasa a `Done` solo.
- Vista recomendada: tablero agrupado por `Status` y filtrado por tu frente.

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
cd backend && ruff check src tests && ruff format --check src tests && pytest
# frontend
cd frontend && npm run lint && npm test && npm run build
```
