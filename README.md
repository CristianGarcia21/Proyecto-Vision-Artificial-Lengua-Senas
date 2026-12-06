# Proyecto Visión Artificial · Lengua de Señas Colombiana (LSC)

Reconocedor del **alfabeto dactilológico de la Lengua de Señas Colombiana** con la cámara web.
Detecta la mano, reconoce la letra, arma palabras y permite comparar distintos métodos de
segmentación de la mano.

> Alcance: letras **estáticas** del alfabeto. Las letras y palabras con movimiento quedan fuera
> porque requieren modelos de secuencias.

## Temas de la materia y dónde se usan

| Tema | Componente |
|---|---|
| YOLO | Detector de la mano entrenado con clases propias (`HandDetector`) |
| CNN y aprendizaje por transferencia | Clasificador de letras sobre el recorte de la mano, MobileNetV3 (`LetterClassifier`) |
| Máscara HSV | Segmentación de piel, línea base (`HsvSkinSegmenter`) |
| K-means e intensidades de grises | Segmentación de la mano por agrupamiento (`HandSegmenter`) |
| Segmentación semántica | Máscara de la mano, p. ej. con SAM a partir de la caja de YOLO (`HandSegmenter`) |
| Segmentación por instancias | Personas en la escena, YOLO-seg (`SceneSegmenter`) |
| Segmentación panóptica | Persona como objeto y fondo como región, Mask2Former (`SceneSegmenter`) |
| OpenCV | Captura, preprocesamiento, morfología y dibujo |
| Inferencia asíncrona | WebSocket con cola de último frame + hilo de inferencia (`async_inference.py`) |

## Arranque rápido (Docker)

```bash
cp .env.example .env
docker compose up --build
```

- Aplicación: http://localhost:8080
- API y documentación interactiva: http://localhost:8000/docs

Sin modelos entrenados, el backend usa **adaptadores falsos** (`fake`): toda la aplicación
funciona desde el primer día y cada adaptador real se activa por variable de entorno.

### Con los modelos reales

El contenedor monta `backend/models/` en solo lectura, así que los pesos deben estar ahí antes
de arrancar:

```bash
gh release download models-v4 --dir backend/models --clobber  # detector y clasificador
base=https://github.com/ultralytics/assets/releases/download/v8.4.0
curl -L -o backend/models/mobile_sam.pt $base/mobile_sam.pt          # si usas sam
curl -L -o backend/models/yolo11n-seg.pt $base/yolo11n-seg.pt        # si usas yolo-seg
```

En `.env`:

```bash
WITH_ML=true
LSC_DETECTOR=yolo
LSC_CLASSIFIER=mobilenet        # necesita letter_classifier.pt y labels.json (aún sin publicar)
LSC_HAND_SEGMENTERS=["hsv","kmeans","sam"]
LSC_SCENE_SEGMENTER=yolo-seg
```

Luego `docker compose up --build` (la imagen del backend pesa unos 2,9 GB). En vivo se usa el
primer segmentador de la lista. `mask2former` descarga sus pesos dentro del contenedor cada vez
que se recrea.

## Desarrollo local

**Backend** (Python 3.11 o superior):

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"
uvicorn lsc_vision.api.main:app --reload
pytest                         # tests
ruff check src tests           # lint
```

**Reconocer letras reales** con el clasificador entrenado (#10). Necesita las dependencias de
PyTorch y el modelo exportado en `backend/models/` (ver
[backend/training/README.md](backend/training/README.md)); los pesos no están en el repo.

```bash
pip install -e ".[dev,ml]"
# PowerShell: $env:LSC_DETECTOR="center"; $env:LSC_CLASSIFIER="mobilenet"
LSC_DETECTOR=center LSC_CLASSIFIER=mobilenet uvicorn lsc_vision.api.main:app --reload
```

`center` toma el cuadrado del centro de la imagen como la mano (pon la mano dentro del marco de
la interfaz). Con el detector YOLO entrenado no hace falta el marco:

```bash
gh release download models-v4 --dir models --clobber
LSC_DETECTOR=yolo LSC_CLASSIFIER=mobilenet uvicorn lsc_vision.api.main:app --reload
```

**Frontend** (Node 20 o superior):

```bash
cd frontend
npm install
npm run dev                    # http://localhost:5173 (redirige /api y /ws al backend)
npm test && npm run lint && npm run build
```

Entrenamiento de modelos: ver [backend/training/README.md](backend/training/README.md).

## Estructura

```
.
├── backend/                 API FastAPI + visión artificial (arquitectura hexagonal)
│   ├── src/lsc_vision/
│   │   ├── domain/          Entidades y puertos (interfaces), sin dependencias externas
│   │   ├── application/     Casos de uso: analizar frame, comparar segmentadores, escena
│   │   ├── infrastructure/  Adaptadores: YOLO, CNN, HSV, K-means, SAM, Mask2Former, async
│   │   ├── api/             HTTP + WebSocket (presentación)
│   │   └── container.py     Raíz de composición: elige adaptadores por configuración
│   ├── training/            Scripts de datos, entrenamiento y evaluación
│   └── tests/
├── frontend/                React + Vite + TypeScript, organizado por funcionalidades
│   └── src/
│       ├── api/             Cliente HTTP, WebSocket y tipos del contrato
│       └── features/        camera · recognition · segmentation-lab
├── docs/arquitectura.md
└── docker-compose.yml
```

## Documentación

- [Arquitectura](docs/arquitectura.md)
- [Flujo de trabajo del equipo](CONTRIBUTING.md)

## Datasets

- **LSC70**, Universidad del Cauca (Mendeley Data): alfabeto y números de la LSC.
- **lenguaje de señas Colombia** (Roboflow Universe, alejo071526, CC BY 4.0): fotos reales con una caja por mano, en formato YOLO. Se suman al entrenamiento del clasificador (#43).

Los datasets no se suben al repositorio (ver `backend/training/README.md`).

## Alfabeto de referencia

La interfaz muestra un dibujo de cada seña como guía. Los dibujos salen del anexo "Alfabeto
manual" del *Diccionario Básico de la Lengua de Señas Colombiana* (INSOR y Ministerio de
Educación Nacional, 2006). Son de uso académico y local: no se suben al repositorio
(`frontend/public/senas/` está en `.gitignore`). Para generarlos, desde la raíz:

```bash
pip install numpy opencv-python pymupdf
python scripts/alfabeto_insor.py   # descarga el PDF y escribe frontend/public/senas/<letra>.png
```
