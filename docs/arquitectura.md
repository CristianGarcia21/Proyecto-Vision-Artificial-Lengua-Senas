# Arquitectura

## Visión general

Monorepo con dos aplicaciones que se levantan juntas con Docker Compose:

```mermaid
flowchart LR
    subgraph Navegador
        CAM[Cámara web] --> FE[Frontend React]
    end
    FE -- "frames JPEG (WebSocket /ws/recognize)" --> NG[nginx]
    FE -- "imágenes (HTTP /api/*)" --> NG
    NG --> API[Backend FastAPI]
    API --> UC[Casos de uso]
    UC --> P{{Puertos}}
    P --> A1[YOLO mano]
    P --> A2[CNN MobileNet]
    P --> A3[HSV / K-means / SAM]
    P --> A4[YOLO-seg / Mask2Former]
```

## Backend: arquitectura hexagonal (puertos y adaptadores)

```
api/  ──►  application/  ──►  domain/  ◄──  infrastructure/
(HTTP)     (casos de uso)     (entidades     (adaptadores que
                               y puertos)     implementan puertos)
                  ▲
           container.py  (composición: une todo según la configuración)
```

**Regla de dependencias:** `domain` no importa nada del proyecto ni de frameworks.
`application` solo conoce `domain`. `infrastructure` y `api` dependen hacia adentro, nunca al revés.

### Puertos (`domain/ports.py`)

| Puerto | Responsabilidad | Adaptadores |
|---|---|---|
| `HandDetector` | Localizar manos en la imagen | `fake`, `center`, `yolo` |
| `LetterClassifier` | Letra a partir del recorte de la mano | `fake`, MobileNetV3 (issue) |
| `HandSegmenter` | Máscara de la mano | `hsv`, `kmeans`, `kmeans_gray`, `sam`, SAM (issue) |
| `SceneSegmenter` | Instancias / panóptica de la escena | `fake`, `yolo-seg`, `mask2former` |

### Casos de uso (`application/`)

- `AnalyzeFrame`: detecta, recorta, clasifica y segmenta cada mano. Es el flujo en vivo.
- `CompareSegmenters`: corre todos los segmentadores de mano sobre la misma imagen y calcula
  el IoU contra una referencia. Es el análisis comparativo del informe.
- `SegmentScene`: segmentación por instancias o panóptica de la escena completa.

### Por qué esta arquitectura

1. **Trabajo en paralelo:** cada técnica es un adaptador independiente. Un integrante puede
   entrenar YOLO mientras el otro hace la CNN sin tocar los mismos archivos.
2. **Funciona desde el día 1:** los adaptadores `fake` permiten desarrollar el frontend y la API
   sin modelos entrenados.
3. **Comparar técnicas es trivial:** HSV, K-means y SAM cumplen el mismo puerto, así que se
   intercambian por configuración y se comparan con el mismo caso de uso.
4. **Testeable:** los casos de uso se prueban con dobles de prueba, sin GPU ni modelos.

### Agregar un adaptador

1. Crear la clase en `infrastructure/` que cumpla el puerto (por ejemplo, `detect(image)`).
2. Registrarla en el diccionario correspondiente de `container.py`, importando PyTorch o
   Ultralytics **dentro** de la fábrica (import perezoso).
3. Agregar un test en `tests/infrastructure/`.
4. Activarla con la variable de entorno, por ejemplo `LSC_DETECTOR=yolo`.

## Inferencia asíncrona

```mermaid
sequenceDiagram
    participant B as Navegador
    participant R as Tarea receptora (asyncio)
    participant Q as Cola de último frame
    participant P as Tarea procesadora
    participant T as Hilo de inferencia
    B->>R: frame 1, 2, 3 (JPEG)
    R->>Q: put_latest (descarta los viejos)
    P->>Q: get()
    P->>T: run_in_executor(AnalyzeFrame)
    T-->>P: FrameAnalysis
    P-->>B: JSON (cajas, letra, máscara, latencia, frames descartados)
```

- El bucle de eventos nunca se bloquea: la inferencia corre en un `ThreadPoolExecutor`.
- Con un solo hilo de inferencia (`LSC_INFERENCE_WORKERS=1`) no hay competencia por la GPU.
- Si el modelo es más lento que la cámara, se procesan solo los frames más recientes y el
  contador `dropped_frames` lo hace visible en la interfaz.

## Frontend: organización por funcionalidades

```
src/
├── api/                  Contrato con el backend (types.ts), cliente HTTP y WebSocket
├── features/
│   ├── camera/           useWebcam, captura y compresión de frames
│   ├── recognition/      Vista en vivo, overlay, panel de predicción, armado de palabras
│   └── segmentation-lab/ Comparación de segmentadores sobre una imagen subida
├── App.tsx               Navegación entre vistas
└── config.ts
```

- La lógica pura (por ejemplo, `wordBuilder.ts`) está separada de los componentes y tiene tests.
- `api/types.ts` refleja `backend/src/lsc_vision/api/schemas.py`. Cualquier cambio de
  contrato se hace en ambos archivos en el mismo PR.

## Configuración

Variables de entorno del backend (prefijo `LSC_`):

| Variable | Por defecto | Descripción |
|---|---|---|
| `LSC_DETECTOR` | `fake` | Adaptador de `HandDetector` |
| `LSC_CLASSIFIER` | `fake` | Adaptador de `LetterClassifier` |
| `LSC_HAND_SEGMENTERS` | `["hsv"]` | Lista JSON de segmentadores de mano; el primero se usa en vivo |
| `LSC_HSV_LOWER` / `LSC_HSV_UPPER` | `[175,50,60]` / `[16,240,255]` | Rango de piel HSV |
| `LSC_KMEANS_K` | `3` | Grupos de K-means |
| `LSC_SCENE_SEGMENTER` | `fake` | Adaptador de `SceneSegmenter` |
| `LSC_MODELS_DIR` | `models` | Carpeta con los pesos entrenados |
| `LSC_MIN_CONFIDENCE` | `0.25` | Confianza mínima del segmentador de escena |
| `LSC_DETECTOR_CONFIDENCE` | `0.1` | Confianza mínima del detector de la mano |
| `LSC_MAX_HANDS` | `1` | Manos que se analizan por frame (las más seguras) |
| `LSC_CROP_MARGIN` | `0.2` | Margen del recorte cuadrado que ve el clasificador (vacío = la caja tal cual) |
| `LSC_HOLD_FRAMES` | `3` | Frames que el WebSocket mantiene la última mano si el detector la pierde |
| `LSC_INFERENCE_WORKERS` | `1` | Hilos de inferencia |
