# Entrenamiento

Scripts para preparar datos, entrenar y evaluar los modelos. Se corren **localmente** (con la GPU),
no en Docker. Los modelos entrenados se guardan en `backend/models/` y la API los carga desde ahí.

## Entorno

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"
# PyTorch con CUDA (GPU NVIDIA). Ver https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ml]"
```

## Estructura (cada script lo crea su issue)

| Script | Qué hace | Issue |
|---|---|---|
| `prepare_lsc70.py` | Divide LSC70 en train/val/test **por persona** (sin fuga de datos) | B1 |
| `train_detector.py` | Entrena YOLO para detectar la mano | A2 |
| `train_classifier.py` | Entrena la CNN (MobileNetV3) con transfer learning | B2 |
| `evaluate_classifier.py` | Matriz de confusión y métricas por letra | B2 |
| `evaluate_segmentation.py` | IoU de HSV / K-means / SAM contra máscaras de referencia | A6 |
| `benchmark_async.py` | FPS de inferencia síncrona contra asíncrona | B4 |

## Reglas

- Los datasets van en `backend/data/` (ignorado por git). **Nunca** se suben al repo.
- Los pesos (`*.pt`, `*.pth`) van en `backend/models/` (ignorado por git).
  Para compartirlos con el compañero se suben a un *release* de GitHub:

  ```bash
  gh release create models-v1 backend/models/hand_detector.pt backend/models/letter_classifier.pt \
    --title "Modelos v1" --notes "mAP50=..., accuracy=..."
  # el compañero los descarga con:
  gh release download models-v1 --dir backend/models
  ```

- Cada experimento se registra en un issue con la plantilla **Experimento ML**.
