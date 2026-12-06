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

## Preparar LSC70 (issue #18)

1. Descargar LSC70 de [Mendeley Data](https://data.mendeley.com/datasets/9ssyn8tff5/2) y
   descomprimirlo en `backend/data/lsc70/` (deben quedar `LSC70AN/`, `LSC70ANH/` y `LSC70W/`).
2. Desde `backend/`:

   ```bash
   python -m training.prepare_lsc70            # 21 letras estáticas, semilla 42
   ```

Resultado en `backend/data/lsc70_split/` (formato `ImageFolder`): 50 personas para train,
10 para val y 10 para test (6.300 / 1.260 / 1.260 imágenes, 60 por letra en val y test).
`split_manifest.json` registra qué personas quedaron en cada partición.

**Letras estáticas usadas (21):** A B C D E F I K L M N O P Q R T U V W X Y.
Se excluyen G, H, J, Ñ, S y Z porque tienen movimiento: su diferencia media entre frames
consecutivos (15 a 36) está muy por encima del resto (6 a 11), y en la inspección visual la
mano cambia de forma o se desplaza. Ver `training/lsc70.py`.

## Dataset del detector de la mano (issue #1)

Se usa [lenguaje de señas Colombia](https://universe.roboflow.com/alejo071526/lenguaje-de-senas-colombia)
v1 (alejo071526, **CC BY 4.0**): fotos reales de varias personas con una caja por mano y una
clase por letra (25 clases). Para el detector todas pasan a la clase `mano`. Con la API key
gratuita de Roboflow en el `.env` de la raíz (`ROBOFLOW_API_KEY=...`):

```bash
python -m training.download_roboflow                                   # data/roboflow/alejo_v1
python -m training.prepare_detector data/roboflow/alejo_v1 data/roboflow_lsc
```

| Partición | Imágenes (una mano cada una) | Copias de train descartadas |
|---|---:|---:|
| train | 755 | 0 |
| valid | 204 | 12 |
| test | 99 | 8 |

El dataset *LenguaSenasColombiana* (senassist), la primera opción del plan, se descartó (#45):
son imágenes de internet (dibujos e íconos) y su licencia figura como privada.

## Entrenar el detector de la mano (issues #2, #3)

```bash
python -m training.train_detector --device 0      # mps en Mac, cpu sin GPU
```

`yolo11n.pt` preentrenado en COCO, 60 épocas, `imgsz=640`, `batch=8`, semilla 42 (44 minutos en
un Mac M4 con `mps`). El mejor modelo queda en `models/hand_detector.pt` y se activa con
`LSC_DETECTOR=yolo`.

| Partición | Imágenes | Precisión | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| Validación | 204 | 0,994 | 0,976 | 0,988 | 0,763 |
| Test | 99 | 0,982 | 1,000 | 0,999 | 0,731 |

Por el WebSocket de la API (CPU) encuentra la mano en las 99 imágenes de test, con IoU medio
0,858 y una latencia mediana de 28 ms por frame (detección, clasificador falso y HSV, K-means
y SAM configurados; en vivo solo se usa el primero, HSV).

**Ojo al leer las métricas:** el dataset no dice qué personas salen en cada foto, así que las
mismas personas y fondos pueden estar en train y en test. Son optimistas; la medida real es la
evaluación con personas nuevas (#15).

![curvas de entrenamiento](../../docs/resultados/detector/results.png)
![curva precisión-recall](../../docs/resultados/detector/BoxPR_curve.png)

Los pesos actuales están en el release `models-v4` (#67; antes `models-v3` y `models-v2`). Los de esta
tabla, sin fotos propias, siguen en `models-v1`:

```bash
gh release download models-v4 --dir models --clobber
```

## Entrenar el clasificador (issues #20, #21)

Etapa 1, backbone congelado (solo se entrena la capa final):

```bash
python -m training.train_classifier --run-name mnv3l_etapa1
```

Etapa 2, *fine-tuning* a partir de la etapa 1. Se entrenan además los últimos bloques del
backbone, con una tasa de aprendizaje más baja (`-1` = toda la red):

```bash
python -m training.train_classifier --init-from runs/mnv3l_etapa1/best.pt \
    --trainable-blocks 4 --lr 1e-3 --backbone-lr 1e-4 --run-name mnv3l_ft4
```

Las BatchNorm de los bloques que siguen congelados se mantienen en modo evaluación, para que
no cambien sus estadísticas.

Regularización (opcional): `--augment strong` (recortes, perspectiva, color, borrado aleatorio),
`--mix mixup|cutmix|both` y `--dropout`. El modelo elegido usa solo la aumentación fuerte:

```bash
python -m training.train_classifier --init-from runs/mnv3l_etapa1/best.pt \
    --trainable-blocks 8 --lr 1e-3 --backbone-lr 1e-4 --epochs 40 --patience 8 \
    --augment strong --run-name mnv3l_r1_strong
```

| Experimento | Val acc |
|---|---:|
| Etapa 1 (congelado) | 56,4 % |
| Últimos 4 bloques | 87,0 % |
| Últimos 8 bloques | 88,4 % |
| Toda la red | 88,6 % |
| **8 bloques + aumentación fuerte (elegido)** | **90,2 %** |
| 8 bloques + aumentación fuerte + Mixup/CutMix | 90,1 % |
| Lo anterior + dropout 0,4 y weight decay 5e-4 | 89,4 % |

Exportar el checkpoint elegido como el modelo de la API (`models/letter_classifier.pt` y
`models/labels.json`):

```bash
python -m training.export_classifier runs/mnv3l_r1_strong/best.pt
```

Cada entrenamiento guarda en `runs/<run-name>/` el mejor checkpoint (`best.pt`, con pesos y metadatos:
arquitectura, letras y tamaño de imagen), `history.csv` y `metrics.json`.
La lógica reutilizable (modelo, transformaciones, early stopping, checkpoints) está en
`training/classifier.py`.

## Evaluar un checkpoint (issue #22)

```bash
python -m training.evaluate_classifier runs/mnv3l_r1_strong/best.pt data/lsc70_split/val
```

El conjunto es cualquier carpeta con una subcarpeta por letra: `val`, o las fotos propias del
#19 (pueden traer solo algunas letras). Escribe en `runs/<run>/eval_<conjunto>/`:
`metrics.json` (accuracy, F1 macro, métricas por letra, matriz y pares más confundidos),
`per_letter.csv` y `confusion_matrix.png` (color = fracción de la fila, número = conteo).
El split `test` se usa **una sola vez**, en la evaluación final (#15).

### Fotos propias (#19)

La app tiene una página para tomarlas: <http://localhost:5173/#/captura> (o `:8080` con Docker),
también desde **Detalles → Tomar fotos propias**. Pide una seña con su dibujo de referencia
(ver "Alfabeto de referencia" en el README principal), tomas las fotos con **Espacio** y, al
llegar a la meta (5, 10 o 20 por letra), pasa sola a la siguiente letra. Cada foto se guarda en
`backend/data/propias/<persona>/<letra>/` con el mismo recorte que clasifica la app (el marco
del centro, 60 % del lado menor). Luego:

```bash
python -m training.evaluate_classifier runs/mnv3l_r1_strong/best.pt data/propias/cristian
```

Estas fotos no se suben al repo y sirven para evaluar, salvo las de cristian, que desde el #59
se usan para entrenar (ver "Entrenar con fotos propias").

## Sumar fotos reales de Roboflow (issue #43)

Con las fotos propias, el modelo entrenado solo con LSC70 bajaba del 90 % al 58 %: LSC70 tiene
fondos claros y pocas poses por persona (sus 6 imágenes por persona y letra son cuadros casi
iguales de un video). Para generalizar mejor se suman los recortes de mano del dataset
[lenguaje de señas Colombia](https://universe.roboflow.com/alejo071526/lenguaje-de-senas-colombia)
(alejo071526, CC BY 4.0): fotos reales de varias personas, con fondos y luz variados.

1. Descargar la versión 1 en formato **YOLOv8** desde Roboflow (cuenta gratuita y API key) en
   `backend/data/roboflow/alejo_v1/`.
2. Recortar la mano de cada foto (cuadrado de 1,25 × el lado mayor de la caja, solo las 21
   letras estáticas). Las copias de una misma foto en train y en valid/test se descartan.
   `--exclude` omite las letras que ese dataset hace con otra forma que INSOR y LSC70 (#45):
   F con los dedos abiertos, Q y X con el índice apuntando, T con el índice en el mentón.

   ```bash
   python -m training.roboflow data/roboflow/alejo_v1 data/roboflow_alejo_limpio --exclude F Q T X
   ```

3. Entrenar con `--extra-data`, que suma train/ y val/ de otras carpetas:

   ```bash
   python -m training.train_classifier --extra-data data/roboflow_alejo_limpio \
       --init-from runs/mnv3l_etapa1/best.pt --trainable-blocks 8 --lr 1e-3 \
       --backbone-lr 1e-4 --epochs 40 --patience 8 --augment strong --run-name mnv3l_rf_limpio
   ```

| Modelo | Fotos propias (211) | LSC70 val (1.260) |
|---|---:|---:|
| Solo LSC70 (`mnv3l_r1_strong`) | 57,8 % (F1 0,550) | 90,3 % |
| LSC70 + Roboflow alejo (`mnv3l_rf_alejo`, #43) | 67,3 % (F1 0,659) | 89,0 % |
| **LSC70 + Roboflow sin F, Q, T, X (`mnv3l_rf_limpio`, #45, actual)** | **68,7 % (F1 0,667)** | 88,6 % |

Con Roboflow mejoran sobre todo E (10 → 80 %), B (40 → 80 %) y W (40 → 70 %). Siguen en 0 % la A,
la X y la T en las fotos propias. Excluir las cuatro letras no las recuperó: la causa no son
esas etiquetas sino cómo se ven las señas en esas fotos (el ángulo de la mano, o una T distinta
a la del alfabeto de INSOR). Se descartó el dataset *LenguaSenasColombiana* (senassist):
son imágenes de internet (dibujos, íconos y tablas del alfabeto de la lengua de señas
americana) y su licencia figura como privada.

Resultado del modelo actual en validación (1.260 imágenes, 60 por letra):

| Métrica | Valor |
|---|---|
| Accuracy | 90,3 % |
| F1 macro | 0,903 |
| Letras con menor F1 | U 0,80 · B 0,81 · Y 0,82 · M 0,83 |
| Pares más confundidos (real → predicha) | Y → U 30 % · M → N 20 % · B → T 18 % · L → F 12 % · X → K 12 % |

Los pares tienen sentido: son señas con una forma general parecida que cambian en un dedo
(en Y y en U el meñique va extendido; M y N son puños que difieren en cuántos dedos cubren el
pulgar).

## Comparar backbones (issue #23)

Mismo protocolo para las tres redes: etapa 1 con el backbone congelado (solo LSC70, 30 épocas)
y etapa 2 con LSC70 + Roboflow limpio, aumentación fuerte y más o menos la mitad final del
backbone descongelada (`--trainable-blocks`: 8 de 17 en MobileNetV3, 4 de 9 en EfficientNet-B0,
2 de 5 en ResNet18). Por ejemplo:

```bash
python -m training.train_classifier --arch efficientnet_b0 --epochs 30 --run-name effb0_etapa1
python -m training.train_classifier --arch efficientnet_b0 --extra-data data/roboflow_alejo_limpio \
    --init-from runs/effb0_etapa1/best.pt --trainable-blocks 4 --lr 1e-3 --backbone-lr 1e-4 \
    --epochs 40 --patience 8 --augment strong --run-name effb0_rf_limpio
```

`evaluate_classifier.py` reporta también parámetros, tamaño y latencia por imagen (batch de 1).

| Backbone | Fotos propias (211) | LSC70 val | Parámetros | Archivo | GPU | CPU (4 hilos) |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-Large (elegido)** | **68,7 %** · F1 0,667 | 88,7 % | 4,2 M | 17,1 MB | 6,6 ms | **15,1 ms** |
| EfficientNet-B0 | 67,8 % · F1 0,660 | 89,9 % | 4,0 M | 16,4 MB | 8,7 ms | 21,3 ms |
| ResNet18 | 66,8 % · F1 0,627 | 89,8 % | 11,2 M | 44,8 MB | 2,3 ms | 28,5 ms |

Con datos reales los tres rinden igual (2 puntos de diferencia, dentro del margen con 10 fotos
por letra). Se queda **MobileNetV3-Large**: es el más rápido en CPU, donde corre la app en
Docker, y de los más pequeños. ResNet18 solo gana en GPU. Las letras que fallan (T en 0 % con
los tres; A y X a lo sumo 10 %) no mejoran cambiando de red: necesitan más datos.

## Entrenar con fotos propias (issue #59)

Las fotos de **cristian** (211, 21 letras) pasan a ser datos de entrenamiento: desde aquí ya no
sirven para evaluar, y la evaluación final (#15) va con otras personas.

```bash
python -m training.prepare_detector data/roboflow/alejo_v1 data/roboflow_lsc
python -m training.prepare_propias data/propias/cristian --device 0
```

Por letra, el último 20 % de las fotos va a validación (168 train / 43 val). El detector actual
(umbral 0,05) busca la mano en cada foto. El clasificador recibe el mismo recorte que en vivo
(cuadrado con 20 % de margen; sin mano, la foto entera). El detector recibe pseudo-etiquetas
solo si la caja tiene confianza ≥ 0,15 (164 fotos): las de menos suelen ser holgadas (brazo,
torso). `dudosas.txt`, `sin_mano.txt` y `revision/` sirven para revisarlas.

Clasificador: la receta de `mnv3l_rf_limpio` sumando las fotos, repetidas 5 veces para que
pesen (son el 2,5 % del total):

```bash
P=data/propias_split
python -m training.train_classifier --extra-data data/roboflow_alejo_limpio $P $P $P $P $P \
    --init-from runs/mnv3l_etapa1/best.pt --trainable-blocks 8 --lr 1e-3 --backbone-lr 1e-4 \
    --epochs 40 --patience 8 --augment strong --run-name mnv3l_propias_x5
```

Detector: ajuste fino de los pesos del #2 con Roboflow + fotos propias (30 épocas):

```bash
python -m training.train_detector --model models/hand_detector.pt --data data/detector_mix.yaml \
    --epochs 30 --patience 10 --device 0 --run-name yolo11n_mano_propias --models-dir models_candidatos
```

| Clasificador | Fotos propias val (43) | LSC70 val (1.260) | Roboflow val (153) |
|---|---:|---:|---:|
| `mnv3l_rf_limpio` (anterior) | 58,1 % | 88,7 % | 88,9 % · F1 0,875 |
| + fotos propias ×1 | 81,4 % | 87,9 % | 88,9 % · F1 0,884 |
| **+ fotos propias ×5 (elegido)** | **90,7 %** | 87,1 % | 88,9 % · F1 0,888 |

| Detector | Test Roboflow mAP@50-95 | Mano en fotos propias val (umbral 0,1) | Confianza mediana |
|---|---:|---:|---:|
| `yolo11n_mano` (anterior) | 0,731 | 39 / 43 | 0,46 |
| **`yolo11n_mano_propias`** | **0,763** | **43 / 43** | **0,79** |

Pipeline completo (detector + clasificador, valores en vivo del #59) en las 43 fotos de
validación: **58,1 % → 95,3 %**; con el detector nuevo, la O pasa de 0/2 a 2/2. Ojo: esas fotos
son de la misma persona y sesión que las de entrenamiento (cuadros casi iguales), así que la
cifra es optimista. Con otras personas el clasificador no pierde (Roboflow igual, LSC70 −1,5
puntos), pero la medida real es el #15.

### Segunda sesión de fotos (issue #65)

Una segunda sesión de cristian (123 fotos, 6 de diciembre), con otro fondo y otra luz, de las
letras débiles: A, B, D, E, F, K, M, N, P y 10–11 de Q, T y X. Como los modelos v2 no la vieron,
es la primera medida en condiciones nuevas: el pipeline acierta **39,8 % con v1 y 69,9 % con
v2** (la mano aparece en las 123 fotos); lo que más falla es Q → O, X, A y P.

Para el v3, la primera mitad de cada letra de esta sesión se entrena (60) junto con toda la
sesión 1 (210); la segunda mitad (63) queda **en reserva**: no se usa ni para elegir el
checkpoint. Las dos sesiones se repiten ×4.

```bash
python -m training.prepare_propias data/sesiones/s1 --val-fraction 0 \
    --out-classifier data/v3/cls_s1 --out-detector data/v3/det_s1
python -m training.prepare_propias data/sesiones/s2 --val-fraction 0.5 \
    --out-classifier data/v3/cls_s2 --out-detector data/v3/det_s2
mv data/v3/cls_s2/val data/v3/s2_holdout_cls      # fuera de la validación del entrenamiento
A=data/v3/cls_s1; B=data/v3/cls_s2
python -m training.train_classifier --extra-data data/roboflow_alejo_limpio $A $A $A $A $B $B $B $B \
    --init-from runs/mnv3l_etapa1/best.pt --trainable-blocks 8 --lr 1e-3 --backbone-lr 1e-4 \
    --epochs 40 --patience 8 --augment strong --run-name mnv3l_propias_v3
```

| Modelos | Pipeline, sesión 2 en reserva (63) | LSC70 val | Roboflow val |
|---|---:|---:|---:|
| v2 (`yolo11n_mano_propias` + `mnv3l_propias_x5`) | 66,7 % | 87,1 % | 88,9 % · F1 0,888 |
| **v3 (`yolo11n_mano_propias` + `mnv3l_propias_v3`)** | **93,7 %** | **90,4 %** | **91,5 % · F1 0,906** |
| YOLO reentrenado con las dos sesiones + `mnv3l_propias_v3` | 92,1 % | — | — |

La sesión nueva mejora el clasificador también con otras personas (LSC70 +3,3, Roboflow +2,6
puntos): la variedad de fondo y luz sirvió más que repetir fotos. A, D, K, Q y T quedan sin
errores; persisten M ↔ N, P → N y X. El detector **no** se reentrena: `yolo11n_mano_v3` (ajuste
fino desde el #2 con las dos sesiones) baja en el test de Roboflow (mAP@50-95 0,723 frente a
0,763) y en confianza. Las fotos son recortes del marco central; para el detector sirven los
cuadros completos que la captura guarda desde el #63.

### Fotos de Juan Fernando (issue #67)

427 fotos de Juan Fernando (las 21 letras, unas 20 de cada una). Es la primera persona que los
modelos no habían visto: el pipeline acierta **60,0 % con v1, 54,1 % con v2 y 70,5 % con v3**, y
los tres sacan 0 en M, N, Q y T. No es un error del modelo: Juan Fernando hace esas letras con
otra variante. Su M y su N son el puño cerrado con el pulgar debajo de los dedos (como el dibujo
del INSOR) y no los dedos hacia abajo; su Q es un círculo y su T, la mano plana con el pulgar
cruzado. Las etiquetas no cambian: el clasificador tiene que aprender las dos variantes de cada
letra. El detector encuentra la mano en todas las fotos, así que no se recalibra.

El primer 60 % de cada letra se entrena (253 fotos, repetidas ×3) junto con lo del v3. El 40 %
restante (174) queda **en reserva**, igual que la sesión 2.

```bash
python -m training.prepare_propias data/propias/juan-fernando --val-fraction 0.4 \
    --out-classifier data/v4/cls_jf --out-detector data/v4/det_jf
mv data/v4/cls_jf/val data/v4/jf_holdout_cls      # fuera de la validación del entrenamiento
A=data/v3/cls_s1; B=data/v3/cls_s2; J=data/v4/cls_jf
python -m training.train_classifier --extra-data data/roboflow_alejo_limpio $A $A $A $A $B $B $B $B $J $J $J \
    --init-from runs/mnv3l_etapa1/best.pt --trainable-blocks 8 --lr 1e-3 --backbone-lr 1e-4 \
    --epochs 40 --patience 8 --augment strong --run-name mnv3l_v4
```

| Modelos (detector `yolo11n_mano_propias`) | Juan Fernando en reserva (174) | Sesión 2 en reserva (63) | LSC70 val | Roboflow val |
|---|---:|---:|---:|---:|
| v3 (`mnv3l_propias_v3`) | 72,4 % | 93,7 % | 90,4 % | 91,5 % · F1 0,906 |
| **v4 (`mnv3l_v4`)** | **97,7 %** | **93,7 %** | 88,9 % | 90,2 % · F1 0,883 |

M, N, Q y T pasan de 0 a 33 de 33. Quedan B → C (3) e I → U (1). LSC70 y Roboflow bajan 1,5 y 1,3
puntos: se cede un poco con esos datasets a cambio de reconocer la segunda variante. Juan
Fernando ya no sirve como persona no vista para el #15: esa evaluación necesita una tercera
persona.

## Inferencia síncrona contra asíncrona (issue #12)

Una cámara simulada entrega frames a 30 FPS durante 10 s y el mismo pipeline de la API los
procesa de dos formas: **síncrona** (uno a la vez, en orden y bloqueante) y **asíncrona** (como
`/ws/recognize`: cola de último frame y un hilo de inferencia). La latencia va desde que el
frame llega al sistema hasta que sale su resultado.

```bash
python -m training.benchmark_async --name fake                       # adaptadores fake
python -m training.benchmark_async --extra-ms 60 --name fake_pesado  # simula un pipeline pesado
python -m training.benchmark_async --detector center --classifier mobilenet --name real_gpu
python -m training.benchmark_async --detector center --classifier mobilenet --cpu --threads 1 \
    --name real_cpu1
```

| Configuración | Inferencia | Modo | Resultados/s | Latencia media | p95 | Descartados | Sin procesar |
|---|---:|---|---:|---:|---:|---:|---:|
| Fake | 0,8 ms | sync | 30,0 | 2 ms | 4 ms | 0 | 0 |
| | | async | 30,0 | 2 ms | 4 ms | 0 | 0 |
| Fake + 60 ms | 61,7 ms | sync | 16,0 | 2.346 ms | 4.401 ms | 0 | 140 |
| | | async | 15,9 | **79 ms** | **101 ms** | 139 | 2 |
| Real, GPU | 17,4 ms | sync | 30,0 | 20 ms | 24 ms | 0 | 0 |
| | | async | 29,9 | 19 ms | 22 ms | 1 | 0 |
| Real, CPU 4 hilos | 31,5 ms | sync | 30,0 | 137 ms | 449 ms | 0 | 0 |
| | | async | 26,2 | **53 ms** | **73 ms** | 37 | 1 |
| Real, CPU 1 hilo | 37,7 ms | sync | 26,8 | 547 ms | 1.041 ms | 0 | 32 |
| | | async | 25,7 | **55 ms** | **75 ms** | 41 | 2 |

"Real" es el detector `center` + MobileNetV3-Large + segmentación HSV. Mientras el modelo sea
más rápido que la cámara (fake, GPU), los dos modos son iguales. Cuando es más lento (CPU,
modelos pesados), el modo síncrono no pierde frames pero se atrasa cada vez más: a los 10 s
responde con más de 1 s de retraso (ver `docs/resultados/benchmark_async/real_cpu1.png`). El
asíncrono entrega casi los mismos resultados por segundo, pero siempre sobre el frame más
reciente: descarta los viejos y la latencia se queda en una inferencia y algo más. `--cpu` usa
`LSC_DEVICE=cpu`, la misma opción que fuerza la CPU en la API.

## Segmentación de la escena: instancias contra panóptica (issues #7, #26, #27)

`yolo-seg` (`yolo11n-seg.pt`, solo `person`) y `mask2former`
(`mask2former-swin-tiny-coco-panoptic`) cumplen el puerto `SceneSegmenter`.

```bash
python -m training.benchmark_scene foto1.jpg foto2.jpg --devices cpu mps   # o cuda
```

Medido en un Mac con chip M4 (GPU = MPS), sobre las fotos de ejemplo `bus.jpg` y `zidane.jpg`
de Ultralytics, 3 repeticiones sin contar el calentamiento:

| Método | CPU | GPU (MPS) | Qué devuelve |
|---|---:|---:|---|
| `yolo-seg` | 30 ms | 80 ms | Solo personas, cada una como instancia |
| `mask2former` | 311 ms | 159 ms | Personas y demás *things*, más *stuff* (edificio, árbol, pavimento) |

En las dos fotos ambos separan las mismas personas principales. Mask2Former además describe el
resto de la escena, a cambio de ser unas 10 veces más lento en CPU: **se usa solo en el
laboratorio**, no en la vista en vivo. `yolo-seg` sí es bastante rápido para video; con un
modelo tan pequeño la GPU de Apple no le ayuda (salió más lenta que la CPU).

## Segmentación de la mano: HSV y K-means contra SAM (issues #4, #6, #25)

La referencia es `sam` (MobileSAM con la caja de la mano y un punto en su centro). La caja sale
de las etiquetas del dataset, así que se mide la segmentación y no el detector.

```bash
python -m training.calibrate_hsv data/roboflow_lsc/train --limit 200      # calibrar HSV
python -m training.evaluate_segmentation data/roboflow_lsc/valid          # tabla y galerías
```

**Calibración de HSV.** Búsqueda, un límite a la vez, del rango con mayor IoU medio contra SAM
en 200 imágenes de train:

| Rango | H | S | V | IoU train (200) | IoU valid (204) |
|---|---|---|---|---:|---:|
| Inicial | 0–25 | 30–180 | 60–255 | 0,649 | 0,646 |
| **Calibrado (actual)** | **175–16** | **50–240** | **60–255** | **0,746** | **0,741** |

El H calibrado da la vuelta por el rojo (175–179 y 0–16): la piel rosada o con sombra cae a
ambos lados del cero. Bajar el techo de H de 25 a 16 deja fuera madera y paredes amarillas, y
subir el piso de S de 30 a 50 deja fuera paredes blancas y grises. Se cambia con
`LSC_HSV_LOWER` y `LSC_HSV_UPPER`; para probar a mano sobre una foto, con deslizadores:
`python -m training.calibrate_hsv --trackbars foto.jpg`.

**Resultado en valid (204 imágenes):**

| Método | IoU medio | Desviación | Mediana |
|---|---:|---:|---:|
| `hsv` (calibrado) | **0,741** | 0,224 | 0,805 |
| `kmeans` (color Lab, k=3) | 0,585 | 0,229 | 0,599 |
| `kmeans_gray` (grises, k=3) | 0,462 | 0,220 | 0,442 |

IoU medio según la luminosidad del recorte (tercios de 68 imágenes):

| Recortes | `hsv` | `kmeans` | `kmeans_gray` |
|---|---:|---:|---:|
| Oscuros | 0,723 | 0,597 | 0,494 |
| Medios | 0,740 | 0,593 | 0,499 |
| Claros | 0,760 | 0,567 | 0,393 |

Ejemplos (recortes del dataset *lenguaje de señas Colombia*, alejo071526, CC BY 4.0). Columnas:
original, SAM, `hsv`, `kmeans`, `kmeans_gray`.

| Mejores | Peores |
|---|---|
| ![mejores](../../docs/resultados/segmentacion/buenos.jpg) | ![peores](../../docs/resultados/segmentacion/malos.jpg) |

**Con las fotos propias (#19).** La caja sale del detector YOLO; la referencia es SAM:

| Fotos | Imágenes con mano detectada | `hsv` | `kmeans` | `kmeans_gray` |
|---|---:|---:|---:|---:|
| juan-fernando (pared clara, luz natural) | 427 de 427 | **0,887** | 0,604 | 0,532 |
| cristian (cámara web, camiseta marrón y verde) | 235 de 333 | 0,180 | **0,418** | 0,383 |

Es el hallazgo principal: el HSV calibrado con el dataset **no generaliza** a la cámara de
Cristian. Su cámara da colores más apagados y ruidosos, y la camiseta marrón cae dentro del
rango de piel, así que la máscara sale salpicada o se llena de ropa. K-means falla menos ahí
(no depende de un rango fijo) pero tampoco llega a 0,5. Además YOLO no detectó la mano en 98
de sus 333 fotos (30 %), porque en ellas la mano está parcialmente fuera del marco o tapa la
cara. Un rango HSV fijo sirve para un fondo y una cámara conocidos; para cualquier otra
cámara habría que recalibrarlo o usar SAM.

**Cuándo falla cada uno**

- **HSV** no encuentra nada en fotos en blanco y negro o con luz muy cálida, y se desborda
  cuando el fondo tiene color de piel (madera, paredes beige). Con poca luz empeora.
- **K-means** no sabe qué grupo es la mano: si la mano toca los bordes de la caja o el fondo es
  parecido, puede elegir el fondo. En grises es peor porque pierde el color.
- **SAM** es la referencia, no una verdad anotada a mano. Solo con la caja devolvía el fondo; con
  un punto central en el prompt mejoró, y cuando aun así la máscara no contiene ese punto se
  invierte. Tarda ~0,3 s en CPU. Se revisaron las galerías a ojo, no todas las imágenes.

Limitación: solo hay dos personas propias; el tono de piel no está etiquetado, así que no se
midió por tono.

## Estructura (cada script lo crea su issue)

| Script | Qué hace | Issue |
|---|---|---|
| `prepare_lsc70.py` | Divide LSC70 en train/val/test **por persona** (sin fuga de datos) | B1 |
| `roboflow.py` | Recorta la mano de un export YOLO de Roboflow, por letra | #43 |
| `download_roboflow.py` | Descarga un export YOLO de Roboflow | #1 |
| `prepare_detector.py` | Re-mapea el export a la clase única `mano` | #1 |
| `train_detector.py` | Entrena YOLO para detectar la mano | A2 |
| `train_classifier.py` | Entrena la CNN (MobileNetV3, EfficientNet-B0, ResNet18) con transfer learning | B2, #23 |
| `evaluate_classifier.py` | Matriz de confusión, métricas por letra, tamaño y latencia | #22, #23 |
| `evaluate_segmentation.py` | IoU de HSV y K-means contra SAM | #25 |
| `calibrate_hsv.py` | Calibra el rango HSV de piel (automático o con deslizadores) | #4 |
| `benchmark_scene.py` | Tiempo y resultado de YOLO-seg y Mask2Former | #7 |
| `benchmark_async.py` | FPS y latencia de inferencia síncrona contra asíncrona | #12 |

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
