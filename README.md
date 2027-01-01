# Detector de emociones faciales en tiempo real

Autor: Sheynner Enrique Zavala Querevalú
Fecha: 31/10/2025

Aplicación en Python que detecta rostros desde la cámara web o desde una imagen y reconoce la emoción con una red neuronal convolucional (CNN). Tiene una interfaz gráfica hecha en Tkinter.

Reconoce siete emociones: enojo, miedo, felicidad, tristeza y sorpresa.

## Tecnologías

- TensorFlow / Keras para el modelo
- OpenCV para la detección de rostros y el video
- Tkinter y Pillow para la interfaz
- Scikit-learn y Matplotlib para la evaluación y las gráficas
- NumPy

Dataset: [Human Face Emotions (Kaggle)](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions)

## Estructura

```
Proyecto_ML/
├── train_model.py          # Entrenamiento del modelo
├── emociones.py            # Aplicación con interfaz gráfica
├── modelo_emociones.h5     # Se genera al entrenar
├── README.md
└── Data/                   # Una carpeta por emoción
    ├── angry/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
```

## Instalación

Se necesita Python 3.9 o superior y, para el modo en vivo, una cámara web.

```bash
pip install tensorflow==2.13.0 opencv-python==4.8.0.76 pillow matplotlib scikit-learn numpy
```

## Uso

Primero se entrena el modelo desde la carpeta del proyecto:

```bash
python train_model.py
```

Esto genera `modelo_emociones.h5` y muestra las gráficas de entrenamiento y la matriz de confusión. Luego se abre la aplicación:

```bash
python emociones.py
```

En la aplicación se puede iniciar o detener la cámara, cargar una imagen o cargar otro modelo `.h5`. El panel muestra el porcentaje de cada emoción.

## Modelo

Tres bloques de convolución y max pooling (32, 64 y 128 filtros), una capa densa de 128 neuronas con dropout de 0.5 y una salida softmax de 7 clases. En total son 684,103 parámetros.

Entrenamiento: imágenes de 64x64, batch de 32, 10 épocas, optimizador Adam (lr=0.001) y categorical crossentropy.

Orden de las clases: `angry, fear, happy, sad, surprise`

## Problemas comunes

- **No se accede a la cámara:** cerrar otras aplicaciones que la estén usando.
- **Modelo no encontrado:** ejecutar antes `train_model.py`.
- **Predicciones poco precisas:** mejorar la iluminación, mirar de frente o entrenar con más épocas (`EPOCHS`).

## Mejoras pendientes

- Probar modelos preentrenados como ResNet o EfficientNet
- Detectar varios rostros a la vez
- Exportar resultados a CSV o PDF
- Crear una versión web

## Licencia

Proyecto de uso educativo y académico. No se permite su comercialización sin autorización del autor.

© 2025 Sheynner Enrique Zavala Querevalú