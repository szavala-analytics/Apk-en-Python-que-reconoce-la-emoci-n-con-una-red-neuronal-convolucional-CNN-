from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
MODEL_PATH = BASE_DIR / "modelo_emociones.h5"
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10
VAL_SPLIT = 0.2


def load_data(subset, **augmentation):
    generator = ImageDataGenerator(rescale=1 / 255, validation_split=VAL_SPLIT, **augmentation)
    return generator.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset=subset,
        # En validación el orden fijo es necesario para la matriz de confusión
        shuffle=subset == "training",
    )


def build_model(num_classes):
    model = Sequential([
        Conv2D(32, 3, activation="relu", input_shape=(*IMG_SIZE, 3)),
        MaxPooling2D(),
        Conv2D(64, 3, activation="relu"),
        MaxPooling2D(),
        Conv2D(128, 3, activation="relu"),
        MaxPooling2D(),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer=Adam(0.001), loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate(model, data):
    predicted = np.argmax(model.predict(data), axis=1)
    print("\nMatriz de confusión:")
    print(confusion_matrix(data.classes, predicted))
    print("\nReporte de clasificación:")
    print(classification_report(data.classes, predicted, target_names=list(data.class_indices)))


def plot_history(history):
    plt.figure(figsize=(10, 4))
    charts = [("accuracy", "Precisión"), ("loss", "Pérdida")]

    for position, (metric, title) in enumerate(charts, start=1):
        plt.subplot(1, 2, position)
        plt.plot(history[metric], label="Entrenamiento")
        plt.plot(history[f"val_{metric}"], label="Validación")
        plt.title(title)
        plt.xlabel("Épocas")
        plt.legend()

    plt.tight_layout()
    plt.show()


def main():
    train_data = load_data(
        "training",
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    val_data = load_data("validation")

    model = build_model(train_data.num_classes)
    history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

    model.save(MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH}")

    evaluate(model, val_data)
    plot_history(history.history)


if __name__ == "__main__":
    main()