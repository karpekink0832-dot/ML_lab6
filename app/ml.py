# app/ml.py
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# Отключаем лишние INFO-логи TensorFlow
tf.get_logger().setLevel("ERROR")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fashion_mnist_cnn.keras"

CLASSES = [
    "футболка/топ", "брюки", "пуловер", "платье", "пальто",
    "сандалии", "рубашка", "кроссовки", "сумка", "ботинки",
]


def load_model() -> tf.keras.Model:
    """Загрузить модель один раз при старте приложения."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


def prepare_image(img: Image.Image, *, invert: bool = False) -> np.ndarray:
    """
    PIL-изображение -> float32 [1, 28, 28, 1], значения от 0 до 1.
    invert=True — для тёмной одежды на светлом фоне (переворачивает цвета,
    чтобы получилось как в MNIST: светлое на тёмном).
    """
    gray = ImageOps.exif_transpose(img).convert("L")
    gray = gray.resize((28, 28), resample=Image.Resampling.LANCZOS)

    pixels = np.asarray(gray, dtype=np.float32)
    if invert:
        pixels = 255.0 - pixels

    return (pixels / 255.0)[None, ..., None]


def predict(model: tf.keras.Model, image: Image.Image, *, invert: bool = False) -> tuple[int, str, float]:
    """Вернуть (индекс класса, название, вероятность)."""
    x = prepare_image(image, invert=invert)
    probabilities = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probabilities))
    return idx, CLASSES[idx], float(probabilities[idx])