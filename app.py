"""Simple Gradio demo: Arabic handwritten letter (AHAWP, 18 classes) with the improved CNN.

Run from the project root:
    python app.py
Then open http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "3" / "improved_cnn.keras"
NAMES = ["ain", "alif", "beh", "dal", "feh", "heh", "jeem", "kaf", "lam",
         "meem", "noon", "qaf", "raa", "sad", "seen", "tah", "waw", "yaa"]

model = tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess(image):
    """Same steps as training: grayscale -> crop ink -> resize_with_pad 52 -> 64x64 canvas."""
    if image is None:
        raise gr.Error("Upload or draw one letter (dark ink on a white background).")
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] == 4:  # RGBA -> white background
        alpha = image[..., 3:4] / 255.0
        image = (image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    gray = image.astype("float32") / 255.0 if image.ndim == 2 else \
        tf.image.rgb_to_grayscale(tf.convert_to_tensor(image[..., :3])).numpy()[..., 0].astype("float32") / 255.0

    ys, xs = np.where(gray < 0.95)
    if len(xs) == 0:
        raise gr.Error("No ink found in the image.")
    top, bottom = max(0, ys.min() - 1), min(gray.shape[0], ys.max() + 2)
    left, right = max(0, xs.min() - 1), min(gray.shape[1], xs.max() + 2)
    ink = 1.0 - gray[top:bottom, left:right]
    ink = tf.image.resize_with_pad(ink[..., None], 52, 52, method="bilinear", antialias=True).numpy()
    ink = np.pad(ink, ((6, 6), (6, 6), (0, 0)), constant_values=0)
    return np.clip(1.0 - ink, 0, 1).astype("float32")  # model inverts inside


def predict(image):
    x = preprocess(image)
    p = model.predict(x[None], verbose=0)[0]
    top = np.argsort(p)[::-1][:5]
    return {NAMES[i]: float(p[i]) for i in top}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", image_mode="RGB", label="One letter, dark ink on white"),
    outputs=gr.Label(num_top_classes=5, label="Top 5 predictions"),
    title="Arabic Handwritten Letter Classifier",
    description="Improved CNN trained on AHAWP (18 isolated letters, regular form). "
                "Test accuracy 98.03% (mean of 3 seeds). Not writer-independent.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
