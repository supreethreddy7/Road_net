from __future__ import annotations
from pathlib import Path
import numpy as np
import typer
from PIL import Image
import tensorflow as tf
from rich import print

app = typer.Typer(add_completion=False)

def load_image(path: Path, img_size: tuple[int, int] = (64, 64)) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(img_size)
    arr = (np.array(img) / 255.0).astype("float32")
    return arr

@app.command()
def main(
    model_path: Path = typer.Option(..., "--model-path", exists=True, help="Keras .keras or SavedModel dir"),
    image: Path = typer.Option(..., "--image", exists=True, help="Image to classify"),
    img_size: tuple[int, int] = typer.Option((64, 64), "--img-size", help="H W input size."),
    class_names_path: Path = typer.Option(None, "--class-names", help="Optional text file with class names (one per line)."),
):
    print(f"[cyan]Loading model from[/] {model_path} ...")
    model = tf.keras.models.load_model(str(model_path))
    arr = load_image(image, img_size)
    preds = model.predict(arr[None, ...])[0]
    top = int(np.argmax(preds))
    conf = float(preds[top])

    # Try to infer class names from model (if baked via training), else from file
    class_names = None
    if hasattr(model, "class_names"):
        class_names = getattr(model, "class_names")
    elif class_names_path and class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

    label = class_names[top] if class_names else str(top)
    print(f"[bold green]Prediction:[/] {label}  (confidence: {conf:.3f})")

if __name__ == "__main__":
    app()
