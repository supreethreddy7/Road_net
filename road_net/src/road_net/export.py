from __future__ import annotations
from pathlib import Path
import typer
import tensorflow as tf
from rich import print

app = typer.Typer(add_completion=False)

@app.command()
def to_saved_model(
    model_path: Path = typer.Option(..., "--model-path", help="Path to .keras model", exists=True),
    out_dir: Path = typer.Option(Path("models/saved_model"), "--out-dir", help="Export dir"),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(str(model_path))
    tf.saved_model.save(model, str(out_dir))
    print(f"[bold green]SavedModel exported to[/] {out_dir}")

if __name__ == "__main__":
    app()
