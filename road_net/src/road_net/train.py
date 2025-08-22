from __future__ import annotations
from pathlib import Path
import typer
from rich import print
import tensorflow as tf

from .config import TrainConfig
from .data import build_datasets
from .model import build_cnn
from .utils import plot_history

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def main(
    data_dir: Path = typer.Option(Path("data"), help="Dataset root."),
    out_dir: Path = typer.Option(Path("outputs"), help="Where to write models/plots."),
    img_size: tuple[int, int] = typer.Option((64, 64), "--img-size", help="H W input size."),
    batch_size: int = typer.Option(32, help="Batch size."),
    epochs: int = typer.Option(20, help="Epochs."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
    seed: int = typer.Option(42, help="Seed."),
    val_split: float = typer.Option(0.2, help="Validation split if no val/ dir."),
    augment: bool = typer.Option(True, help="Use data augmentation."),
):
    cfg = TrainConfig(
        data_dir=data_dir,
        out_dir=out_dir,
        img_size=img_size,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        seed=seed,
        val_split=val_split,
        augment=augment,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bold cyan]Loading datasets from[/] {cfg.data_dir} ...")
    train_ds, val_ds, class_names = build_datasets(
        data_dir=cfg.data_dir,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        val_split=cfg.val_split,
        seed=cfg.seed,
        augment=cfg.augment,
    )
    print(f"[green]Classes:[/] {class_names}")

    model = build_cnn(input_shape=cfg.img_size + (3,), num_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    ckpt_path = out_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=5,
            restore_best_weights=True,
        )
    ]

    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
    )

    plot_history(hist, out_dir)
    print(f"[bold green]Training complete![/] Best model saved to: {ckpt_path}")
    return 0

if __name__ == "__main__":
    app()
