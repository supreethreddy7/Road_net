from __future__ import annotations
from typing import Tuple, Optional
from pathlib import Path
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE

def build_datasets(
    data_dir: Path,
    img_size: Tuple[int, int] = (64, 64),
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
    augment: bool = True,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Create train/val datasets from directory of class folders.

    If `data_dir` contains subfolders per class, this will generate the datasets.
    If there's no explicit train/val split, use `validation_split` to auto-split.
    """
    data_dir = Path(data_dir)

    # If user already has train/val subfolders, respect them
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if train_dir.exists() and val_dir.exists():
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            image_size=img_size,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
        class_names = train_ds.class_names
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            val_dir,
            labels="inferred",
            label_mode="int",
            image_size=img_size,
            batch_size=batch_size,
            shuffle=False,
        )
    else:
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="training",
            seed=seed,
            labels="inferred",
            label_mode="int",
            image_size=img_size,
            batch_size=batch_size,
            shuffle=True,
        )
        class_names = train_ds.class_names
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="validation",
            seed=seed,
            labels="inferred",
            label_mode="int",
            image_size=img_size,
            batch_size=batch_size,
            shuffle=False,
        )

    # Cache, prefetch for speed
    def normalize(img, label):
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    train_ds = train_ds.map(normalize, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(normalize, num_parallel_calls=AUTOTUNE)

    if augment:
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.05),
        ])
        def apply_aug(img, label):
            return data_augmentation(img, training=True), label
        train_ds = train_ds.map(apply_aug, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names
