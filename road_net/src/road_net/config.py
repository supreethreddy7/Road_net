from pydantic import BaseModel, Field
from typing import Tuple, Optional
from pathlib import Path

class TrainConfig(BaseModel):
    data_dir: Path = Field(default=Path("data"), description="Dataset root.")
    out_dir: Path = Field(default=Path("outputs"), description="Outputs (models, plots).")
    img_size: Tuple[int, int] = (64, 64)
    batch_size: int = 32
    epochs: int = 20
    lr: float = 1e-3
    seed: int = 42
    val_split: float = 0.2
    augment: bool = True
    class_names: Optional[list[str]] = None  # filled after dataset build
