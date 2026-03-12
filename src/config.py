from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"


@dataclass(frozen=True)
class Config:
    OIL_FILL_STRATEGY: str = "ffill"
    EXPAND_OIL_CALENDAR: bool = True
    OIL_START_DATE: str | pd.Timestamp | None = None
    OIL_END_DATE: str | pd.Timestamp | None = None
    USE_TRAIN_PARQUET_CACHE: bool = True
    TRAIN_PARQUET_PATH: Path = PROCESSED_DATA_DIR / "train_optimized.parquet"
    EXPAND_TRAIN_CALENDAR: bool = True
    TRAIN_CLOSED_MONTHDAYS: tuple[str, ...] = ("12-25",)
    TRAIN_CLOSED_DAY_SALES_FILL_VALUE: float = 0.0
    TRAIN_CLOSED_DAY_ONPROMOTION_FILL_VALUE: int = 0


DEFAULT_CONFIG = Config()
