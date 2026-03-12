from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_object_dtype

from config import DEFAULT_CONFIG, Config, RAW_DATA_DIR


TRAIN_DTYPE_HINTS: dict[str, str] = {
    "id": "int32",
    "store_nbr": "int8",
    "sales": "float32",
    "onpromotion": "int16",
}


def dataframe_memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024**2


def reduce_mem_usage(df: pd.DataFrame, *, copy: bool = False, verbose: bool = True) -> pd.DataFrame:
    """
    Iterate over DataFrame columns and cast numeric dtypes to smaller safe dtypes.

    - integer columns: int16 if range fits, otherwise int32 if range fits
    - float columns: float32
    """
    optimized = df.copy() if copy else df
    start_memory = dataframe_memory_mb(optimized)

    for column in optimized.columns:
        series = optimized[column]

        if is_integer_dtype(series.dtype):
            col_min = series.min()
            col_max = series.max()

            if np.iinfo(np.int16).min <= col_min and col_max <= np.iinfo(np.int16).max:
                optimized[column] = series.astype(np.int16)
            elif np.iinfo(np.int32).min <= col_min and col_max <= np.iinfo(np.int32).max:
                optimized[column] = series.astype(np.int32)
        elif is_float_dtype(series.dtype):
            optimized[column] = series.astype(np.float32)

    end_memory = dataframe_memory_mb(optimized)

    if verbose and start_memory > 0:
        reduction = 100 * (start_memory - end_memory) / start_memory
        print(
            f"Memory usage: {start_memory:.2f} MB -> {end_memory:.2f} MB "
            f"({reduction:.1f}% reduction)"
        )

    return optimized


def downcast_numeric_types(df: pd.DataFrame, *, copy: bool = False) -> pd.DataFrame:
    """
    Reduce numeric column sizes with pandas downcast rules.

    - float64 -> float32 when values fit
    - int64/int32 -> the smallest signed integer dtype that fits
    """
    optimized = df.copy() if copy else df

    for column in optimized.columns:
        series = optimized[column]

        if is_float_dtype(series.dtype):
            optimized[column] = pd.to_numeric(series, downcast="float")
        elif is_integer_dtype(series.dtype):
            optimized[column] = pd.to_numeric(series, downcast="integer")

    return optimized


def optimize_dataframe_memory(
    df: pd.DataFrame,
    *,
    convert_objects_to_category: bool = False,
    copy: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Downcast numeric columns and optionally convert object columns to category.
    """
    optimized = df.copy() if copy else df
    start_memory = dataframe_memory_mb(optimized)

    optimized = reduce_mem_usage(optimized, copy=False, verbose=False)

    if convert_objects_to_category:
        for column in optimized.columns:
            if is_object_dtype(optimized[column].dtype):
                optimized[column] = optimized[column].astype("category")

    end_memory = dataframe_memory_mb(optimized)

    if verbose and start_memory > 0:
        reduction = 100 * (start_memory - end_memory) / start_memory
        print(
            f"Memory usage: {start_memory:.2f} MB -> {end_memory:.2f} MB "
            f"({reduction:.1f}% reduction)"
        )

    return optimized


def load_oil_data(
    csv_path: str | Path = RAW_DATA_DIR / "oil.csv",
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Load oil.csv and preprocess it according to the project oil config.
    """
    oil = pd.read_csv(
        Path(csv_path),
        parse_dates=["date"],
        dtype={"dcoilwtico": "float32"},
        low_memory=False,
    )

    config = replace(DEFAULT_CONFIG, OIL_START_DATE=start_date, OIL_END_DATE=end_date)
    return preprocess_oil(oil, config)


def preprocess_oil(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Normalize oil prices using config-driven calendar expansion and fill strategy.

    Supported strategies:
    - ffill: weekends and market holidays inherit the prior trading day's price
    - interpolate: interpolate along the daily time index
    """
    oil = df.copy()
    oil["date"] = pd.to_datetime(oil["date"])
    oil = oil.sort_values("date")

    if config.OIL_START_DATE is None:
        start = oil["date"].min()
    else:
        start = pd.Timestamp(config.OIL_START_DATE)

    if config.OIL_END_DATE is None:
        end = oil["date"].max()
    else:
        end = pd.Timestamp(config.OIL_END_DATE)

    if config.EXPAND_OIL_CALENDAR:
        daily_calendar = pd.DataFrame({"date": pd.date_range(start=start, end=end, freq="D")})
        oil = daily_calendar.merge(oil, on="date", how="left")
    else:
        oil = oil[(oil["date"] >= start) & (oil["date"] <= end)].copy()

    if config.OIL_FILL_STRATEGY == "ffill":
        oil["dcoilwtico"] = oil["dcoilwtico"].ffill()
    elif config.OIL_FILL_STRATEGY == "interpolate":
        oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear")
    else:
        raise ValueError(
            f"Unsupported OIL_FILL_STRATEGY: {config.OIL_FILL_STRATEGY}. "
            "Use 'ffill' or 'interpolate'."
        )

    oil["dcoilwtico"] = oil["dcoilwtico"].astype("float32")

    return oil


def preprocess_train(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Expand train data to a continuous daily calendar and zero-fill configured
    store-closure dates such as Christmas.
    """
    train = df.copy()
    train["date"] = pd.to_datetime(train["date"])
    train = train.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

    if not config.EXPAND_TRAIN_CALENDAR:
        return train

    calendar = pd.DataFrame(
        {"date": pd.date_range(train["date"].min(), train["date"].max(), freq="D")}
    )
    combinations = (
        train[["store_nbr", "family"]]
        .drop_duplicates()
        .sort_values(["store_nbr", "family"])
        .reset_index(drop=True)
    )

    expanded = calendar.merge(combinations, how="cross").merge(
        train,
        on=["date", "store_nbr", "family"],
        how="left",
    )

    synthetic_rows = expanded["id"].isna()
    closed_monthdays = expanded["date"].dt.strftime("%m-%d").isin(config.TRAIN_CLOSED_MONTHDAYS)
    closed_missing_rows = synthetic_rows & closed_monthdays
    unexpected_missing_rows = synthetic_rows & ~closed_monthdays

    if unexpected_missing_rows.any():
        unexpected_dates = (
            expanded.loc[unexpected_missing_rows, "date"]
            .dt.strftime("%Y-%m-%d")
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            "Unexpected missing train rows outside configured closed dates: "
            f"{unexpected_dates}"
        )

    if closed_missing_rows.any():
        next_id = int(train["id"].max()) + 1
        new_ids = np.arange(next_id, next_id + int(closed_missing_rows.sum()), dtype=np.int64)
        expanded.loc[closed_missing_rows, "id"] = new_ids
        expanded.loc[closed_missing_rows, "sales"] = config.TRAIN_CLOSED_DAY_SALES_FILL_VALUE
        expanded.loc[closed_missing_rows, "onpromotion"] = (
            config.TRAIN_CLOSED_DAY_ONPROMOTION_FILL_VALUE
        )

    expanded["id"] = expanded["id"].astype("int32")
    expanded["store_nbr"] = expanded["store_nbr"].astype("int8")
    expanded["sales"] = expanded["sales"].astype("float32")
    expanded["onpromotion"] = expanded["onpromotion"].astype("int16")

    return expanded[["id", "date", "store_nbr", "family", "sales", "onpromotion"]]


def resolve_train_parquet_path(
    csv_path: str | Path = RAW_DATA_DIR / "train.csv",
    config: Config = DEFAULT_CONFIG,
) -> Path:
    parquet_path = Path(config.TRAIN_PARQUET_PATH)

    if parquet_path.is_absolute():
        return parquet_path

    return Path(csv_path).resolve().parent / parquet_path


def save_train_parquet(
    df: pd.DataFrame,
    parquet_path: str | Path = DEFAULT_CONFIG.TRAIN_PARQUET_PATH,
) -> Path:
    parquet_path = Path(parquet_path)
    df.to_parquet(parquet_path, index=False)
    return parquet_path


def load_train_csv(
    csv_path: str | Path = RAW_DATA_DIR / "train.csv",
    *,
    chunksize: int | None = None,
    convert_family_to_category: bool = True,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    """
    Load Kaggle Store Sales train data with parquet caching and memory-safe defaults.

    When the parquet cache exists, it is loaded via pd.read_parquet(). Otherwise the
    CSV is preprocessed once and written to train_optimized.parquet for future loads.
    """
    read_csv_kwargs = {
        "parse_dates": ["date"],
        "dtype": TRAIN_DTYPE_HINTS,
        "low_memory": False,
    }
    csv_path = Path(csv_path)
    parquet_path = resolve_train_parquet_path(csv_path, DEFAULT_CONFIG)

    if DEFAULT_CONFIG.USE_TRAIN_PARQUET_CACHE and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        df["date"] = pd.to_datetime(df["date"])
    else:
        df = pd.read_csv(csv_path, **read_csv_kwargs)
        df = preprocess_train(df, DEFAULT_CONFIG)
        if DEFAULT_CONFIG.USE_TRAIN_PARQUET_CACHE:
            save_train_parquet(df, parquet_path)

    if convert_family_to_category:
        df["family"] = df["family"].astype("category")

    df = optimize_dataframe_memory(df, verbose=True if chunksize is None else False)

    if chunksize is None:
        return df

    def _chunk_iterator() -> Iterator[pd.DataFrame]:
        for start in range(0, len(df), chunksize):
            yield df.iloc[start : start + chunksize].copy()

    return _chunk_iterator()


if __name__ == "__main__":
    sample = load_train_csv(chunksize=250_000)
    first_chunk = next(sample)
    print(first_chunk.dtypes)
    print(f"First chunk memory usage: {dataframe_memory_mb(first_chunk):.2f} MB")
