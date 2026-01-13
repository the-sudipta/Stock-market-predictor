import os
import pandas as pd


def load_dataset(data_directory, file_name):
    # 1. Full path inside provided directory
    file_loc = os.path.join(data_directory, file_name)

    if os.path.exists(file_loc):
        return pd.read_csv(file_loc, index_col=0)

    # 2. Try loading from ./datasets/ (current directory fallback)
    fallback_dir = os.path.join(os.curdir, "datasets")
    fallback_path = os.path.join(fallback_dir, file_name)

    if os.path.exists(fallback_path):
        print(f"Warning: File not found in '{data_directory}', loaded from fallback '{fallback_dir}'")
        return pd.read_csv(fallback_path, index_col=0)

    # 3. File not found anywhere → raise error
    raise FileNotFoundError(
        f"\nDataset file '{file_name}' not found.\n"
        f"Searched locations:\n"
        f"  → {file_loc}\n"
        f"  → {fallback_path}\n\n"
        f"Please download the dataset and place it inside:\n"
        f"  ✔ {data_directory}\n"
        f"or\n"
        f"  ✔ {fallback_dir}\n"
    )


def load_test_dataset(test_file_path):
    # read full csv, keep all columns
    df = pd.read_csv(test_file_path)

    # strip spaces in column names
    df.columns = [c.strip() for c in df.columns]

    # normalize OHLCV names (case-insensitive)
    colmap = {c.lower(): c for c in df.columns}

    rename_map = {}
    if "open" in colmap:   rename_map[colmap["open"]] = "open"
    if "high" in colmap:   rename_map[colmap["high"]] = "high"
    if "low" in colmap:    rename_map[colmap["low"]]  = "low"
    if "close" in colmap:  rename_map[colmap["close"]] = "close"
    if "volume" in colmap: rename_map[colmap["volume"]] = "volume"

    df = df.rename(columns=rename_map)

    # ✅ keep time column; convert to real datetime "Date"
    # Your file has "time" (lowercase) as the first column.
    colmap = {c.lower(): c for c in df.columns}
    time_col = None
    for key in ["date", "datetime", "timestamp", "time"]:
        if key in colmap:
            time_col = colmap[key]
            break

    if time_col is None:
        raise ValueError(f"No time/date column found in CSV. Columns: {list(df.columns)}")

    # parse string datetime like "5/26/2014 12:00"
    df["Date"] = pd.to_datetime(df[time_col], errors="coerce")

    # fallback if needed (some exports use day/month)
    if df["Date"].isna().mean() > 0.2:
        df["Date"] = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)

    if df["Date"].isna().all():
        raise ValueError(
            f"Time column '{time_col}' exists but could not be parsed into datetime."
        )

    # optional: drop duplicate Time column if you have both 'time' and 'Time'
    # (but keep the original time_col if you want)
    # df.drop(columns=[c for c in ["Time"] if c in df.columns and c != time_col], inplace=True)

    return df