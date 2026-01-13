import pandas as pd
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer


def rename_col(df):
    # normalize column names (trim spaces)
    df.columns = [c.strip() for c in df.columns]

    # rename OHLCV to lowercase (keep other columns)
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # case-insensitive lookup for time/date
    colmap = {c.lower(): c for c in df.columns}

    # if Date already exists, just ensure datetime and return
    if "date" in colmap:
        date_col = colmap["date"]
        df["Date"] = pd.to_datetime(df[date_col], errors="coerce")
        return df

    # pick a time-like column
    time_col = None
    for key in ["time", "timestamp", "datetime"]:
        if key in colmap:
            time_col = colmap[key]
            break

    if time_col is None:
        # no time column; just return as-is (caller may handle)
        return df

    s = df[time_col]

    # If numeric => unix epoch (seconds or ms)
    if pd.api.types.is_numeric_dtype(s):
        dt = pd.to_datetime(s, unit="s", errors="coerce")
        # fallback: milliseconds
        if dt.isna().mean() > 0.5:
            dt = pd.to_datetime(s, unit="ms", errors="coerce")
        df["Date"] = dt
        return df

    # If string/object => parse normally (NO unit)
    dt = pd.to_datetime(s, errors="coerce")

    # fallback dayfirst (optional)
    if dt.isna().mean() > 0.5:
        dt = pd.to_datetime(s, errors="coerce", dayfirst=True)

    df["Date"] = dt
    return df


def handling_nan_after_feature_generate(df_f):
    # 1. Drop rows with NA and ensure a deep copy
    df_f_no_NAN = df_f.dropna().copy()

    # 2. Identify non-numeric columns
    non_numeric_cols = df_f_no_NAN.select_dtypes(exclude=['number']).columns

    # 3. Drop non-numeric columns safely
    if len(non_numeric_cols) > 0:
        df_f_no_NAN = df_f_no_NAN.drop(columns=list(non_numeric_cols), errors='ignore')

    return df_f_no_NAN


def prepare_dataset_for_model(X_selected, y, sample_weight=False):
    # Refit preprocessing only on selected features
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", MinMaxScaler(feature_range=(0, 1)))
    ])

    X_processed = pipe.fit_transform(X_selected)
    y_mapped = y.map({-1: 1, 0: 0, 1: 2})

    if not sample_weight:
        return X_processed, y_mapped, pipe
    else:
        return X_processed, y_mapped, pipe, class_weight_balance(y)


def class_weight_balance(y):
    classes = np.array([-1, 0, 1])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    class_weight = dict(zip(classes, weights))
    sample_weight = np.array([class_weight[label] for label in y])
    return sample_weight

