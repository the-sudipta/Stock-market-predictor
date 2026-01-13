import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJ = Path(".")  # project root
sys.path.insert(0, str(PROJ))

from modules.preprocessing import rename_col, handling_nan_after_feature_generate, prepare_dataset_for_model
from modules.models import xgbmodel, rfmodel, predict_with_new_dataset

# ---------- Feature generation without 'ta' ----------
def ema(s, span): return s.ewm(span=span, adjust=False).mean()

def macd_hist(close, fast=12, slow=26, signal=9):
    macd = ema(close, fast) - ema(close, slow)
    sig = ema(macd, signal)
    return macd - sig

def rsi_wilder(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - (100 / (1 + rs))

def roc(close, window=10):
    prev = close.shift(window)
    return (close - prev) / (prev + 1e-12) * 100.0

def true_range(high, low, close):
    prev_close = close.shift(1)
    return pd.concat([(high-low).abs(), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)

def atr(high, low, close, window=14):
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1/window, adjust=False, min_periods=window).mean()

def adx(high, low, close, window=14):
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    tr = true_range(high, low, close)
    atr_w = tr.ewm(alpha=1/window, adjust=False, min_periods=window).mean()

    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1/window, adjust=False, min_periods=window).mean() / (atr_w + 1e-12)
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1/window, adjust=False, min_periods=window).mean() / (atr_w + 1e-12)

    dx = 100 * (plus_di - minus_di).abs() / ((plus_di + minus_di) + 1e-12)
    return dx.ewm(alpha=1/window, adjust=False, min_periods=window).mean()

def stoch_kd(high, low, close, window=14, smooth=3):
    ll = low.rolling(window).min()
    hh = high.rolling(window).max()
    k = 100.0 * (close - ll) / ((hh - ll) + 1e-12)
    d = k.rolling(smooth).mean()
    return k, d

def bollinger(close, window=20, n_std=2):
    mid = close.rolling(window).mean()
    std = close.rolling(window).std(ddof=0)
    upper = mid + n_std*std
    lower = mid - n_std*std
    return upper, lower

def obv(close, volume):
    direction = np.sign(close.diff()).fillna(0)
    return (volume * direction).cumsum()

def slope_rolling(series, window=20):
    x = np.arange(window)
    return series.rolling(window).apply(lambda a: np.polyfit(x, a, 1)[0], raw=True)

def extract_features(df):
    df = df.copy()
    df["return_10"] = df["close"].pct_change(10)
    df["sma20"] = df["close"].rolling(20).mean()
    df["sma50"] = df["close"].rolling(50).mean()
    df["ma_alignment"] = (df["sma20"] > df["sma50"]).astype(int)
    df["slope_20"] = slope_rolling(df["close"], 20)
    df["macd_hist"] = macd_hist(df["close"])
    df["adx"] = adx(df["high"], df["low"], df["close"])
    df["rsi"] = rsi_wilder(df["close"])
    df["roc"] = roc(df["close"], 10)
    k, d = stoch_kd(df["high"], df["low"], df["close"])
    df["stoch_k"], df["stoch_d"] = k, d
    df["atr_n"] = atr(df["high"], df["low"], df["close"]) / (df["close"] + 1e-12)
    up, lo = bollinger(df["close"])
    df["bb_width"] = (up - lo) / (df["close"] + 1e-12)
    df["bb_pos"] = (df["close"] - lo) / ((up - lo) + 1e-9)
    df["obv"] = obv(df["close"], df["volume"])
    return df

# ---------- Win-rate simulation (SignalBandStrategy replica) ----------
def winrate_from_signal(df, commission=0.002):
    last_signal = 0
    pos = 0
    entry = None
    wins = 0
    trades = 0
    total_pnl = 0.0

    for _, row in df.iterrows():
        sig = int(row["Signal"])
        px = float(row["close"])
        if sig == 0:
            continue
        if sig != last_signal:
            if pos != 0:
                exit_px = px
                raw = (exit_px - entry) if pos == 1 else (entry - exit_px)
                net = raw - commission*(entry + exit_px)
                total_pnl += net
                trades += 1
                if net > 0:
                    wins += 1
            pos = sig
            entry = px
            last_signal = sig

    # close final open trade
    if pos != 0 and entry is not None:
        exit_px = float(df["close"].iloc[-1])
        raw = (exit_px - entry) if pos == 1 else (entry - exit_px)
        net = raw - commission*(entry + exit_px)
        total_pnl += net
        trades += 1
        if net > 0:
            wins += 1

    win_rate = (wins / trades * 100) if trades else 0.0
    return trades, wins, win_rate, total_pnl

# ---------- Load data ----------
train_path = PROJ / "datasets" / "Cleaned_Signal_EURUSD_for_training_635_635_60000.csv"
test_path  = PROJ / "datasets" / "GBPUSD_H1_20140525_20251021.csv"

train = pd.read_csv(train_path, index_col=0)
rename_col(train)
train_feat = handling_nan_after_feature_generate(extract_features(train))

selected = pd.read_csv(PROJ / "selected_features.csv", header=None).iloc[:, 0].astype(str).tolist()
selected = [c for c in selected if c in train_feat.columns and c != "0"]

X = train_feat[selected]
y = train_feat["Signal"].astype(int)

X_proc, y_map, pipe, sw = prepare_dataset_for_model(X, y, sample_weight=True)

# ---------- Train models ----------
xgb, _ = xgbmodel(X_proc, y_map, sample_weight=sw, report_dir="reports")
rf, _  = rfmodel(X_proc, y_map, sample_weight=sw, report_dir="reports")

# ---------- Test features ----------
test = pd.read_csv(test_path, index_col=0)
rename_col(test)
test_feat = handling_nan_after_feature_generate(extract_features(test.iloc[-10000:].copy()))

X_new = test_feat[selected].copy()

pred_xgb = predict_with_new_dataset(X_new, pipe, xgb, test_feat)
pred_rf  = predict_with_new_dataset(X_new, pipe, rf,  test_feat)

# ---------- Win-rate ----------
xgb_tr, xgb_w, xgb_wr, xgb_pnl = winrate_from_signal(pred_xgb)
rf_tr,  rf_w,  rf_wr,  rf_pnl  = winrate_from_signal(pred_rf)

table = pd.DataFrame([
    {"Model":"XGBoost",       "Trades":xgb_tr, "Wins":xgb_w, "WinRate%":round(xgb_wr,2), "TotalPnL":round(xgb_pnl,4)},
    {"Model":"RandomForest",  "Trades":rf_tr,  "Wins":rf_w,  "WinRate%":round(rf_wr,2),  "TotalPnL":round(rf_pnl,4)},
])

print("\\n=== Win-rate Comparison (SignalBandStrategy replica) ===")
print(table.to_string(index=False))
PY
