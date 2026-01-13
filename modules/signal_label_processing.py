import numpy as np
from scipy.signal import argrelextrema
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from modules.chart import generate_signal_plot


def prepare_signal(
    raw_data,
    method: str = "ma_crossover",        # ✅ default = MA crossover
    ma_fast: int = 9,                    # ✅ fast MA period
    ma_slow: int = 21,                   # ✅ slow MA period
    ma_type: str = "ema",                # ✅ "ema" or "sma"
    min_diff: float = 0.0003,            # ✅ minor crossover ignore threshold
    confirm_bars: int = 2,               # ✅ N bars confirm then signal
    shift_delay: int = 1,                # ✅ act on next candle (realistic)
    apply_low_vol_filter: bool = True,   # ✅ remove low ATR noise
    low_vol_percentile: int = 20,        # ✅ ATR percentile threshold
    apply_slope_filter: bool = True,     # ✅ remove bad slope signals
    slope_look_ahead: int = 24,          # ✅ slope check horizon
    slope_threshold: float = 0.0,        # ✅ slope threshold
):
    """
    ✅ Create final dataset with a ready-to-train 'Signal' column.

    Signal Generation (MA Crossover):
        +1 => fast MA > slow MA
        -1 => fast MA < slow MA
         0 => noise / hold

    Filters:
        - low volatility filter (ATR based)
        - slope filter (trend confirmation)
        - shift_delay (execution realism)
    """

    # ------------------------------
    # 1) SIGNAL GENERATION
    # ------------------------------
    if method.lower() == "ma_crossover":  # ✅ main requirement
        df = generate_ma_crossover_signals(
            raw_data,                     # raw OHLC dataframe
            fast=ma_fast,                 # fast MA period
            slow=ma_slow,                 # slow MA period
            ma_type=ma_type,              # ema/sma
            min_diff=min_diff,            # ignore minor crossovers
            confirm_bars=confirm_bars,    # confirm noise control
        )
    else:
        # ⚠️ legacy fallback: if your dataset already had "Signal"
        df = signal_propagate(shift_signals(raw_data))  # propagate & shift
        df = prior_signal_making_zero(df)               # remove flip noise

    # ------------------------------
    # 2) OPTIONAL FILTERS (WinRate boost)
    # ------------------------------
    if apply_low_vol_filter:  # ✅ remove trades in very low volatility
        df = remove_low_volatility_signals(
            df,
            threshold_percentile=low_vol_percentile,
            atr_period=14,
        )

    if apply_slope_filter:  # ✅ keep only slope-confirmed trades
        df = filter_by_slope(
            df,
            look_ahead=slope_look_ahead,
            slope_threshold=slope_threshold,
        )

    # ------------------------------
    # 3) SHIFT SIGNALS (realistic execution)
    # ------------------------------
    if shift_delay and int(shift_delay) > 0:
        df = shift_signals(df, delay=int(shift_delay))  # act next candle

    return df  # ✅ final output

def generate_ma_crossover_signals(
    df,
    fast: int = 9,
    slow: int = 21,
    ma_type: str = "ema",
    min_diff: float = 0.0003,
    confirm_bars: int = 2,
):
    """
    ✅ Moving Average Crossover Signal generator.

    Rules:
        Buy  (+1) => fast MA > slow MA
        Sell (-1) => fast MA < slow MA
        Hold ( 0) => minor crossover (noise)

    Noise Handling:
        - min_diff  : |fast-slow|/close < min_diff => Hold
        - confirm_bars : signal must persist N bars
    """

    df = df.copy()  # ✅ do not modify original df

    if "close" not in df.columns:  # ✅ safety check
        raise ValueError("Missing required column: close")

    # -----------------------------
    # 1) Compute MA fast/slow
    # -----------------------------
    if ma_type.lower() == "sma":  # ✅ SMA
        df["MA_fast"] = df["close"].rolling(int(fast)).mean()  # fast SMA
        df["MA_slow"] = df["close"].rolling(int(slow)).mean()  # slow SMA
    else:  # ✅ EMA default
        df["MA_fast"] = df["close"].ewm(span=int(fast), adjust=False).mean()  # fast EMA
        df["MA_slow"] = df["close"].ewm(span=int(slow), adjust=False).mean()  # slow EMA

    # -----------------------------
    # 2) Basic direction signal
    # -----------------------------
    diff = df["MA_fast"] - df["MA_slow"]  # MA difference
    raw_sig = np.where(diff > 0, 1, np.where(diff < 0, -1, 0)).astype(int)  # +1/-1/0

    # -----------------------------
    # 3) Ignore minor crossovers
    # -----------------------------
    if min_diff and float(min_diff) > 0:
        rel = np.abs(diff) / (df["close"].abs() + 1e-12)  # relative diff
        raw_sig = np.where(rel < float(min_diff), 0, raw_sig).astype(int)  # small diff => hold

    # -----------------------------
    # 4) Confirm bars filter
    # -----------------------------
    if confirm_bars and int(confirm_bars) > 1:
        confirmed = np.zeros_like(raw_sig)  # final confirmed signal
        buf = []  # buffer to check last N bars
        for i, s in enumerate(raw_sig):
            buf.append(int(s))  # push current signal
            if len(buf) > int(confirm_bars):
                buf.pop(0)  # keep buffer size N

            if len(buf) < int(confirm_bars):
                confirmed[i] = 0  # not enough bars => hold
            else:
                confirmed[i] = buf[0] if all(v == buf[0] for v in buf) else 0  # stable? else hold

        raw_sig = confirmed  # replace with confirmed signals

    df["Signal"] = raw_sig  # ✅ final label

    return df  # ✅ return labeled df

def optimize_ma_params(
    df,
    fast_list=(5, 8, 9, 10, 12),
    slow_list=(18, 21, 30, 50),
    ma_type: str = "ema",
    min_diff_list=(0.0, 0.0003, 0.0006),
    confirm_bars: int = 2,
    shift_delay: int = 1,
    cash: float = 10_000,
    commission: float = 0.0002,
):
    """
    ✅ Simple grid-search for MA params based on backtesting results.

    Scoring:
        score = 0.7*winrate + 0.3*return - penalty(if trades too low)

    Returns:
        best_params (dict), results_df (pd.DataFrame)
    """

    import pandas as pd  # local import
    from modules.simulator import run_backtesting_simulator  # local import

    rows = []  # store all param results

    for f in fast_list:  # iterate fast periods
        for s in slow_list:  # iterate slow periods
            if int(f) >= int(s):  # invalid (fast must be smaller)
                continue

            for md in min_diff_list:  # iterate noise threshold
                tmp = generate_ma_crossover_signals(
                    df,
                    fast=int(f),
                    slow=int(s),
                    ma_type=ma_type,
                    min_diff=float(md),
                    confirm_bars=int(confirm_bars),
                )

                if shift_delay and int(shift_delay) > 0:
                    tmp = shift_signals(tmp, delay=int(shift_delay))  # realistic delay

                # run backtest
                try:
                    stats = run_backtesting_simulator(
                        df=tmp,
                        cash=cash,
                        commission=commission,
                        plot=False,
                    )
                    win = float(stats.get("Win Rate [%]", np.nan))  # winrate
                    ret = float(stats.get("Return [%]", np.nan))     # return
                    ntr = float(stats.get("# Trades", np.nan))       # trades
                except Exception:
                    win, ret, ntr = np.nan, np.nan, np.nan  # failure fallback

                penalty = 0.0 if (np.isfinite(ntr) and ntr >= 30) else 15.0  # too few trades penalty
                score = (0.7 * (win if np.isfinite(win) else -999)) + (0.3 * (ret if np.isfinite(ret) else -999)) - penalty

                rows.append({
                    "fast": int(f),
                    "slow": int(s),
                    "min_diff": float(md),
                    "winrate": win,
                    "return": ret,
                    "trades": ntr,
                    "score": score,
                })

    results = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    if len(results) == 0:
        return {"fast": None, "slow": None, "min_diff": None}, results

    best = results.iloc[0].to_dict()  # best row
    best_params = {"fast": int(best["fast"]), "slow": int(best["slow"]), "min_diff": float(best["min_diff"])}

    return best_params, results


def visualize_dataset(df, processed, limit=3000):
    df.reset_index(inplace=True, drop=True)
    generate_signal_plot(df, val_limit=limit)
    generate_signal_plot(generate_signal_only_extrema(df), val_limit=limit)
    generate_signal_plot(shift_signals(df), val_limit=limit)
    generate_signal_plot(signal_propagate(shift_signals(df)), val_limit=limit)

    # processed = remove_low_volatility_signals(
    #     prior_signal_making_zero(
    #         signal_propagate(
    #             shift_signals(df)
    #         )
    #     )
    # )
    generate_signal_plot(processed, val_limit=limit)
    generate_signal_plot(filter_by_slope(processed), val_limit=limit)
    generate_signal_plot(filter_by_slope(processed, look_ahead=30), val_limit=limit)


def filter_by_slope(df, look_ahead=24, slope_threshold=0):
    df = df.copy()
    print(f"Before: {df['Signal'].value_counts()}")

    s = df["Signal"].to_numpy()
    close = df["close"].to_numpy()

    n = look_ahead
    x = np.arange(n)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    signal_idx = np.where(s != 0)[0]

    for i in signal_idx:
        if i + n >= len(close):
            continue

        y = close[i:i+n]
        y_mean = y.mean()

        # Fast LR slope
        slope = ((x - x_mean) * (y - y_mean)).sum() / x_var

        if s[i] == 1 and slope <= slope_threshold:
            s[i] = 0
        elif s[i] == -1 and slope >= -slope_threshold:
            s[i] = 0

    df["Signal"] = s
    print(
        "Filtering BUY/SELL by slope: ",
        np.unique(s, return_counts=True)
    )
    return df


def generate_signal_only_extrema(df, cluster_length=30):
    df = df.copy()

    close = df["close"].to_numpy()
    signal = np.zeros(len(df), dtype=np.int8)

    max_idx = argrelextrema(close, np.greater, order=cluster_length)[0]
    min_idx = argrelextrema(close, np.less, order=cluster_length)[0]

    signal[max_idx] = -1   # Sell
    signal[min_idx] = 1    # Buy

    df["Signal"] = signal
    return df


def generate_consecutive_signal_label(df, col='Signal'):
    df = df.copy()
    signal = df[col].to_numpy(dtype=int)

    # --- Step 1: Propagate last non-zero signal forward ---
    propagated_signal = np.zeros_like(signal)
    last_value = 0
    for i, current_value in enumerate(signal):
        if current_value != 0:
            last_value = current_value
        propagated_signal[i] = last_value

    return propagated_signal


# Propagate signals consecutively
def signal_propagate(df_signals):
    df = df_signals.copy()

    s = df["Signal"]
    df["Signal"] = s.replace(0, np.nan).ffill().fillna(0).astype(int)

    print(f"Filtered Signals After Propagation: {df['Signal'].value_counts()}")
    return df


def prior_signal_making_zero(df_signal, reset_length=5):
    df = df_signal.copy()

    s = df["Signal"].to_numpy()
    s_new = s.copy()

    # Detect sign changes (1 → -1 or -1 → 1)
    flip_idx = np.where(s[1:] * s[:-1] == -1)[0] + 1

    for i in flip_idx:
        start = max(0, i - reset_length)
        s_new[start:i+1] = 0

    df["Signal"] = s_new
    print(f"After nullify prior {reset_length} signal: {np.unique(s_new, return_counts=True)}")
    return df


def shift_signals(df, delay=3):
    """
    Shift non-zero signals forward by `delay` bars (fast, vectorized).
    """
    df = df.copy()

    s = df["Signal"].to_numpy()
    shifted = s.copy()

    # Reset all signals
    s[:] = 0

    if delay < len(s):
        s[delay:] = shifted[:-delay]

    df["Signal"] = s
    print(f"Shift signals forward by delay {delay} bars.")
    return df


def remove_low_volatility_signals(df, threshold_percentile=35, atr_period=14):
    """
    Set signals to 0 when ATR is below a certain percentile threshold (low volatility).
    """
    df = df.copy()

    # Check required columns
    for col in ['high', 'low', 'close', 'Signal']:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Calculate ATR
    atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=atr_period)
    df['ATR'] = atr.average_true_range()

    # Calculate volatility threshold
    atr_threshold = df['ATR'].quantile(threshold_percentile / 100)

    # Mask: where ATR is too low, nullify the signal
    low_volatility = df['ATR'] < atr_threshold
    df.loc[low_volatility, 'Signal'] = 0

    df.drop(columns=['ATR'], inplace=True)

    print(f"Low-volatility threshold (ATR percentile {threshold_percentile}%) = {atr_threshold:.6f}")
    print(f"After nullify prior signal: {df['Signal'].value_counts()}")
    return df


def generate_atr_sma_signals(df, atr_period=14, atr_multiplier=2.0, sma_period=50, low_vol_percentile=35):
    """
    ATR-based breakout signals with SMA trend filter and low-volatility filter.

    df: DataFrame with 'high', 'low', 'close' columns
    atr_period: ATR lookback period
    atr_multiplier: multiplier for ATR breakout
    sma_period: SMA period for trend filter
    low_vol_percentile: percentile to remove low-volatility signals
    """
    df = df.copy()

    # ---------------------
    # ATR Calculation
    # ---------------------
    atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=atr_period)
    df['ATR'] = atr.average_true_range()

    # ---------------------
    # SMA Trend Filter
    # ---------------------
    df['SMA'] = df['close'].rolling(sma_period).mean()

    # ---------------------
    # ATR Breakout Bands
    # ---------------------
    df['Upper_Band'] = df['close'].shift(1) + atr_multiplier * df['ATR']
    df['Lower_Band'] = df['close'].shift(1) - atr_multiplier * df['ATR']

    # ---------------------
    # Initial Signals
    # ---------------------
    df['Signal'] = 0
    df.loc[df['close'] > df['Upper_Band'], 'Signal'] = 1   # Buy
    df.loc[df['close'] < df['Lower_Band'], 'Signal'] = -1  # Sell

    # ---------------------
    # Trend Filter
    # ---------------------
    df.loc[(df['Signal'] == 1) & (df['close'] < df['SMA']), 'Signal'] = 0
    df.loc[(df['Signal'] == -1) & (df['close'] > df['SMA']), 'Signal'] = 0

    # ---------------------
    # Low-volatility Filter
    # ---------------------
    atr_threshold = df['ATR'].quantile(low_vol_percentile / 100)
    df.loc[df['ATR'] < atr_threshold, 'Signal'] = 0

    print(f"Low-volatility threshold (ATR percentile {low_vol_percentile}%) = {atr_threshold:.6f}")
    print(f"Signal counts after trend & volatility filter:\n{df['Signal'].value_counts()}")

    # ---------------------
    # Final Output
    # ---------------------
    return df[['close', 'high', 'low', 'ATR', 'SMA', 'Upper_Band', 'Lower_Band', 'Signal']]


def ema_crossover_signal(df, fast=9, slow=21):
    df = df.copy()
    df['EMA_fast'] = df['close'].ewm(span=fast, adjust=False).mean()
    df['EMA_slow'] = df['close'].ewm(span=slow, adjust=False).mean()
    
    df['Signal'] = 0
    df.loc[df['EMA_fast'] > df['EMA_slow'], 'Signal'] = 1
    df.loc[df['EMA_fast'] < df['EMA_slow'], 'Signal'] = -1
    
    # Optional: remove conflicting signals with trend SMA(50)
    df['SMA50'] = df['close'].rolling(50).mean()
    df.loc[(df['Signal']==1) & (df['close']<df['SMA50']), 'Signal']=0
    df.loc[(df['Signal']==-1) & (df['close']>df['SMA50']), 'Signal']=0
    
    return df[['close','EMA_fast','EMA_slow','SMA50','Signal']]


def bollinger_signal(df, period=20, std_mult=2):
    df = df.copy()
    df['SMA'] = df['close'].rolling(period).mean()
    df['STD'] = df['close'].rolling(period).std()
    df['Upper'] = df['SMA'] + std_mult*df['STD']
    df['Lower'] = df['SMA'] - std_mult*df['STD']
    
    df['Signal'] = 0
    df.loc[df['close'] < df['Lower'], 'Signal'] = 1   # Buy
    df.loc[df['close'] > df['Upper'], 'Signal'] = -1  # Sell
    
    return df[['close','SMA','Upper','Lower','Signal']]


def rsi_signal(df, period=14, lower=30, upper=70):
    df = df.copy()
    df['RSI'] = RSIIndicator(df['close'], period).rsi()
    
    df['Signal'] = 0
    df.loc[df['RSI'] < lower, 'Signal'] = 1
    df.loc[df['RSI'] > upper, 'Signal'] = -1
    
    # Trend filter optional
    df['SMA50'] = df['close'].rolling(50).mean()
    df.loc[(df['Signal']==1) & (df['close']<df['SMA50']), 'Signal']=0
    df.loc[(df['Signal']==-1) & (df['close']>df['SMA50']), 'Signal']=0
    
    return df[['close','RSI','SMA50','Signal']]


def large_engulfing_signal(df, atr_period=14, sma_period=50, min_body_multiplier=0.5):
    """
    Detect large bullish/bearish engulfing candles and generate signals
    df: DataFrame with 'open', 'high', 'low', 'close'
    atr_period: ATR lookback for filtering small candles
    sma_period: SMA period for trend filter
    min_body_multiplier: min candle body size relative to ATR
    """
    df = df.copy()

    # ---------------------
    # ATR filter for candle size
    # ---------------------
    atr = AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=atr_period)
    df['ATR'] = atr.average_true_range()
    
    # Compute candle body
    df['Body'] = abs(df['close'] - df['open'])

    # SMA trend filter
    df['SMA'] = df['close'].rolling(sma_period).mean()

    # Initialize signal
    df['Signal'] = 0

    # Loop over candles to detect engulfing
    for i in range(1, len(df)):
        prev_open = df.loc[df.index[i-1], 'open']
        prev_close = df.loc[df.index[i-1], 'close']
        curr_open = df.loc[df.index[i], 'open']
        curr_close = df.loc[df.index[i], 'close']
        curr_body = df.loc[df.index[i], 'Body']
        curr_atr = df.loc[df.index[i], 'ATR']

        # Minimum body filter
        if curr_body < curr_atr * min_body_multiplier:
            continue

        # Bullish Engulfing
        if (curr_close > curr_open) and (curr_close > prev_open) and (curr_open < prev_close):
            # Trend filter
            if curr_close > df.loc[df.index[i], 'SMA']:
                df.loc[df.index[i], 'Signal'] = 1

        # Bearish Engulfing
        elif (curr_close < curr_open) and (curr_close < prev_open) and (curr_open > prev_close):
            if curr_close < df.loc[df.index[i], 'SMA']:
                df.loc[df.index[i], 'Signal'] = -1

    print(f"Engulfing signals generated: {df['Signal'].value_counts()}")
    return df[['open','high','low','close','ATR','SMA','Body','Signal']]
