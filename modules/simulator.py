import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy


class SignalBandStrategy(Strategy):
    """
    Improvements vs old version:
    1) exit_on_hold=True হলে signal==0 এ open position close করবে (WinRate/Trades realistic হবে)
    2) confirm_bars + cooldown_bars দিয়ে noisy flipping কমাবে
    3) ATR-based SL/TP optional (FX এ helpful)
    4) max_hold_bars দিয়ে trade infinite hold হবে না
    """

    # ---- strategy params (tune these) ----
    exit_on_hold = False  # ✅ hold(0) এ position close করবে না
    confirm_bars = 2  # ✅ noisy flip কম
    cooldown_bars = 2  # ✅ খুব ঘন ঘন trade কমাবে

    atr_period = 14
    sl_atr = 2.0
    tp_atr = 3.0

    max_hold_bars = 24 * 30   # ~30 days if H1 data

    def init(self):
        self.last_signal = 0
        self.last_trade_i = -10_000
        self.entry_i = None

        # ATR compute (needs High/Low/Close)
        h = pd.Series(self.data.High)
        l = pd.Series(self.data.Low)
        c = pd.Series(self.data.Close)

        prev_c = c.shift(1)
        tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_period).mean()

        # backtesting.py indicator holder
        self.atr = self.I(lambda x: x, atr.bfill().values)

        # signal confirmation buffer
        self.sig_buf = []

    def _confirmed_signal(self, s: int) -> int:
        self.sig_buf.append(int(s))
        if len(self.sig_buf) > int(self.confirm_bars):
            self.sig_buf.pop(0)

        if len(self.sig_buf) < int(self.confirm_bars):
            return 0

        # all same?
        if all(v == self.sig_buf[0] for v in self.sig_buf):
            return self.sig_buf[0]
        return 0

    def next(self):
        raw_sig = int(self.data.Signal[-1])
        sig = self._confirmed_signal(raw_sig)

        i = len(self.data.Close) - 1

        # 1) Exit on Hold (important!)
        if sig == 0:
            if self.exit_on_hold and self.position:
                self.position.close()
                self.entry_i = None
                self.last_signal = 0
            return

        # 2) Max holding time safety
        if self.position and self.entry_i is not None:
            if (i - self.entry_i) >= int(self.max_hold_bars):
                self.position.close()
                self.entry_i = None
                self.last_signal = 0
                # continue; allow new entry same bar if you want, but we return to keep it clean
                return

        # 3) Cooldown to reduce rapid flip
        if (i - self.last_trade_i) < int(self.cooldown_bars):
            return

        # 4) Only act when signal changes
        if sig == self.last_signal:
            return

        # close old position
        if self.position:
            self.position.close()
            self.entry_i = None

        price = float(self.data.Close[-1])
        atr = float(self.atr[-1]) if self.atr is not None else 0.0
        if not np.isfinite(atr) or atr <= 0:
            atr = 0.0005  # fallback for FX

        # SL/TP
        if sig == 1:  # Buy
            sl = price - self.sl_atr * atr
            tp = price + self.tp_atr * atr
            self.buy(sl=sl, tp=tp)
        elif sig == -1:  # Sell
            sl = price + self.sl_atr * atr
            tp = price - self.tp_atr * atr
            self.sell(sl=sl, tp=tp)

        self.last_signal = sig
        self.last_trade_i = i
        self.entry_i = i

def run_backtesting_simulator(
        df,
        cash=10000,
        commission=0.002,
        plot=False,
        finalize_trades=True,
        confirm_bars=None,
        cooldown_bars=None,
        exit_on_hold=None,
        max_hold_bars=None
):

    import pandas as pd
    from backtesting import Backtest

    if "Date" not in df.columns and (df.index.name == "Date" or "Date" in df.index.names):
        # Date exists only as index -> make it a column
        df = df.reset_index()

    if "Date" not in df.columns:
        raise ValueError("Please provide Date and Time included data for appropriate simulation.")

    df = df.copy()

    # ✅ If Date is ALSO an index level, drop the index to avoid ambiguity
    if df.index.name == "Date" or "Date" in df.index.names:
        df = df.reset_index(drop=True)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    if len(df) == 0:
        raise ValueError("No valid Date rows left after parsing. Cannot backtest.")

    # ✅ sort + drop duplicates
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    # Backtesting lib wants OHLCV names
    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    }
    df_new = df.rename(columns=rename_map)

    # ✅ set index properly
    df_new = df_new.set_index("Date")

    # -----------------------------------------
    # ✅ Allow overriding strategy parameters
    # (very useful for Step-9 predicted signals)
    # -----------------------------------------
    old_params = {
        "confirm_bars": SignalBandStrategy.confirm_bars,
        "cooldown_bars": SignalBandStrategy.cooldown_bars,
        "exit_on_hold": SignalBandStrategy.exit_on_hold,
        "max_hold_bars": SignalBandStrategy.max_hold_bars,
    }

    if confirm_bars is not None:
        SignalBandStrategy.confirm_bars = int(confirm_bars)
    if cooldown_bars is not None:
        SignalBandStrategy.cooldown_bars = int(cooldown_bars)
    if exit_on_hold is not None:
        SignalBandStrategy.exit_on_hold = bool(exit_on_hold)
    if max_hold_bars is not None:
        SignalBandStrategy.max_hold_bars = int(max_hold_bars)


    bt = Backtest(
        df_new,
        SignalBandStrategy,
        cash=cash,
        commission=commission,
        exclusive_orders=True,
        finalize_trades=finalize_trades
    )

    stats = bt.run()

    # -----------------------------------------
    # ✅ Restore original strategy params
    # -----------------------------------------
    SignalBandStrategy.confirm_bars = old_params["confirm_bars"]
    SignalBandStrategy.cooldown_bars = old_params["cooldown_bars"]
    SignalBandStrategy.exit_on_hold = old_params["exit_on_hold"]
    SignalBandStrategy.max_hold_bars = old_params["max_hold_bars"]


    if plot:
        bt.plot(resample=False)

    return stats

