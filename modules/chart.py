import matplotlib.pyplot as plt


def generate_signal_plot(data_plot, val_limit=5000000):
    df = data_plot.iloc[:val_limit, :].copy()

    # Auto-detect close column
    close_col = None
    for col in df.columns:
        if col.lower() == "close":
            close_col = col
            break

    if close_col is None:
        raise KeyError("No 'Close' or 'close' column found in dataframe.")

    # Plot Close Prices and signals
    plt.figure(figsize=(10, 7))
    plt.plot(df.index, df[close_col], c='black', alpha=0.7,
             label='Close Price', linewidth=0.5)

    # Combine Buy and Sell Signals
    if "Signal" not in df.columns:
        raise KeyError("No 'Signal' column found in dataframe.")

    signals = df[df['Signal'] != 0]

    # Plot Sell Signals
    sell_signals = signals[signals['Signal'] == -1]
    plt.scatter(sell_signals.index, sell_signals[close_col],
                c='red', label='Sell Signal', marker='o', s=14)

    # Plot Buy Signals
    buy_signals = signals[signals['Signal'] == 1]
    plt.scatter(buy_signals.index, buy_signals[close_col],
                c='blue', label='Buy Signal', marker='o', s=14)

    # Chart Customization
    plt.title('Buy/Sell Signals on Close Price', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Close Price', fontsize=12)
    plt.xticks(rotation=45, fontsize=10)
    plt.grid(which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend(title='Signal Type')
    plt.tight_layout()
    plt.show()

# modules/chart.py

def generate_multi_model_signal_plot(results: dict, val_limit: int = 10000,
                                     save_path: str = None, show: bool = True):
    """
    Plot ALL models' Buy/Hold/Sell signals in ONE image.

    results: dict like {model_name: df}
        df must contain: ["Signal"] and preferably ["Date"] and ["close"]
        Signal values should be in {-1, 0, 1}
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    import matplotlib.patches as mpatches

    if not isinstance(results, dict) or len(results) == 0:
        raise ValueError("results dict empty. Pass results from test_new_dataset().")

    model_names = list(results.keys())

    # ---------- build base timeline from first model ----------
    base = results[model_names[0]].copy()

    # ensure Signal exists
    if "Signal" not in base.columns:
        raise ValueError(f"Base df has no 'Signal' column for model: {model_names[0]}")

    # Date axis
    if "Date" in base.columns:
        base["Date"] = pd.to_datetime(base["Date"], errors="coerce")
        base = base.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        x_dates = base["Date"].copy()
        use_date_axis = True
    else:
        base = base.reset_index(drop=True)
        x_dates = pd.Series(np.arange(len(base)), name="idx")
        use_date_axis = False

    # close column
    if "close" in base.columns:
        close_col = "close"
    else:
        close_candidates = [c for c in base.columns if c.lower() in ("close", "closeprice")]
        if not close_candidates:
            raise ValueError("No 'close' column found in base df. Ensure close is kept in results dfs.")
        close_col = close_candidates[0]

    # ---------- crop last val_limit ----------
    T = len(base)
    use_T = min(int(val_limit), T)
    base = base.iloc[-use_T:].reset_index(drop=True)
    x_dates = x_dates.iloc[-use_T:].reset_index(drop=True)

    close = pd.to_numeric(base[close_col], errors="coerce").ffill().bfill()
    close = close.values

    # ---------- build signal matrix aligned by Date ----------
    sig_mat = []
    for name in model_names:
        df = results[name].copy()

        if "Signal" not in df.columns:
            raise ValueError(f"Model '{name}' df has no 'Signal' column.")

        if use_date_axis and ("Date" in df.columns):
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

            merged = pd.merge(
                base[["Date"]],
                df[["Date", "Signal"]],
                on="Date",
                how="left"
            )
            sig = merged["Signal"].fillna(0).astype(int).values
        else:
            # fallback: assume same order/length
            sig = df["Signal"].astype(int).values
            if len(sig) < use_T:
                pad = use_T - len(sig)
                sig = np.concatenate([np.zeros(pad, dtype=int), sig])
            sig = sig[-use_T:]

        # ensure only -1/0/1
        sig = np.where(sig > 0, 1, np.where(sig < 0, -1, 0)).astype(int)
        sig_mat.append(sig)

    sig_mat = np.vstack(sig_mat)  # [n_models, T]

    # ---------- ✅ readability FIX: auto downsample/bin signals if too many columns ----------
    # Too many bars => looks like barcode; we compress time-axis while keeping meaning
    MAX_COLS = 2000
    if use_T > MAX_COLS:
        factor = int(np.ceil(use_T / MAX_COLS))
        new_T = int(np.ceil(use_T / factor))

        # bin close: take last close in each bin
        close_b = []
        dates_b = []
        sig_b = []

        for k in range(new_T):
            s = k * factor
            e = min((k + 1) * factor, use_T)
            if s >= e:
                continue

            close_b.append(close[e - 1])

            if use_date_axis:
                dates_b.append(x_dates.iloc[e - 1])
            else:
                dates_b.append(e - 1)

            # bin each model row by dominant signal count inside bin
            # (avoids "too much red" just because there are many small bars)
            block = sig_mat[:, s:e]  # [M, bin]
            buy_cnt = (block == 1).sum(axis=1)
            sell_cnt = (block == -1).sum(axis=1)

            # dominant rule: whichever count is larger; tie => 0 (mixed/uncertain)
            dom = np.where(buy_cnt > sell_cnt, 1, np.where(sell_cnt > buy_cnt, -1, 0)).astype(int)
            sig_b.append(dom)

        close = np.asarray(close_b, dtype=float)
        x_dates = pd.Series(dates_b)
        sig_mat = np.stack(sig_b, axis=1)  # [M, new_T]
        use_T = sig_mat.shape[1]

    # ---------- plot ----------
    # colors: Sell=-1 (red), Hold=0 (light gray), Buy=+1 (green)
    cmap = ListedColormap(["#d62728", "#e6e6e6", "#2ca02c"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    fig_h = 4.2 + 0.55 * len(model_names)
    fig, (ax_price, ax_sig) = plt.subplots(
        2, 1, figsize=(16, fig_h), sharex=True,
        gridspec_kw={"height_ratios": [3, max(1, int(0.8 * len(model_names)))]}
    )

    ax_price.plot(np.arange(use_T), close, linewidth=1.0)
    ax_price.set_title("Close Price + All Models Signals (Sell=-1, Hold=0, Buy=+1)")
    ax_price.grid(True, alpha=0.2)

    ax_sig.imshow(sig_mat + 1, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax_sig.set_yticks(np.arange(len(model_names)))
    ax_sig.set_yticklabels(model_names)
    ax_sig.set_ylabel("Models")

    # x-ticks as dates (only a few)
    ticks = np.linspace(0, use_T - 1, 7, dtype=int)
    if use_date_axis:
        labels = pd.to_datetime(x_dates.iloc[ticks]).dt.strftime("%Y-%m-%d").tolist()
    else:
        labels = [str(int(t)) for t in ticks]

    ax_sig.set_xticks(ticks)
    ax_sig.set_xticklabels(labels, rotation=0)
    ax_sig.set_xlabel("Time")

    # legend
    legend_patches = [
        mpatches.Patch(color="#d62728", label="Sell (-1)"),
        mpatches.Patch(color="#e6e6e6", label="Hold (0)"),
        mpatches.Patch(color="#2ca02c", label="Buy (+1)"),
    ]
    ax_sig.legend(handles=legend_patches, loc="upper right", frameon=True)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=160)
        print(f"[✓] Saved multi-model signal plot → {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
