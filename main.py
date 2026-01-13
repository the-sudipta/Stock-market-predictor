#!/usr/bin/env python
# coding: utf-8

import os
import pandas as pd
import argparse

from modules.dataset_loader import load_dataset, load_test_dataset
from modules.preprocessing import (
    rename_col,
    handling_nan_after_feature_generate,
    prepare_dataset_for_model
)
from modules.chart import generate_signal_plot
from modules.signal_label_processing import (
    prepare_signal,
    visualize_dataset
)
from modules.feature_generate import extract_fast_features
from modules.feature_selection import select_best_features
from modules.models import (
    xgbmodel,
    xgbmodel_adasyn,
    xgbmodel_kfold,
    xgbmodel_comparison_with_adasyn_smote,
    rfmodel_adasyn,
    predict_with_new_dataset
)
from modules.simulator import run_backtesting_simulator
from modules.utility import (
    load_model,
    save_model,
    find_project_root,
    str2bool
)

from modules.models import (
    xgbmodel,
    rfmodel_adasyn,
    svm_model_time_calibrated,   # ✅ ADD
    cnn1d_model_pytorch,         # ✅ ADD
    predict_with_new_dataset
)

from modules.signal_label_processing import (
    prepare_signal,
    optimize_ma_params   # ✅ ADD
)

from modules.chart import generate_signal_plot, generate_multi_model_signal_plot




# ---------------------------
# VISUALIZATION
# ---------------------------


class SignalMLPipeline:
    """
    A full end-to-end ML pipeline for generating signals,
    feature extraction, feature selection and model training/testing.
    """

    def __init__(self, data_dir_, file_name_, test_file_path_, n_features=20, visualize=False):
        self.visualize = visualize
        self.y = None
        self.X = None
        self.data_dir = data_dir_
        self.file_name = file_name_
        self.test_file_path = test_file_path_
        self.n_features = n_features

        # Will be filled during pipeline
        self.raw_data = None
        self.dataset = None
        self.df_features = None
        self.selected_features = None
        # self.pipe = None
        # self.model = None

        self.models = {}
        self.pipes = {}

        # step map (int → function)
        self.step_functions = {
            1: ("load", self.load_and_prepare_raw_data),
            2: ("label", self.generate_labels),
            3: ("simulation", self._simulation),
            4: ("visualize", self.visualize_current_dataset),  # ← moved here
            5: ("features", self.extract_features),
            6: ("select", self._feature_selection_wrapper),
            7: ("train", self._train_wrapper),
            8: ("save", self.save),
            9: ("test", self.test_new_dataset)
        }

    # ---------------------------
    # VISUALIZATION WRAPPER
    # ---------------------------
    def visualize_current_dataset(self):
        if not self.visualize:
            print(">>> Visualization disabled (use --visualize true)")
            return

        print(">>> Visualizing dataset with all preprocessing steps...")
        if not hasattr(self, "dataset") or self.dataset is None:
            print("[!] dataset missing → generating labels")
            self.generate_labels()

        visualize_dataset(self.raw_data, self.dataset)

    # wrappers for functions with return values
    def _feature_selection_wrapper(self):
        self.X, self.y = self.feature_selection()

    def _simulation(self):
        simulation_results = run_backtesting_simulator(
            df=self.dataset,
            cash=10000,
            commission=0.00005,  # ✅ FX-like
            confirm_bars=2,
            cooldown_bars=2,
            exit_on_hold=True,
            max_hold_bars=24 * 7
        )

        print(simulation_results)

    def _train_wrapper(self):
        if not hasattr(self, "X") or not hasattr(self, "y"):
            raise RuntimeError(
                "Features are not generated yet. Run step 4 (select) before step 5 (train)."
            )
        self.train_model(self.X, self.y)

    # ---------------------------------------------------
    # Flexible pipeline with start/end control
    # ---------------------------------------------------
    def run_pipeline(self, start_step_=1, end_step_=9):
        print(f"\n>>> Running pipeline from step {start_step_} to {end_step_}\n")

        for step in range(start_step_, end_step_ + 1):
            if not hasattr(self, "raw_data"):
                print("Auto-running Step 1: LOAD (required for LABEL)")
                self.load_and_prepare_raw_data()

            if not hasattr(self, "dataset"):
                print("Auto-running Step 2: LABEL (required for FEATURES)")
                self.generate_labels()

            # dependency for STEP 4 (feature selection)
            if step == 4:
                if not hasattr(self, "df_features"):
                    print("Auto-running Step 3: FEATURES (required for SELECT)")
                    self.extract_features()

            # dependency for STEP 5 (training)
            if step == 5:
                if not hasattr(self, "X"):
                    print("Auto-running Step 4: SELECT (required for TRAIN)")
                    self._feature_selection_wrapper()

            step_name, func = self.step_functions[step]
            print(f"=== Step {step}: {step_name.upper()} ===")
            func()

    # ---------------------------
    # LOAD + CLEAN DATA
    # ---------------------------
    def load_and_prepare_raw_data(self):
        print("Loading dataset...")
        dt = load_dataset(self.data_dir, self.file_name)
        dt = rename_col(dt)
        self.raw_data = dt
        print(self.raw_data.head(), self.raw_data['Signal'].value_counts())

    # ---------------------------
    # SIGNAL GENERATION
    # ---------------------------
    def generate_labels(self):
        print("Generating labels from raw data...")

        self.dataset = prepare_signal(self.raw_data)
        save_path = os.path.join(self.data_dir, 'cleaned_generated_signal.csv')

        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        self.dataset.to_csv(save_path, index=False)
        print(f"Dataset with generated Signal saved at {save_path}")

    # ---------------------------
    # FEATURE EXTRACTION + CLEANING
    # ---------------------------
    def extract_features(self):
        print("Extracting features...")
        df_feat = extract_fast_features(self.dataset)
        df_feat = handling_nan_after_feature_generate(df_feat)
        self.df_features = df_feat

    # ---------------------------
    # FEATURE SELECTION
    # ---------------------------
    def feature_selection(self):
        print("Performing feature selection...")

        df = self.df_features.dropna(subset=["Signal"]).copy()
        X = df.drop(columns=["Signal"])
        y = df["Signal"]
        X = X.fillna(X.mean())

        selected_features, votes, masks, pipe = select_best_features(X, y, self.n_features)
        selected_features = selected_features[selected_features != "time"]

        self.selected_features = list(selected_features)
        self.pipe = pipe

        # Save internally
        self.X = X
        self.y = y

        pd.Series(self.selected_features).to_csv("selected_features.csv", index=False)
        print("Selected Features:", self.selected_features)

        return X, y

    # ---------------------------
    # TRAIN MODEL
    # ---------------------------
    def train_model(self, X, y):
        """
        ✅ Train all required models:
            - XGB
            - RF
            - SVM (must)
            - 1D-CNN (must)
        """

        x_selected = X[self.selected_features]  # take selected columns only

        x_processed, y_mapped, pipe, sample_weight_ = prepare_dataset_for_model(
            x_selected, y, sample_weight=True
        )

        self.pipe = pipe  # store preprocessing
        self.pipes = {"shared": pipe}  # shared pipe for all models

        # -----------------------------
        # 1) XGBoost
        # -----------------------------
        print("Training XGBoost...")
        xgb_model, _ = xgbmodel(x_processed, y_mapped, sample_weight_)

        # -----------------------------
        # 2) RandomForest (ADASYN)
        # -----------------------------
        print("Training RandomForest (ADASYN)...")
        rf_model, _ = rfmodel_adasyn(x_processed, y_mapped)

        # -----------------------------
        # 3) SVM (Required)
        # -----------------------------
        print("Training SVM (calibrated)...")
        svm_model, _, _ = svm_model_time_calibrated(x_processed, y_mapped)

        # -----------------------------
        # 4) 1D-CNN (Required)
        # -----------------------------
        print("Training 1D-CNN (PyTorch)...")
        cnn_model, _, _ = cnn1d_model_pytorch(
            x_processed, y_mapped,
            window=32,
            epochs=10
        )

        self.models = {  # store all models
            "xgb_raw": xgb_model,
            "rf_adasyn": rf_model,
            "svm_cal": svm_model,
            "cnn1d": cnn_model
        }

        self.model = xgb_model  # default (for compatibility)

        print("✅ Models trained:", list(self.models.keys()))

    # ---------------------------
    # SAVE + LOAD MODEL
    # ---------------------------
    def save(self):
        save_model(self.pipe, self.selected_features, self.model)

    def load(self):
        self.pipe, self.selected_features, self.model = load_model()
        print("Model loaded successfully.")

    # ---------------------------
    # TESTING ON NEW DATA
    # ---------------------------
    def test_new_dataset(self):
        import pandas as pd
        import numpy as np

        # -----------------------------
        # Helper: extract Date safely from raw df
        # -----------------------------
        def _extract_date_series(df: pd.DataFrame):
            colmap = {c.lower(): c for c in df.columns}
            candidates = [colmap[k] for k in ["date", "datetime", "timestamp", "time"] if k in colmap]
            if not candidates:
                return None

            best_dt, best_ok = None, -1
            for c in candidates:
                s = df[c]

                if pd.api.types.is_numeric_dtype(s):
                    dt = pd.to_datetime(s, unit="s", errors="coerce")
                    ok = dt.notna().sum()
                    if ok < int(len(s) * 0.5):
                        dt2 = pd.to_datetime(s, unit="ms", errors="coerce")
                        ok2 = dt2.notna().sum()
                        if ok2 > ok:
                            dt, ok = dt2, ok2
                else:
                    dt = pd.to_datetime(s, errors="coerce")
                    ok = dt.notna().sum()
                    if ok < int(len(s) * 0.5):
                        dt2 = pd.to_datetime(s, errors="coerce", dayfirst=True)
                        ok2 = dt2.notna().sum()
                        if ok2 > ok:
                            dt, ok = dt2, ok2

                if ok > best_ok:
                    best_ok = ok
                    best_dt = dt

            return best_dt

        # -----------------------------
        # Helper: proba-gating -> Signal {-1,0,1}
        # -----------------------------
        def _signals_from_proba(pipe, model, X_df, t=0.70, margin=0.10):
            """
            Returns signals in {-1,0,1}
            Safe for CNN/window models (proba length may be < len(X_df))
            """
            Xp = pipe.transform(X_df)

            if not hasattr(model, "predict_proba"):
                pred = model.predict(Xp).astype(int)
                mapping = {0: 0, 1: -1, 2: 1}
                return pd.Series(pred, index=X_df.index).map(mapping).astype(int)

            proba = np.asarray(model.predict_proba(Xp))
            best = np.max(proba, axis=1)
            top2 = np.partition(proba, -2, axis=1)[:, -2]
            gap = best - top2
            cls = np.argmax(proba, axis=1).astype(int)

            # gate low confidence => Hold
            cls = np.where((best < float(t)) | (gap < float(margin)), 0, cls).astype(int)

            # hard align length to X_df
            n_idx = len(X_df.index)
            n_pred = len(cls)

            if n_pred < n_idx:
                pad = n_idx - n_pred
                cls_full = np.zeros(n_idx, dtype=int)
                cls_full[pad:] = cls
                cls = cls_full
            elif n_pred > n_idx:
                cls = cls[-n_idx:]

            mapping = {0: 0, 1: -1, 2: 1}
            return pd.Series(cls, index=X_df.index).map(mapping).astype(int)

        # -----------------------------
        # Helper: adaptive gating (relax if too few trades)
        # -----------------------------
        def _adaptive_signals(pipe, model, X_df, t0=0.85, m0=0.20, tries=8):
            """
            Relax gating if too few non-hold.
            min_non_hold proportional (NOT fixed)
            """
            n = len(X_df)
            min_non_hold = max(30, int(0.003 * n))  # ~0.3% bars

            t = float(t0)
            m = float(m0)
            last_sig = None

            for _ in range(int(tries)):
                sig = _signals_from_proba(pipe, model, X_df, t=t, margin=m)
                non_hold = int((sig != 0).sum())
                if non_hold >= min_non_hold:
                    return sig, t, m

                t = max(0.65, t - 0.03)
                m = max(0.00, m - 0.02)
                last_sig = sig

            fallback_sig = _signals_from_proba(pipe, model, X_df, t=0.70, margin=0.05)
            return (last_sig if last_sig is not None else fallback_sig), t, m

        # -----------------------------
        # Helper: trend alignment filter
        # -----------------------------
        def _trend_filter(sig: pd.Series, feat_df: pd.DataFrame):
            trend = np.where(feat_df["MA_fast"] > feat_df["MA_slow"], 1, -1)
            out = sig.values.copy()
            out[(out == 1) & (trend != 1)] = 0
            out[(out == -1) & (trend != -1)] = 0
            return pd.Series(out, index=sig.index).astype(int)

        # -----------------------------
        # Helper: build "ground-truth" signal on test set (for accuracy)
        # -----------------------------
        def _build_true_signal_for_accuracy(df_raw_aligned: pd.DataFrame):
            """
            External dataset usually has no Signal column.
            We generate Signal using SAME prepare_signal() rules to get pseudo ground-truth.
            """
            try:
                df_tmp = df_raw_aligned.copy()
                if "Signal" not in df_tmp.columns:
                    df_tmp["Signal"] = 0

                df_tmp = prepare_signal(df_tmp)  # uses your training label rules
                if "Signal" not in df_tmp.columns:
                    return None

                y_true = pd.Series(df_tmp["Signal"].astype(int).values, index=df_raw_aligned.index)

                # safety: NaN -> 0
                y_true = y_true.fillna(0).astype(int)
                return y_true
            except Exception as e:
                print("[WARN] Could not generate true Signal for accuracy on test set. Error:", e)
                return None

        # -----------------------------
        # Load external test dataset
        # -----------------------------
        print(f"Loading external test dataset... {self.test_file_path}")
        raw_test_df = load_test_dataset(self.test_file_path)

        date_series = _extract_date_series(raw_test_df)

        test_df = rename_col(raw_test_df)
        if test_df is None:
            test_df = raw_test_df.copy()

        # attach Date
        if "Date" not in test_df.columns:
            if date_series is None:
                raise ValueError("Test CSV has no usable date/time column (date/time/timestamp).")
            if len(date_series) != len(test_df):
                date_series = date_series.iloc[-len(test_df):].reset_index(drop=True)
                test_df = test_df.reset_index(drop=True)
            test_df["Date"] = date_series.values

        # clean Date
        test_df["Date"] = pd.to_datetime(test_df["Date"], errors="coerce")
        before = len(test_df)
        test_df = test_df.dropna(subset=["Date"]).copy()
        test_df = test_df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        dropped = before - len(test_df)
        if dropped > 0:
            print(f"[WARN] Dropped {dropped} rows due to invalid/duplicate Date.")

        # last N rows
        N = 10000
        slice_df = test_df.iloc[-N:, :].copy()

        # -----------------------------
        # Feature extraction on test data
        # -----------------------------
        print("Extracting features from test dataset...")
        feat_df = extract_fast_features(slice_df)
        feat_df = handling_nan_after_feature_generate(feat_df)

        # ensure MA_fast & MA_slow exists
        if ("MA_fast" not in feat_df.columns) or ("MA_slow" not in feat_df.columns):
            feat_df["close"] = pd.to_numeric(feat_df["close"], errors="coerce")
            feat_df["MA_fast"] = feat_df["close"].ewm(span=9, adjust=False).mean()
            feat_df["MA_slow"] = feat_df["close"].ewm(span=21, adjust=False).mean()
            print("[FIX] Added missing MA_fast/MA_slow in test dataset.")

        # load models if needed
        if (not getattr(self, "selected_features", None)) or (not hasattr(self, "models")) or (not self.models):
            loaded = load_model()
            if isinstance(loaded, tuple) and len(loaded) == 3:
                self.pipe, self.selected_features, third = loaded
                self.models = third if isinstance(third, dict) else {"xgb_raw": third}
            else:
                raise ValueError("load_model() return format unexpected. Check modules/utility.py")
            self.model = self.models.get("xgb_raw", next(iter(self.models.values())))

        if not hasattr(self, "pipes") or not self.pipes:
            self.pipes = {"shared": self.pipe}

        # handle missing features safely
        missing = [f for f in self.selected_features if f not in feat_df.columns]
        if missing:
            print(f"[WARN] Missing features in test dataset: {missing}")
            for f in missing:
                feat_df[f] = 0.0

        X = feat_df[self.selected_features].copy()

        # align base df for backtesting
        df_bt_base = slice_df.tail(len(X)).copy()
        df_bt_base["Date"] = pd.to_datetime(df_bt_base["Date"], errors="coerce")
        df_bt_base = df_bt_base.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        if len(df_bt_base) != len(X):
            n = min(len(df_bt_base), len(X))
            df_bt_base = df_bt_base.tail(n).copy()
            X = X.tail(n).copy()
            feat_df = feat_df.tail(n).copy()

        # ✅ Build pseudo ground-truth signal for accuracy (same length as X)
        y_true_sig = _build_true_signal_for_accuracy(df_bt_base)
        if y_true_sig is None or len(y_true_sig) != len(X):
            print("[WARN] Accuracy will be NaN (no valid ground-truth Signal on test set).")
            y_true_sig = None

        default_gating = {
            "xgb_raw": {"t": 0.90, "margin": 0.10},
            "rf_adasyn": {"t": 0.90, "margin": 0.10},
            "svm_cal": {"t": 0.90, "margin": 0.10},
            "cnn1d": {"t": 0.92, "margin": 0.12},
        }

        summary = []
        results = {}

        for model_name, model in self.models.items():
            pipe = self.pipes.get("shared", self.pipe)

            g = getattr(model, "gating_params", None)
            if not isinstance(g, dict) or (g.get("t") is None) or (g.get("margin") is None):
                g = default_gating.get(model_name, {"t": 0.90, "margin": 0.10})

            print(f"\n=== MODEL TEST: {model_name} ===")
            print(f"Predicting signals... (t0={g['t']}, margin0={g['margin']})")

            sig, used_t, used_m = _adaptive_signals(pipe, model, X, t0=g["t"], m0=g["margin"])
            print(f"[USED] t={used_t:.2f}, margin={used_m:.2f}")

            sig = _trend_filter(sig, feat_df)
            print(sig.value_counts())

            # ✅ Accuracy (signal-label accuracy) on test set
            acc = np.nan
            trade_hit = np.nan
            if y_true_sig is not None and len(y_true_sig) == len(sig):
                yt = y_true_sig.values.astype(int)
                yp = sig.values.astype(int)

                acc = float((yp == yt).mean())

                mask_trade = (yp != 0)
                if int(mask_trade.sum()) > 0:
                    trade_hit = float((yp[mask_trade] == yt[mask_trade]).mean())

            # backtesting
            df_bt = df_bt_base.copy()
            df_bt["Signal"] = sig.values

            bt_stats = run_backtesting_simulator(
                df=df_bt,
                cash=10000,
                commission=0.00005,
                plot=False,
                confirm_bars=2,  # stricter
                cooldown_bars=3,  # reduce overtrading
                exit_on_hold=True,
                max_hold_bars=24 * 5
            )

            print(bt_stats)

            trades = float(bt_stats.get("# Trades", np.nan))

            summary.append({
                "Model": model_name,
                "#Trades": trades,
                "Accuracy": float(acc) if np.isfinite(acc) else np.nan,
                "TradeHitRate": float(trade_hit) if np.isfinite(trade_hit) else np.nan,  # optional but helpful
                "Return%": float(bt_stats.get("Return [%]", np.nan)),
            })

            out_df = feat_df.copy().reset_index(drop=True)
            out_df["Signal"] = sig.values
            results[model_name] = out_df

        print("\n=== MODEL COMPARISON (Backtesting + Accuracy) ===")
        summary_df = pd.DataFrame(summary)
        print(summary_df.to_string(index=False))

        first_key = next(iter(results.keys()))
        print(f"\nPlotting signals for: {first_key}")
        generate_signal_plot(results[first_key], val_limit=10000)

        print("\nPlotting ALL models signals in one image...")
        generate_multi_model_signal_plot(results, val_limit=10000, save_path="reports/all_models_signals.png")

        return results

    # ---------------------------
    # RUN FULL PIPELINE
    # ---------------------------
    def run_full_pipeline(self):
        self.load_and_prepare_raw_data()
        self.generate_labels()
        self.extract_features()
        X, y = self.feature_selection()
        self.train_model(X, y)
        self.save()
        self.test_new_dataset()

        print("\nPipeline completed successfully.")


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Signal ML Pipeline")

    parser.add_argument("--start", type=str, default="1", help="Start step (number or name)")
    parser.add_argument("--end", type=str, default="9", help="End step (number or name)")
    parser.add_argument("--visualize", type=str2bool, default=False, help="Enable visualization (true/false)")

    args = parser.parse_args()

    step_map = {
        "load": 1,
        "label": 2,
        "simulation": 3,
        "visualize": 4,
        "features": 5,
        "select": 6,
        "train": 7,
        "save": 8,
        "test": 9
    }


    def convert_step(x):
        if x.isdigit():
            return int(x)
        return step_map[x.lower()]


    start_step = convert_step(args.start)
    end_step = convert_step(args.end)

    # Configure paths
    PROJECT_ROOT = find_project_root()
    DATASETS_DIR = PROJECT_ROOT / "datasets"

    if os.path.exists(DATASETS_DIR):
        data_dir = DATASETS_DIR
    else:
        data_dir = r"D:\PERSONAL\Master's\AIUB\Foundation_in_Computer_Programming\PROJECT\Foundation_Project_G02\datasets"

    training_file = "Cleaned_Signal_EURUSD_for_training_635_635_60000.csv"
    test_file = os.path.join(data_dir, 'GBPUSD_H1_20140525_20251021.csv')

    # Create pipeline instance
    pipeline = SignalMLPipeline(
        data_dir_=data_dir,
        file_name_=training_file,
        test_file_path_=test_file,
        n_features=20,
        visualize=args.visualize
    )

    # Run with step control
    pipeline.run_pipeline(start_step, end_step)
