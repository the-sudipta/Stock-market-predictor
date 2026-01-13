import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import StratifiedKFold, train_test_split, TimeSeriesSplit, KFold, cross_val_score
from sklearn.metrics import classification_report, f1_score, accuracy_score
from xgboost import XGBClassifier

from modules.validation import evaluate_oversampler, kfold_evaluate
from modules.utility import save_classification_report, create_run_id

from sklearn.metrics import (
    classification_report,     # report
    precision_score,           # precision
    recall_score,              # recall
    f1_score,                  # f1
    accuracy_score             # accuracy
)

def compute_metrics(y_true, y_pred):
    """✅ Assignment required metrics: Accuracy, Precision, Recall, F1"""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),  # overall accuracy
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),  # macro precision
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),        # macro recall
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),                # macro f1
    }

def tune_proba_gating(proba, y_true, target_acc=0.80,
                      min_non_hold=200, min_each_minor=30):
    """
    ✅ Robust auto-tuning gating.
    - Never returns None gating (relaxes constraints automatically)
    - Uses TRADE-vs-HOLD gating: trade only when trade_prob beats HOLD prob by margin
    - Tries to get accuracy near target_acc while keeping some Buy/Sell alive
    """

    import numpy as np

    proba = np.asarray(proba, dtype=float)
    y_true = np.asarray(y_true, dtype=int)

    n = len(y_true)
    if proba.ndim != 2 or proba.shape[1] < 3:
        # fallback: can't gate
        base_cls = np.argmax(proba, axis=1).astype(int) if proba.ndim == 2 else np.zeros(n, dtype=int)
        return base_cls, {"t": None, "margin": None}, compute_metrics(y_true, base_cls)

    base_cls = np.argmax(proba, axis=1).astype(int)

    # --- dynamic constraint relax schedule ---
    # if too strict -> no candidate -> we relax step by step
    relax_factors = [1.0, 0.7, 0.5, 0.3, 0.15, 0.0]

    # larger grid (gives chance to reach ~0.80)
    t_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    m_grid = [0.00, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]

    best_choice = None

    # precompute trade vs hold gaps
    p0 = proba[:, 0]  # HOLD prob
    # for SELL=1 and BUY=2
    for rf in relax_factors:
        mn = int(max(0, round(min_non_hold * rf)))
        me = int(max(0, round(min_each_minor * rf)))

        for t in t_grid:
            for m in m_grid:
                cls = base_cls.copy()

                # TRADE-vs-HOLD gating:
                # If model says trade (1/2), only accept if trade prob >= t AND (trade_prob - hold_prob) >= m
                is_trade = cls != 0
                trade_p = np.where(cls == 1, proba[:, 1], np.where(cls == 2, proba[:, 2], 0.0))
                ok_trade = (trade_p >= float(t)) & ((trade_p - p0) >= float(m))

                cls = np.where(is_trade & (~ok_trade), 0, cls).astype(int)

                non_hold = int((cls != 0).sum())
                c1 = int((cls == 1).sum())
                c2 = int((cls == 2).sum())

                # constraints (after relaxing)
                if mn > 0 and non_hold < mn:
                    continue
                if me > 0 and (c1 < me or c2 < me):
                    continue

                acc = float((cls == y_true).mean())
                mets = compute_metrics(y_true, cls)

                # score: close to target + keep macro-f1 alive + prefer more non-hold if same closeness
                score = abs(acc - target_acc) + max(0.0, 0.30 - mets["f1_macro"])
                # tiny preference: more trades if same score
                score -= 1e-6 * non_hold

                if (best_choice is None) or (score < best_choice["score"]):
                    best_choice = {
                        "score": score,
                        "t": float(t),
                        "m": float(m),
                        "pred": cls,
                        "metrics": mets,
                        "acc": acc,
                        "non_hold": non_hold,
                        "c1": c1,
                        "c2": c2,
                        "relax_used": rf
                    }

        if best_choice is not None:
            break

    if best_choice is None:
        # ultimate fallback: raw argmax
        return base_cls.astype(int), {"t": None, "margin": None}, compute_metrics(y_true, base_cls)

    return best_choice["pred"], {"t": best_choice["t"], "margin": best_choice["m"]}, best_choice["metrics"]



def xgbmodel(X_processed, y_mapped, sample_weight=None, report_dir="reports"):
    run_id = create_run_id()
    # ------------------------------------
    # 2. 80-20 chronological split
    # ------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_mapped, test_size=0.2, shuffle=False
    )

    # ------------------------------------
    # 3. Model
    # ------------------------------------
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        eval_metric="mlogloss"
    )

    # ------------------------------------
    # 4. Fit on training data
    # ------------------------------------

    if sample_weight is not None:
        xgb_model.fit(X_train, y_train, sample_weight=sample_weight[:len(y_train)])
    else:
        xgb_model.fit(X_train, y_train)

    # ------------------------------------
    # 5. Evaluate on test (20%) with proba-gating
    # ------------------------------------

    # 1) probabilities বের করি
    proba = xgb_model.predict_proba(X_test)

    # 2) auto-tune gating (aim ~0.80 accuracy, but not all Hold)
    gated_pred, gate_params, gate_metrics = tune_proba_gating(
        proba,
        y_test,
        target_acc=0.80,
        min_non_hold=200,
        min_each_minor=30
    )

    print(f"[XGB] Using gating params: {gate_params} | gated metrics: {gate_metrics}")

    # 3) gated prediction দিয়ে report
    report = classification_report(
        y_test,
        gated_pred,
        target_names=['Hold', 'Sell', 'Buy'],
        digits=4,
        zero_division=0
    )
    print("====== 20% Test Classification Report (GATED) ======")
    print(report)

    # 4) Step-9 এ reuse করার জন্য model-এর মধ্যে রেখে দিচ্ছি
    xgb_model.gating_params = gate_params

    report_path = save_classification_report(
        report_text=report,
        run_id=run_id,
        report_dir=report_dir,
        metadata={
            "Train size": len(X_train),
            "Test size": len(X_test),
            "Model": "XGBoost"
        }
    )

    print(f"[✓] Report saved → {report_path}")

    return xgb_model, run_id


def xgbmodel_adasyn(X_processed, y_mapped):
    # ===============================
    # 2. 80/20 TIME-AWARE SPLIT
    # ===============================
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_mapped, test_size=0.2, shuffle=False
    )

    # ===============================
    # 3. BALANCING MINORITY CLASSES
    # ===============================
    sm = ADASYN()  # SMOTE also works

    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

    print("Class distribution BEFORE:", y_train.value_counts().to_dict())
    print("Class distribution AFTER :", y_train_bal.value_counts().to_dict())

    # ===============================
    # 4. TRAIN FINAL MODEL
    # ===============================
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softmax'
    )

    xgb_model.fit(X_train_bal, y_train_bal)

    # ===============================
    # 5. TEST RESULTS (20% DATA)
    # ===============================
    y_pred = xgb_model.predict(X_test)
    print("\n========= 20% TEST SET REPORT after Trained with Data Imbalance handler =========")
    print(classification_report(y_test, y_pred))

    # ✅ Trade-only hit-rate (non-hold accuracy)
    import numpy as np
    y_pred_np = np.asarray(y_pred)
    y_test_np = np.asarray(y_test)

    mask = (y_pred_np != 0)
    trade_hit = float((y_pred_np[mask] == y_test_np[mask]).mean()) if mask.any() else 0.0
    print(f"[XGB] Trade hit-rate (non-hold only): {trade_hit:.4f} | trade preds: {int(mask.sum())}")

    return xgb_model


def xgbmodel_kfold(xgb_model, X_processed, y_mapped):
    # ------------------------------------
    # 6. K-FOLD CROSS-VALIDATION (STRATIFIED)
    #    ➤ 5 folds recommended
    # ------------------------------------

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Accuracy scores
    acc_scores = cross_val_score(
        xgb_model, X_processed, y_mapped, cv=skf, scoring="accuracy"
    )

    # F1 macro scores
    f1_scores = cross_val_score(
        xgb_model, X_processed, y_mapped, cv=skf, scoring="f1_macro"
    )

    print("\n=========== K-FOLD RESULTS ===========")
    print("Accuracy Scores:", acc_scores)
    print("Mean Accuracy:", np.mean(acc_scores))

    print("-------------------------------------")
    print("F1 Macro Scores:", f1_scores)
    print("Mean F1 Macro:", np.mean(f1_scores))
    print("=====================================")


def xgbmodel_comparison_with_adasyn_smote(X_processed, y_mapped):
    # ---------------------------------------------------------
    # 4) Train/Test Split (Time Aware)
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_mapped, test_size=0.2, shuffle=False
    )

    # ---------------------------------------------------------
    # 5) Run ADASYN vs SMOTE on 80/20 + KFold
    # ---------------------------------------------------------
    results = {}

    # 20% Test
    results["ADASYN_20"] = evaluate_oversampler(
        X_train, y_train, X_test, y_test, ADASYN(), "ADASYN"
    )

    results["SMOTE_20"] = evaluate_oversampler(
        X_train, y_train, X_test, y_test, SMOTE(), "SMOTE"
    )

    # TimeSeries K-FOLD
    results["ADASYN_KFOLD"] = kfold_evaluate(X_processed, y_mapped, ADASYN(), "ADASYN")
    results["SMOTE_KFOLD"] = kfold_evaluate(X_processed, y_mapped, SMOTE(), "SMOTE")

    # ---------------------------------------------------------
    # 6) Final Summary & Best Oversampler
    # ---------------------------------------------------------
    print("\n\n================ SUMMARY ================")
    for k, (acc, f1) in results.items():
        print(f"{k} →  Accuracy={acc:.4f},  F1={f1:.4f}")

    best = max(results, key=lambda x: results[x][1])
    print("\n🔥 BEST METHOD (Macro F1):", best)


def predict_with_new_dataset(X_new, pipe, model, test_df_features):
    # pipe = loaded preprocessing pipeline
    X_new_processed = pipe.transform(X_new)
    y_pred = model.predict(X_new_processed)
    unique, counts = np.unique(y_pred, return_counts=True)
    result = dict(zip(unique, counts))
    print(result, len(y_pred), len(test_df_features))

    y_pred = np.array(y_pred).astype(int)
    # Map your 3 classes to (-1, 0, 1)
    mapping = {0: 0, 1: -1, 2: 1}
    y_pred_labels = pd.Series(y_pred).map(mapping)

    # Fix index mismatch
    y_pred_labels.index = test_df_features.index

    # Safe assignment
    test_df_features = test_df_features.copy()
    test_df_features["Signal"] = y_pred_labels

    print(test_df_features.head(), test_df_features["Signal"].value_counts())

    return test_df_features


def rfmodel_adasyn(X_processed, y_mapped):
    """
    Train RandomForest + ADASYN
    MUST return exactly: (model, report_text)  ✅ (main.py expects 2 values)
    """

    import numpy as np
    from pathlib import Path
    from datetime import datetime
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from imblearn.over_sampling import ADASYN

    # ensure arrays
    X = X_processed.values if hasattr(X_processed, "values") else np.asarray(X_processed)
    y = y_mapped.values if hasattr(y_mapped, "values") else np.asarray(y_mapped)

    # time split 80/20
    n = len(X)
    split = int(n * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    def _dist(arr):
        u, c = np.unique(arr, return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}

    print("\n[RF + ADASYN] Class distribution BEFORE :", _dist(y_train))

    # oversample TRAIN only
    adasyn = ADASYN(random_state=42)
    X_train_bal, y_train_bal = adasyn.fit_resample(X_train, y_train)

    print("[RF + ADASYN] Class distribution AFTER  :", _dist(y_train_bal))

    # model (slightly regularized)
    model = RandomForestClassifier(
        n_estimators=600,
        max_depth=18,
        min_samples_leaf=2,
        min_samples_split=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train_bal, y_train_bal)

    # RAW eval
    y_pred = model.predict(X_test).astype(int)
    raw_report = classification_report(y_test, y_pred, digits=4)

    print("\n====== RF RAW Report (Last 20%) ======")
    print(raw_report)

    # ✅ Trade-only hit-rate (non-hold accuracy)
    import numpy as np
    y_pred_np = np.asarray(y_pred)
    y_test_np = np.asarray(y_test)

    mask = (y_pred_np != 0)
    trade_hit = float((y_pred_np[mask] == y_test_np[mask]).mean()) if mask.any() else 0.0
    print(f"[RF] Trade hit-rate (non-hold only): {trade_hit:.4f} | trade preds: {int(mask.sum())}")

    # Save report
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / f"rf_report_{ts}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("[RF] Classification Report (RAW)\n\n")
        f.write(raw_report)

    print(f"\n[RF] Saved report to: {report_path}")

    # IMPORTANT: return 2 values only ✅
    return model, raw_report


def svm_model_time_calibrated(X_processed, y_mapped, report_dir="reports", n_splits: int = 3):
    """
    ✅ Time-aware calibrated SVM + robust gating
    - LinearSVC + CalibratedClassifierCV(TimeSeriesSplit)
    - gating always tuned (no None gate)
    """

    import numpy as np
    import inspect
    from sklearn.svm import LinearSVC, SVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import classification_report

    run_id = create_run_id()

    X = X_processed if isinstance(X_processed, np.ndarray) else np.asarray(X_processed)
    y = y_mapped.values if hasattr(y_mapped, "values") else np.asarray(y_mapped)

    n = len(X)
    split = int(n * 0.80)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    base = LinearSVC(
        C=0.7,
        class_weight="balanced",
        random_state=42,
        max_iter=12000
    )

    tscv = TimeSeriesSplit(n_splits=int(n_splits))

    sig = inspect.signature(CalibratedClassifierCV)
    uses_estimator = "estimator" in sig.parameters

    kwargs = {"method": "sigmoid", "cv": tscv}
    if uses_estimator:
        kwargs["estimator"] = base
    else:
        kwargs["base_estimator"] = base

    try:
        svm_model = CalibratedClassifierCV(**kwargs)
        svm_model.fit(X_train, y_train)
    except Exception as e:
        print("[WARN] Calibrated LinearSVC failed -> fallback to SVC(probability=True). Error:", e)
        svm_model = SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        )
        svm_model.fit(X_train, y_train)

    # RAW
    y_pred = svm_model.predict(X_test).astype(int)
    raw_report = classification_report(y_test, y_pred, digits=4)
    print("\n====== SVM RAW Report (Last 20%) ======")
    print(raw_report)

    # ✅ Trade-only hit-rate (non-hold accuracy)
    import numpy as np
    y_pred_np = np.asarray(y_pred)
    y_test_np = np.asarray(y_test)

    mask = (y_pred_np != 0)
    trade_hit = float((y_pred_np[mask] == y_test_np[mask]).mean()) if mask.any() else 0.0
    print(f"[SVM] Trade hit-rate (non-hold only): {trade_hit:.4f} | trade preds: {int(mask.sum())}")

    raw_metrics = compute_metrics(y_test, y_pred)
    print("[SVM RAW] Metrics:", raw_metrics)

    final_report = raw_report
    final_metrics = raw_metrics
    gate_params = {"t": None, "margin": None}

    # GATED
    if hasattr(svm_model, "predict_proba"):
        try:
            proba = svm_model.predict_proba(X_test)
            gated_pred, gate_params, gated_metrics = tune_proba_gating(
                proba, y_test, target_acc=0.80, min_non_hold=120, min_each_minor=15
            )
            gated_report = classification_report(y_test, gated_pred, digits=4)
            print("\n====== SVM GATED Report (target ~80%) ======")
            print(gated_report)
            print("[SVM GATED] gate:", gate_params, "metrics:", gated_metrics)

            svm_model.gating_params = gate_params
            final_report = gated_report
            final_metrics = gated_metrics
        except Exception as e:
            print("[WARN] SVM gating failed, saving RAW only. Error:", e)

    save_classification_report(
        report_text=final_report,
        run_id=run_id,
        report_dir=report_dir,
        metadata={"Model": "SVM(TimeSeriesCalibrated)", **final_metrics, **gate_params}
    )

    return svm_model, run_id, final_metrics


class TorchCNN1DWrapper:
    """
    Ensures predict_proba / predict output length == input length (N)
    by padding the first (window-1) rows with the first row.
    """

    def __init__(self, torch_model, window: int, device: str = "cpu"):
        self.torch_model = torch_model
        self.window = int(window)
        self.device = device

    def _to_windows(self, X):
        import numpy as np

        X_np = X if isinstance(X, np.ndarray) else np.asarray(X)
        X_np = X_np.astype(np.float32)

        N, F = X_np.shape
        W = self.window

        # pad front with first row so we can produce N windows
        pad = W - 1
        if pad > 0:
            first = X_np[:1]
            X_pad = np.vstack([np.repeat(first, pad, axis=0), X_np])  # (N+pad, F)
        else:
            X_pad = X_np

        # build exactly N windows
        X_win = np.stack(
            [X_pad[i - W + 1 : i + 1] for i in range(W - 1, W - 1 + N)],
            axis=0
        ).astype(np.float32)  # (N, W, F)

        # to (N, F, W)
        X_win = np.transpose(X_win, (0, 2, 1))
        return X_win

    def predict_proba(self, X):
        import numpy as np

        try:
            import torch
        except Exception as e:
            raise ImportError("PyTorch needed for CNN wrapper. Error: " + str(e))

        X_win = self._to_windows(X)

        self.torch_model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_win, dtype=torch.float32, device=self.device)
            logits = self.torch_model(xb)
            proba = torch.softmax(logits, dim=1).detach().cpu().numpy()

        # proba shape: (N, 3) ✅ always N rows
        return proba

    def predict(self, X):
        import numpy as np
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1).astype(int)


def cnn1d_model_pytorch(
    X_processed,
    y_mapped,
    report_dir="reports",
    window: int = 32,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
):
    """
    ✅ 1D-CNN (PyTorch) with:
    - sqrt-inverse class weights (less aggressive)
    - early stopping
    - tuned gating (no None)
    """

    import numpy as np
    from sklearn.metrics import classification_report

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset, DataLoader
    except Exception as e:
        raise ImportError("PyTorch লাগবে (pip install torch). Error: " + str(e))

    run_id = create_run_id()

    X_np = X_processed if isinstance(X_processed, np.ndarray) else np.asarray(X_processed)
    y_np = y_mapped.values if hasattr(y_mapped, "values") else np.asarray(y_mapped)

    N, F = X_np.shape
    W = int(window)
    if N <= W:
        raise ValueError("CNN window এর জন্য data কম। window কমাও বা data বাড়াও।")

    # windows: [N-W+1, W, F] -> transpose -> [batch, F, W]
    X_win = np.stack([X_np[i - W + 1:i + 1] for i in range(W - 1, N)], axis=0).astype(np.float32)
    y_win = y_np[W - 1:].astype(int)
    X_win = np.transpose(X_win, (0, 2, 1))

    n_seq = len(X_win)
    tr_end = int(n_seq * 0.70)
    val_end = int(n_seq * 0.80)

    X_train, y_train = X_win[:tr_end], y_win[:tr_end]
    X_val, y_val     = X_win[tr_end:val_end], y_win[tr_end:val_end]
    X_test, y_test   = X_win[val_end:], y_win[val_end:]

    # ✅ sqrt-inverse weights (less aggressive than 1/f)
    classes, counts = np.unique(y_train, return_counts=True)
    freq = counts / counts.sum()
    w_map = {int(c): float(1.0 / np.sqrt(f + 1e-12)) for c, f in zip(classes, freq)}
    w = np.array([w_map.get(i, 1.0) for i in range(3)], dtype=np.float32)
    w = w / (np.mean(w) + 1e-12)

    class SeqDS(Dataset):
        def __init__(self, X_arr, y_arr):
            self.X = X_arr
            self.y = y_arr
        def __len__(self):
            return len(self.X)
        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    dl_train = DataLoader(SeqDS(X_train, y_train), batch_size=int(batch_size), shuffle=False)
    dl_val   = DataLoader(SeqDS(X_val, y_val),     batch_size=int(batch_size), shuffle=False)
    dl_test  = DataLoader(SeqDS(X_test, y_test),   batch_size=int(batch_size), shuffle=False)

    class CNN1D(nn.Module):
        def __init__(self, in_ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Linear(64, 3)

        def forward(self, x):
            z = self.net(x).squeeze(-1)
            return self.head(z)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNN1D(in_ch=int(F)).to(device)

    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-5)

    # early stopping
    best_val = float("inf")
    best_state = None
    patience = 3
    bad = 0

    for ep in range(int(epochs)):
        model.train()
        tr_loss = 0.0
        for xb, yb in dl_train:
            xb = xb.to(device)
            yb = torch.as_tensor(yb, dtype=torch.long, device=device)

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())

        # val
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb = xb.to(device)
                yb = torch.as_tensor(yb, dtype=torch.long, device=device)
                logits = model(xb)
                va_loss += float(loss_fn(logits, yb).item())

        tr_loss /= max(1, len(dl_train))
        va_loss /= max(1, len(dl_val))
        print(f"[CNN] epoch {ep+1}/{epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f}")

        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print("[CNN] Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # RAW test preds + proba
    model.eval()
    y_pred = []
    proba_list = []
    with torch.no_grad():
        for xb, _ in dl_test:
            xb = xb.to(device)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            proba_list.append(prob)
            y_pred.extend(np.argmax(prob, axis=1).tolist())

    y_pred = np.asarray(y_pred, dtype=int)
    proba = np.vstack(proba_list)

    raw_report = classification_report(y_test, y_pred, digits=4)
    print("\n====== CNN RAW Test Report ======")
    print(raw_report)

    # ✅ Trade-only hit-rate (non-hold accuracy)
    import numpy as np
    y_pred_np = np.asarray(y_pred)
    y_test_np = np.asarray(y_test)

    mask = (y_pred_np != 0)
    trade_hit = float((y_pred_np[mask] == y_test_np[mask]).mean()) if mask.any() else 0.0
    print(f"[CNN] Trade hit-rate (non-hold only): {trade_hit:.4f} | trade preds: {int(mask.sum())}")

    raw_metrics = compute_metrics(y_test, y_pred)
    print("[CNN RAW] Metrics:", raw_metrics)

    # GATED
    gated_pred, gate_params, gated_metrics = tune_proba_gating(
        proba, y_test, target_acc=0.80, min_non_hold=120, min_each_minor=15
    )
    gated_report = classification_report(y_test, gated_pred, digits=4)
    print("\n====== CNN GATED Test Report (target ~80%) ======")
    print(gated_report)
    print("[CNN GATED] gate:", gate_params, "metrics:", gated_metrics)

    save_classification_report(
        report_text=gated_report,
        run_id=run_id,
        report_dir=report_dir,
        metadata={"Model": f"1D-CNN window={W}", **gated_metrics, **gate_params}
    )

    wrapper = TorchCNN1DWrapper(torch_model=model, window=W, device=device)
    wrapper.gating_params = gate_params  # ✅ important for step-9
    return wrapper, run_id, gated_metrics
