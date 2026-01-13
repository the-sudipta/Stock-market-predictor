import os
import joblib
import argparse
import uuid
from datetime import datetime
from pathlib import Path


def save_model(pipe, features, models):
    """
    ✅ Save preprocessing + selected features + ALL trained models.

    models can be:
        - single sklearn model
        - dict of models (xgb/rf/svm/cnn)
    """

    models_path = os.path.join(os.getcwd(), "models")  # models directory

    if not os.path.exists(models_path):  # check folder
        raise OSError("Model directory not found")

    joblib.dump(pipe, os.path.join(models_path, "preprocessing_pipe.pkl"))        # save preprocessing
    joblib.dump(features, os.path.join(models_path, "selected_features.pkl"))     # save features list

    if not isinstance(models, dict):  # if single model, wrap it
        models = {"xgb_raw": models}

    for name, model in models.items():  # iterate each model
        # torch wrapper: has .model (torch nn.Module)
        if hasattr(model, "model") and "torch" in str(type(model.model)).lower():
            try:
                import torch
                torch.save(model.model.state_dict(), os.path.join(models_path, f"{name}.pt"))  # save state_dict
            except Exception as e:
                print(f"[WARN] torch save failed for {name}: {e}")
        else:
            joblib.dump(model, os.path.join(models_path, f"{name}.pkl"))  # save sklearn model

    # backward compatibility
    if "xgb_raw" in models:
        joblib.dump(models["xgb_raw"], os.path.join(models_path, "xgb_model.pkl"))

    print("✅ Models saved successfully.")


def load_model():
    """
    ✅ Load preprocessing + selected features + saved models.

    Returns:
        pipe, selected_features, models_dict
    """

    models_path = os.path.join(os.getcwd(), "models")  # models folder

    if not os.path.exists(models_path):
        raise OSError("Directory not found. Model directory missing.")

    pipe = joblib.load(os.path.join(models_path, "preprocessing_pipe.pkl"))            # load pipe
    selected_features = joblib.load(os.path.join(models_path, "selected_features.pkl")) # load features

    models = {}  # dict of models

    for fname in os.listdir(models_path):  # scan folder
        if fname.endswith(".pkl") and fname not in {"preprocessing_pipe.pkl", "selected_features.pkl"}:
            key = fname.replace(".pkl", "")  # model name
            try:
                models[key] = joblib.load(os.path.join(models_path, fname))  # load model
            except Exception:
                pass

    if "xgb_model" in models and "xgb_raw" not in models:
        models["xgb_raw"] = models["xgb_model"]  # backward map

    if len(models) == 0:
        raise OSError("No saved models found.")

    return pipe, selected_features, models


def find_project_root(marker=".project_root"):
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / marker).exists():
            return parent
    raise RuntimeError("Project root not found")


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def create_run_id():
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def prepare_report_dir(report_dir):
    os.makedirs(report_dir, exist_ok=True)


def save_classification_report(
    report_text,
    run_id,
    report_dir="reports",
    metadata=None
):
    prepare_report_dir(report_dir)

    path = os.path.join(
        report_dir,
        f"classification_report_{run_id}.txt"
    )

    with open(path, "w") as f:
        f.write("XGBoost Classification Report\n")
        f.write(f"Run ID: {run_id}\n")

        if metadata:
            for k, v in metadata.items():
                f.write(f"{k}: {v}\n")

        f.write("\n")
        f.write(report_text)

    return path

