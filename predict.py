"""Predict labels from a trusted, locally trained pipeline.

Only load pipeline.joblib files you produced yourself: joblib/pickle can
execute arbitrary code when loading an untrusted file.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from src.training import feature_frame, hidden_features


def load_bundle(model_dir):
    path = model_dir / "pipeline.joblib"
    if not path.is_file():
        raise SystemExit(f"Model not found: {path}. Train it first with train.py.")
    return joblib.load(path)


def transform(bundle, model_dir, frame, batch_size=1024):
    features = feature_frame(frame)
    missing = [c for c in bundle["feature_columns"] if c not in features.columns]
    if missing:
        raise SystemExit(f"Input CSV is missing {len(missing)} feature column(s): {', '.join(missing[:10])}")
    x = bundle["preprocessor"].transform(features[bundle["feature_columns"]]).astype(np.float32)
    if bundle["model"] in ("H1", "H2"):
        from tensorflow.keras.models import load_model
        extractor = load_model(model_dir / "extractor.keras", compile=False)
        return extractor.predict(x[:, None, :], batch_size=batch_size, verbose=0)
    if bundle["model"] in ("H3", "H4"):
        return hidden_features(bundle["extractor"], x)
    return bundle["extractor"].transform(x)


def predict(bundle, model_dir, frame, threshold=None):
    threshold = bundle["threshold"] if threshold is None else threshold
    probability = bundle["classifier"].predict_proba(transform(bundle, model_dir, frame))[:, 1]
    result = pd.DataFrame({"probability_attack": probability,
                           "predicted_label": (probability >= threshold).astype(int)})
    if "id" in frame.columns:
        result.insert(0, "id", frame["id"].to_numpy())
    return result


def evaluate(labels, predicted):
    return {"rows": int(len(labels)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "precision_attack": float(precision_score(labels, predicted, zero_division=0)),
            "recall_attack": float(recall_score(labels, predicted, zero_division=0)),
            "f1_attack": float(f1_score(labels, predicted, zero_division=0))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Decision threshold in ]0, 1[ (default: the one stored with the model, 0.5)")
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    bundle = load_bundle(args.model_dir)
    original = pd.read_csv(args.input)
    result = predict(bundle, args.model_dir, original, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")
    if "label" in original.columns:
        # Labels present (e.g. the official test set): report scores alongside predictions.
        scores = evaluate(original["label"].to_numpy(), result["predicted_label"].to_numpy())
        print(json.dumps(scores, indent=2))
    return result


if __name__ == "__main__":
    main()
