"""Phase 1 (Tasks C1 & C2): Data audit, stratified 80/20 split, and baseline classical router.

Usage:
    python -m src.phase1_audit_and_classical
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    DESKS,
    HALDEN_SAMPLE_CSV,
    MLFLOW_DIR,
    RANDOM_SEED,
)


def run_audit(df: pd.DataFrame) -> dict:
    """Compute all five required C1 audit measures on halden_sample.csv."""
    desk_counts = df["desk"].value_counts()
    desk_shares = (desk_counts / len(df)).round(4).to_dict()
    majority_desk = str(desk_counts.index[0])
    majority_acc = round(float(desk_counts.iloc[0] / len(df)), 4)

    lengths = df["narrative"].astype(str).str.len()
    median_len = float(lengths.median())
    p99_len = float(lengths.quantile(0.99))

    mask_share = round(float(df["narrative"].astype(str).str.contains("XXXX", regex=False).mean()), 4)

    first60 = df["narrative"].astype(str).str[:60]
    shared_first60_count = int(first60.duplicated(keep=False).sum())

    summary = {
        "total_rows": int(len(df)),
        "desk_counts": {k: int(v) for k, v in desk_counts.to_dict().items()},
        "desk_shares": desk_shares,
        "majority_desk": majority_desk,
        "majority_baseline_accuracy": majority_acc,
        "narrative_length_median": median_len,
        "narrative_length_p99": p99_len,
        "mask_token_xxxx_share": mask_share,
        "shared_first_60_chars_count": shared_first60_count,
    }
    return summary


def save_confusion_matrix(y_true, y_pred, labels: list[str], out_png: Path, out_csv: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_csv)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("Classical Baseline Confusion Matrix (Held-Out 20%)")
    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(HALDEN_SAMPLE_CSV)

    # --- C1: Audit ---
    audit = run_audit(df)
    audit_path = ARTIFACTS_DIR / "audit_summary.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=== C1: Data Audit (halden_sample.csv) ===")
    print(f"Total rows: {audit['total_rows']}")
    print(f"Majority desk: {audit['majority_desk']} (baseline accuracy = {audit['majority_baseline_accuracy']:.4f})")
    print(f"Narrative length: median = {audit['narrative_length_median']:.1f}, p99 = {audit['narrative_length_p99']:.1f}")
    print(f"Share containing 'XXXX': {audit['mask_token_xxxx_share']:.4f}")
    print(f"Narratives sharing first 60 chars: {audit['shared_first_60_chars_count']}")
    print("Desk shares:")
    for desk, share in audit["desk_shares"].items():
        print(f"  - {desk:20s}: {share:.4f} ({audit['desk_counts'][desk]})")

    # --- C1: Stratified 80/20 Split ---
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df["desk"],
    )
    print(f"\nStratified split (seed={RANDOM_SEED}): train={len(train_df)}, test={len(test_df)}")

    # --- C2: TF-IDF + Logistic Regression Baseline ---
    tfidf_params = {
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 50000,
        "sublinear_tf": True,
    }
    clf_params = {
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": None,
        "random_state": RANDOM_SEED,
    }

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(**clf_params)),
        ]
    )

    pipeline.fit(train_df["narrative"].astype(str), train_df["desk"])
    preds = pipeline.predict(test_df["narrative"].astype(str))

    acc = float(accuracy_score(test_df["desk"], preds))
    macro_f1 = float(f1_score(test_df["desk"], preds, average="macro"))

    cm_png = ARTIFACTS_DIR / "classical_baseline_cm.png"
    cm_csv = ARTIFACTS_DIR / "classical_baseline_cm.csv"
    save_confusion_matrix(test_df["desk"], preds, DESKS, cm_png, cm_csv)

    model_path = ARTIFACTS_DIR / "classical_baseline.pkl"
    with model_path.open("wb") as f:
        pickle.dump(pipeline, f)

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")

    with mlflow.start_run(run_name="C2_classical_tfidf_logreg_baseline"):
        mlflow.log_params(
            {
                "model_type": "tfidf_logistic_regression",
                "split_type": "stratified_80_20",
                "random_state": RANDOM_SEED,
                **{f"tfidf_{k}": str(v) for k, v in tfidf_params.items()},
                **{f"clf_{k}": str(v) for k, v in clf_params.items()},
            }
        )
        mlflow.log_metrics({"heldout_accuracy": acc, "heldout_macro_f1": macro_f1})
        mlflow.log_artifact(str(audit_path))
        mlflow.log_artifact(str(cm_png))
        mlflow.log_artifact(str(cm_csv))

    print("\n=== C2: Classical Baseline (Held-Out 20%) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Saved model to {model_path} and logged run to MLflow ({MLFLOW_DIR}).")


if __name__ == "__main__":
    main()
