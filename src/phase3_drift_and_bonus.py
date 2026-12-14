"""Phase 3 (Task A3 Drift Check + Bonus Hybrid Router).

Runs completely offline (0 LLM calls) using saved classical models and cached eval-40 LLM outputs.

Usage:
    python -m src.phase3_drift_and_bonus
"""

from __future__ import annotations

import pickle

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    DESKS,
    DRIFT_WINDOW_CSV,
    EVAL40_CSV,
    HALDEN_SAMPLE_CSV,
    MLFLOW_DIR,
    RANDOM_SEED,
)


def summarize_window(df: pd.DataFrame, label: str) -> dict:
    lengths = df["narrative"].astype(str).str.len()
    return {
        "window": label,
        "rows": int(len(df)),
        "median_length": float(lengths.median()),
        "p99_length": float(lengths.quantile(0.99)),
        "xxxx_mask_share": round(float(df["narrative"].astype(str).str.contains("XXXX", regex=False).mean()), 4),
    }


def run_drift_check() -> None:
    sample_df = pd.read_csv(HALDEN_SAMPLE_CSV)
    drift_df = pd.read_csv(DRIFT_WINDOW_CSV)

    _, heldout_df = train_test_split(
        sample_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=sample_df["desk"],
    )

    # Desk mix comparison
    sample_mix = (sample_df["desk"].value_counts(normalize=True) * 100).round(2)
    drift_mix = (drift_df["desk"].value_counts(normalize=True) * 100).round(2)
    mix_df = pd.DataFrame(
        {
            "desk": DESKS,
            "sample_pct": [float(sample_mix.get(d, 0.0)) for d in DESKS],
            "drift_pct": [float(drift_mix.get(d, 0.0)) for d in DESKS],
        }
    )
    mix_df["delta_pp"] = (mix_df["drift_pct"] - mix_df["sample_pct"]).round(2)
    mix_path = ARTIFACTS_DIR / "a3_drift_desk_mix.csv"
    mix_df.to_csv(mix_path, index=False)

    # Text summary comparison
    text_stats = pd.DataFrame(
        [summarize_window(sample_df, "halden_sample"), summarize_window(drift_df, "drift_window")]
    )
    text_stats_path = ARTIFACTS_DIR / "a3_drift_text_stats.csv"
    text_stats.to_csv(text_stats_path, index=False)

    # Model scores on held-out vs drift_window
    score_rows = []
    for model_label, pkl_name in [
        ("classical_baseline", "classical_baseline.pkl"),
        ("classical_tuned", "classical_tuned.pkl"),
    ]:
        pkl_path = ARTIFACTS_DIR / pkl_name
        if not pkl_path.exists():
            continue
        with pkl_path.open("rb") as f:
            pipe = pickle.load(f)

        h_preds = pipe.predict(heldout_df["narrative"].astype(str))
        d_preds = pipe.predict(drift_df["narrative"].astype(str))
        score_rows.append(
            {
                "model": model_label,
                "heldout_accuracy": round(float(accuracy_score(heldout_df["desk"], h_preds)), 4),
                "heldout_macro_f1": round(float(f1_score(heldout_df["desk"], h_preds, labels=DESKS, average="macro")), 4),
                "drift_accuracy": round(float(accuracy_score(drift_df["desk"], d_preds)), 4),
                "drift_macro_f1": round(float(f1_score(drift_df["desk"], d_preds, labels=DESKS, average="macro")), 4),
            }
        )

    score_df = pd.DataFrame(score_rows)
    score_path = ARTIFACTS_DIR / "a3_drift_scores.csv"
    score_df.to_csv(score_path, index=False)

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")
    with mlflow.start_run(run_name="A3_drift_check"):
        mlflow.log_params({"drift_rows": len(drift_df), "sample_rows": len(sample_df)})
        for row in score_rows:
            prefix = row["model"]
            mlflow.log_metrics(
                {
                    f"{prefix}_drift_accuracy": row["drift_accuracy"],
                    f"{prefix}_drift_macro_f1": row["drift_macro_f1"],
                }
            )
        mlflow.log_artifact(str(mix_path))
        mlflow.log_artifact(str(text_stats_path))
        mlflow.log_artifact(str(score_path))

    print("=== A3: Desk Mix Comparison (%) ===")
    print(mix_df.to_string(index=False))
    print("\n=== A3: Narrative Stats ===")
    print(text_stats.to_string(index=False))
    print("\n=== A3: Held-Out vs Drift Scores ===")
    print(score_df.to_string(index=False))


def run_bonus_hybrid() -> None:
    tuned_path = ARTIFACTS_DIR / "classical_tuned.pkl"
    if not tuned_path.exists():
        tuned_path = ARTIFACTS_DIR / "classical_baseline.pkl"
    llm_out_path = ARTIFACTS_DIR / "eval40_llm_outputs.csv"

    if not tuned_path.exists() or not llm_out_path.exists() or not EVAL40_CSV.exists():
        print("\n[Bonus Hybrid] Skipped: requires classical model + cached eval40_llm_outputs.csv.")
        return

    eval_df = pd.read_csv(EVAL40_CSV)
    llm_df = pd.read_csv(llm_out_path)
    with tuned_path.open("rb") as f:
        pipe = pickle.load(f)

    probs = pipe.predict_proba(eval_df["narrative"].astype(str))
    classes = pipe.classes_
    max_probs = probs.max(axis=1)
    cls_preds = classes[probs.argmax(axis=1)]
    llm_preds = llm_df["predicted_desk"].tolist()
    y_true = eval_df["desk"].tolist()

    thresholds = [0.00, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01]
    rows = []
    for thr in thresholds:
        use_classical = max_probs >= thr
        hybrid_preds = [c if flag else l for c, l, flag in zip(cls_preds, llm_preds, use_classical)]
        llm_calls_used = int((~use_classical).sum())
        acc = float(accuracy_score(y_true, hybrid_preds))
        macro_f1 = float(f1_score(y_true, hybrid_preds, labels=DESKS, average="macro", zero_division=0))
        rows.append(
            {
                "confidence_threshold": thr,
                "classical_routed": int(use_classical.sum()),
                "llm_calls_used": llm_calls_used,
                "llm_calls_saved_pct": round((1.0 - llm_calls_used / len(eval_df)) * 100.0, 1),
                "eval40_accuracy": round(acc, 4),
                "eval40_macro_f1": round(macro_f1, 4),
                "misroutes_per_1000": round((1.0 - acc) * 1000.0, 1),
            }
        )

    hybrid_df = pd.DataFrame(rows)
    hybrid_path = ARTIFACTS_DIR / "bonus_hybrid_router.csv"
    hybrid_df.to_csv(hybrid_path, index=False)

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")
    with mlflow.start_run(run_name="Bonus_hybrid_router"):
        mlflow.log_params({"classical_model": tuned_path.name, "eval_size": len(eval_df)})
        mlflow.log_artifact(str(hybrid_path))

    print("\n=== Bonus: Confidence-Threshold Hybrid Router (eval-40) ===")
    print(hybrid_df.to_string(index=False))


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    run_drift_check()
    run_bonus_hybrid()


if __name__ == "__main__":
    main()
