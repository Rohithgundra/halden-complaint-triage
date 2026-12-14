"""Phase 2 (Tasks B1 & B2): Classical hyperparameter tuning, error analysis, and grouped re-split.

Usage:
    python -m src.phase2_classical_tuning_and_errors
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
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    DESKS,
    EVAL40_CSV,
    HALDEN_SAMPLE_CSV,
    MLFLOW_DIR,
    RANDOM_SEED,
)


def build_pipeline(
    ngram_range=(1, 2),
    min_df: int = 2,
    max_features: int = 50000,
    sublinear_tf: bool = True,
    C: float = 1.0,
    class_weight=None,
) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=sublinear_tf,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def save_cm(y_true, y_pred, labels: list[str], title: str, out_png: Path, out_csv: Path) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(out_csv)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return cm_df


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(HALDEN_SAMPLE_CSV)
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df["desk"],
    )

    eval40_df = pd.read_csv(EVAL40_CSV) if EVAL40_CSV.exists() else None

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")

    # --- B1: Four single-variable tuning experiments vs. C2 baseline ---
    experiments = [
        {
            "run_name": "B1_exp1_balanced_weights",
            "changed_param": "class_weight=balanced",
            "params": {"ngram_range": (1, 2), "C": 1.0, "class_weight": "balanced"},
        },
        {
            "run_name": "B1_exp2_unigrams_only",
            "changed_param": "ngram_range=(1,1)",
            "params": {"ngram_range": (1, 1), "C": 1.0, "class_weight": None},
        },
        {
            "run_name": "B1_exp3_C_0.5",
            "changed_param": "C=0.5",
            "params": {"ngram_range": (1, 2), "C": 0.5, "class_weight": None},
        },
        {
            "run_name": "B1_exp4_C_2.0",
            "changed_param": "C=2.0",
            "params": {"ngram_range": (1, 2), "C": 2.0, "class_weight": None},
        },
    ]

    results = []
    best_macro_f1 = -1.0
    best_pipeline = None
    best_preds = None
    best_name = None

    for exp in experiments:
        p = exp["params"]
        pipe = build_pipeline(
            ngram_range=p["ngram_range"],
            C=p["C"],
            class_weight=p["class_weight"],
        )
        pipe.fit(train_df["narrative"].astype(str), train_df["desk"])
        preds = pipe.predict(test_df["narrative"].astype(str))

        acc = float(accuracy_score(test_df["desk"], preds))
        macro_f1 = float(f1_score(test_df["desk"], preds, labels=DESKS, average="macro"))

        metrics = {"heldout_accuracy": acc, "heldout_macro_f1": macro_f1}
        if eval40_df is not None:
            e_preds = pipe.predict(eval40_df["narrative"].astype(str))
            metrics["eval40_accuracy"] = float(accuracy_score(eval40_df["desk"], e_preds))
            metrics["eval40_macro_f1"] = float(
                f1_score(eval40_df["desk"], e_preds, labels=DESKS, average="macro", zero_division=0)
            )

        cm_png = ARTIFACTS_DIR / f"{exp['run_name']}_cm.png"
        cm_csv = ARTIFACTS_DIR / f"{exp['run_name']}_cm.csv"
        save_cm(test_df["desk"], preds, DESKS, f"{exp['run_name']} Confusion Matrix", cm_png, cm_csv)

        with mlflow.start_run(run_name=exp["run_name"]):
            mlflow.log_params(
                {
                    "model_type": "tfidf_logistic_regression",
                    "split_type": "stratified_80_20",
                    "random_state": RANDOM_SEED,
                    "changed_from_baseline": exp["changed_param"],
                    "tfidf_ngram_range": str(p["ngram_range"]),
                    "tfidf_min_df": 2,
                    "tfidf_max_features": 50000,
                    "tfidf_sublinear_tf": True,
                    "clf_C": p["C"],
                    "clf_class_weight": str(p["class_weight"]),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(cm_png))
            mlflow.log_artifact(str(cm_csv))

        row = {"run_name": exp["run_name"], "changed": exp["changed_param"], **metrics}
        results.append(row)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_pipeline = pipe
            best_preds = preds
            best_name = exp["run_name"]

    tuning_df = pd.DataFrame(results).sort_values("heldout_macro_f1", ascending=False)
    tuning_path = ARTIFACTS_DIR / "b1_tuning_summary.csv"
    tuning_df.to_csv(tuning_path, index=False)

    tuned_model_path = ARTIFACTS_DIR / "classical_tuned.pkl"
    with tuned_model_path.open("wb") as f:
        pickle.dump(best_pipeline, f)

    print("=== B1: Classical Tuning Summary (sorted by heldout_macro_f1) ===")
    print(tuning_df.to_string(index=False))
    print(f"Winner by macro-F1: {best_name} (macro-F1={best_macro_f1:.4f}) -> saved to {tuned_model_path}")

    # --- B2: Top 3 confused desk pairs & 5 misrouted examples each ---
    err_df = test_df.copy()
    err_df["predicted_desk"] = best_preds
    misrouted = err_df[err_df["desk"] != err_df["predicted_desk"]].copy()

    pair_counts = (
        misrouted.groupby(["desk", "predicted_desk"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    top3_pairs = pair_counts.head(3)

    confused_records = []
    md_lines = [
        f"# B2 Error Analysis: Top 3 Confused Desk Pairs ({best_name})\n",
        "Read the 5 examples per pair below and write one specific cause sentence for each pair in `memo.md`.\n",
    ]
    for _, pair_row in top3_pairs.iterrows():
        t_desk = pair_row["desk"]
        p_desk = pair_row["predicted_desk"]
        cnt = int(pair_row["count"])
        sub = misrouted[(misrouted["desk"] == t_desk) & (misrouted["predicted_desk"] == p_desk)].head(5)

        md_lines.append(f"## Pair: `{t_desk}` misrouted as `{p_desk}` ({cnt} errors)\n")
        examples = []
        for idx_num, (_, ex) in enumerate(sub.iterrows(), start=1):
            snippet = str(ex["narrative"]).replace("\n", " ").strip()
            examples.append(
                {
                    "complaint_id": int(ex["complaint_id"]),
                    "true_desk": t_desk,
                    "predicted_desk": p_desk,
                    "narrative": snippet,
                }
            )
            md_lines.append(f"{idx_num}. **ID {int(ex['complaint_id'])}**: {snippet[:450]}{'...' if len(snippet) > 450 else ''}\n")

        confused_records.append(
            {"true_desk": t_desk, "predicted_desk": p_desk, "error_count": cnt, "examples": examples}
        )

    (ARTIFACTS_DIR / "b2_confused_pairs.json").write_text(
        json.dumps(confused_records, indent=2), encoding="utf-8"
    )
    (ARTIFACTS_DIR / "b2_confused_pairs.md").write_text("\n".join(md_lines), encoding="utf-8")

    # --- B2: Grouped Re-Split by First 60 Characters ---
    groups = df["narrative"].astype(str).str[:60]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(df, df["desk"], groups=groups))
    g_train = df.iloc[train_idx]
    g_test = df.iloc[test_idx]

    # Measure how many complaints shared a first-60 opening across the original stratified split
    strat_shared_cross = len(
        set(train_df["narrative"].astype(str).str[:60]).intersection(
            set(test_df["narrative"].astype(str).str[:60])
        )
    )
    strat_cross_rows = int(
        test_df["narrative"].astype(str).str[:60].isin(set(train_df["narrative"].astype(str).str[:60])).sum()
    )

    # Evaluate both baseline config (C2) and winning tuned config on grouped split
    grouped_results = []
    for label, cfg in [
        ("baseline_unweighted", {"ngram_range": (1, 2), "C": 1.0, "class_weight": None}),
        (f"winner_{best_name}", experiments[[e["run_name"] for e in experiments].index(best_name)]["params"]),
    ]:
        g_pipe = build_pipeline(**cfg)
        g_pipe.fit(g_train["narrative"].astype(str), g_train["desk"])
        g_preds = g_pipe.predict(g_test["narrative"].astype(str))
        g_acc = float(accuracy_score(g_test["desk"], g_preds))
        g_f1 = float(f1_score(g_test["desk"], g_preds, labels=DESKS, average="macro"))
        grouped_results.append(
            {
                "config": label,
                "grouped_accuracy": round(g_acc, 4),
                "grouped_macro_f1": round(g_f1, 4),
                "train_rows": len(g_train),
                "test_rows": len(g_test),
            }
        )

        with mlflow.start_run(run_name=f"B2_grouped_resplit_{label}"):
            mlflow.log_params(
                {
                    "split_type": "group_shuffle_first60",
                    "random_state": RANDOM_SEED,
                    "config_label": label,
                    "tfidf_ngram_range": str(cfg["ngram_range"]),
                    "clf_C": cfg["C"],
                    "clf_class_weight": str(cfg["class_weight"]),
                }
            )
            mlflow.log_metrics(
                {
                    "grouped_accuracy": g_acc,
                    "grouped_macro_f1": g_f1,
                    "stratified_cross_split_openings": strat_shared_cross,
                    "stratified_cross_split_test_rows": strat_cross_rows,
                }
            )

    grouped_df = pd.DataFrame(grouped_results)
    grouped_df.to_csv(ARTIFACTS_DIR / "b2_grouped_resplit.csv", index=False)

    print("\n=== B2: Top 3 Confused Pairs ===")
    print(top3_pairs.to_string(index=False))
    print(f"\nOriginal stratified split had {strat_shared_cross} unique 60-char openings crossing train/test ({strat_cross_rows} test rows).")
    print("=== B2: Grouped Re-Split Results ===")
    print(grouped_df.to_string(index=False))


if __name__ == "__main__":
    main()
