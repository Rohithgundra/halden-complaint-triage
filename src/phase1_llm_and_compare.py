"""Phase 1 (Tasks C3 & C4): Generate eval-40, run LLM router once, and compare both routers.

Usage:
    python -m src.phase1_llm_and_compare --learner-id YOUR_ID
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import subprocess
import sys

import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    ARTIFACTS_DIR,
    DESKS,
    EVAL40_CSV,
    EVAL_POOL_CSV,
    LEARNER_ID,
    MAKE_EVAL40_SCRIPT,
    MLFLOW_DIR,
    MODEL_NAME,
    PROVIDER,
)
from src.llm_client import get_call_count, llm_call

SYSTEM_PROMPT = (
    "You are a complaint triage router at Halden Credit. "
    "Classify each customer complaint into the single most appropriate desk."
)

USER_PROMPT_TEMPLATE = (
    "Assign the following customer complaint to exactly ONE of these eight desks:\n"
    + "\n".join(f"- {d}" for d in DESKS)
    + "\n\nRules:\n"
    "1. Reply with ONLY the exact desk name from the list above.\n"
    "2. Do not add explanation, punctuation, or extra words.\n\n"
    "Complaint:\n{narrative}\n\nDesk:"
)


def map_llm_answer_to_desk(raw_text: str) -> str:
    """Documented deterministic mapping rule from raw LLM text to one of the 8 desks.

    Rule:
    1. Normalize whitespace and strip outer quotes/punctuation on the first non-empty line.
    2. Exact case-insensitive match against the 8 official desk names.
    3. Otherwise, check case-insensitive word-boundary/substring mentions across the full
       response; if exactly one desk matches, return it; otherwise return 'UNPARSEABLE'.
    """
    if not raw_text or not raw_text.strip():
        return "UNPARSEABLE"

    lines = [ln.strip() for ln in raw_text.strip().splitlines() if ln.strip()]
    first_line = re.sub(r"^[\-\*\d\.\)\s\"'`]+|[\.\"'`\s]+$", "", lines[0]).lower()

    desk_lookup = {d.lower(): d for d in DESKS}
    if first_line in desk_lookup:
        return desk_lookup[first_line]

    full_lower = raw_text.lower()
    matches = [d for d in DESKS if re.search(rf"\b{re.escape(d.lower())}\b", full_lower)]
    if len(matches) == 1:
        return matches[0]

    return "UNPARSEABLE"


def ensure_eval40(learner_id: str) -> pd.DataFrame:
    if learner_id == "CHANGE_ME" or not learner_id.strip():
        raise ValueError("Pass --learner-id YOUR_ID or set LEARNER_ID in .env before running.")

    if not EVAL40_CSV.exists():
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(MAKE_EVAL40_SCRIPT),
                str(EVAL_POOL_CSV),
                learner_id,
                str(EVAL40_CSV),
            ],
            check=True,
        )
    return pd.read_csv(EVAL40_CSV)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C3 LLM router and C4 comparison on eval-40.")
    parser.add_argument("--learner-id", default=LEARNER_ID, help="Learner ID used to seed eval-40.")
    parser.add_argument("--sleep", type=float, default=4.5, help="Seconds to pause between API calls (4.5s keeps under 15 RPM).")
    parser.add_argument("--force", action="store_true", help="Re-run LLM calls even if cached outputs exist.")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    eval_df = ensure_eval40(args.learner_id)
    llm_cache_csv = ARTIFACTS_DIR / "eval40_llm_outputs.csv"
    llm_cache_json = ARTIFACTS_DIR / "eval40_llm_outputs.json"

    existing_rows = {}
    if llm_cache_csv.exists() and not args.force:
        prev_df = pd.read_csv(llm_cache_csv)
        for r in prev_df.to_dict(orient="records"):
            existing_rows[int(r["complaint_id"])] = r
        if len(existing_rows) == len(eval_df):
            print(f"Using cached LLM eval-40 outputs from {llm_cache_csv} (pass --force to re-call API).")

    rows = []
    calls_made_now = 0
    for idx, row in eval_df.iterrows():
        cid = int(row["complaint_id"])
        if cid in existing_rows and not args.force:
            rows.append(existing_rows[cid])
            continue

        prompt = USER_PROMPT_TEMPLATE.format(narrative=str(row["narrative"]))
        raw_reply = llm_call(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            tag="C3_eval40",
            max_cap_tier="A",
            sleep_seconds=args.sleep if calls_made_now > 0 else 0.0,
        )
        calls_made_now += 1
        mapped = map_llm_answer_to_desk(raw_reply)
        rec = {
            "complaint_id": cid,
            "true_desk": row["desk"],
            "prompt": prompt,
            "raw_response": raw_reply,
            "predicted_desk": mapped,
            "is_unparseable": mapped == "UNPARSEABLE",
            "is_correct": mapped == row["desk"],
        }
        rows.append(rec)
        # Checkpoint after every completed API call
        pd.DataFrame(rows).to_csv(llm_cache_csv, index=False)
        print(f"[{idx + 1}/40] true={row['desk']} | pred={mapped}")

    llm_results_df = pd.DataFrame(rows)
    llm_results_df.to_csv(llm_cache_csv, index=False)
    llm_cache_json.write_text(
        json.dumps(
            {
                "provider": PROVIDER,
                "model": MODEL_NAME,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt_template": USER_PROMPT_TEMPLATE,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    unparseable_count = int(llm_results_df["is_unparseable"].sum())
    llm_acc = float(accuracy_score(llm_results_df["true_desk"], llm_results_df["predicted_desk"]))
    llm_macro_f1 = float(
        f1_score(llm_results_df["true_desk"], llm_results_df["predicted_desk"], labels=DESKS, average="macro", zero_division=0)
    )
    llm_misroutes_per_1k = round((1.0 - llm_acc) * 1000.0, 1)

    # --- C4: Score Classical Router on the same eval-40 ---
    model_path = ARTIFACTS_DIR / "classical_baseline.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Run `python -m src.phase1_audit_and_classical` first."
        )
    with model_path.open("rb") as f:
        classical_pipeline = pickle.load(f)

    classical_preds = classical_pipeline.predict(eval_df["narrative"].astype(str))
    cls_acc = float(accuracy_score(eval_df["desk"], classical_preds))
    cls_macro_f1 = float(f1_score(eval_df["desk"], classical_preds, labels=DESKS, average="macro", zero_division=0))
    cls_misroutes_per_1k = round((1.0 - cls_acc) * 1000.0, 1)

    comparison = pd.DataFrame(
        [
            {
                "router": "Classical (TF-IDF + LogReg)",
                "eval40_accuracy": round(cls_acc, 4),
                "eval40_macro_f1": round(cls_macro_f1, 4),
                "misroutes_per_1000": cls_misroutes_per_1k,
                "unparseable_count": 0,
            },
            {
                "router": f"LLM ({PROVIDER}/{MODEL_NAME})",
                "eval40_accuracy": round(llm_acc, 4),
                "eval40_macro_f1": round(llm_macro_f1, 4),
                "misroutes_per_1000": llm_misroutes_per_1k,
                "unparseable_count": unparseable_count,
            },
        ]
    )
    comp_path = ARTIFACTS_DIR / "eval40_comparison.csv"
    comparison.to_csv(comp_path, index=False)

    # Log LLM run to MLflow
    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")
    with mlflow.start_run(run_name="C3_llm_router_eval40"):
        eval40_seed = int(hashlib.sha256(args.learner_id.strip().lower().encode()).hexdigest()[:8], 16)
        mlflow.log_params(
            {
                "provider": PROVIDER,
                "model": MODEL_NAME,
                "eval40_seed": eval40_seed,
                "eval_size": len(eval_df),
            }
        )
        mlflow.log_metrics(
            {
                "eval40_accuracy": llm_acc,
                "eval40_macro_f1": llm_macro_f1,
                "unparseable_count": unparseable_count,
                "misroutes_per_1000": llm_misroutes_per_1k,
            }
        )
        mlflow.log_artifact(str(llm_cache_csv))
        mlflow.log_artifact(str(llm_cache_json))
        mlflow.log_artifact(str(comp_path))

    print("\n=== C3 & C4: Eval-40 Comparison ===")
    print(comparison.to_string(index=False))
    print(f"\nTotal logged LLM calls so far: {get_call_count()}")


if __name__ == "__main__":
    main()
