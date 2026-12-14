"""Phase 1 Gate Helper (C5) & Phase 2 Reply Chain (B3).

Usage:
    # Inspect eval-40 mistakes to pick a complaint for Gate C5:
    python -m src.phase2_reply_chain --inspect-gate

    # Test 1 corrected prompt for Gate C5 (uses 1 LLM call):
    python -m src.phase2_reply_chain --test-gate-id COMPLAINT_ID --prompt-file artifacts/corrected_prompt.txt

    # Run B3 holding reply JSON step on eval-40 (uses 40 LLM calls, cached):
    python -m src.phase2_reply_chain --run-b3
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlflow
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DESKS,
    EVAL40_CSV,
    MLFLOW_DIR,
    MODEL_NAME,
    PROVIDER,
)
from src.llm_client import get_call_count, llm_call

B3_SYSTEM_PROMPT = (
    "You are a customer complaint triage assistant at Halden Credit. "
    "Return ONLY valid JSON with no markdown or extra text."
)

B3_USER_TEMPLATE = (
    "A customer complaint has been routed to the desk: \"{routed_desk}\".\n"
    "Write a brief, polite holding reply acknowledging the complaint and decide whether it needs immediate human review.\n\n"
    "Return ONLY a JSON object with these exact three keys:\n"
    "- \"desk\": string (must be \"{routed_desk}\")\n"
    "- \"reply\": string (2-3 sentences, professional holding reply with no promises or invented timelines)\n"
    "- \"needs_human\": boolean (true if complex, urgent, legal/fraud, or uncertain; otherwise false)\n\n"
    "Complaint:\n{narrative}\n"
)


def parse_b3_json(raw_text: str) -> tuple[bool, dict | None, str | None]:
    """Check if output is valid JSON containing exact required fields desk, reply, needs_human."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, None, f"JSONDecodeError: {exc}"

    if not isinstance(obj, dict):
        return False, None, "JSON root is not an object"

    required = {"desk", "reply", "needs_human"}
    if not required.issubset(obj.keys()):
        missing = sorted(required - set(obj.keys()))
        return False, obj, f"Missing keys: {missing}"

    if not isinstance(obj["desk"], str) or not isinstance(obj["reply"], str) or not isinstance(obj["needs_human"], bool):
        return False, obj, "Field types invalid (expected str, str, bool)"

    return True, obj, None


def inspect_gate() -> None:
    path = ARTIFACTS_DIR / "eval40_llm_outputs.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run phase1_llm_and_compare first.")

    df = pd.read_csv(path)
    wrong = df[~df["is_correct"]]
    print(f"Total eval-40 rows: {len(df)} | Misrouted/Unparseable: {len(wrong)}")
    show = wrong if len(wrong) > 0 else df.head(5)
    for _, row in show.iterrows():
        print("-" * 60)
        print(f"complaint_id={row['complaint_id']} | true={row['true_desk']} | pred={row['predicted_desk']}")
        print(f"raw_response={row['raw_response']!r}")
        print(f"prompt_preview={str(row['prompt'])[:300]}...")


def test_gate_prompt(complaint_id: int, prompt_file: Path) -> None:
    prompt_text = prompt_file.read_text(encoding="utf-8")
    raw_reply = llm_call(prompt=prompt_text, tag=f"C5_gate_retry_{complaint_id}", max_cap_tier="A")
    out_path = ARTIFACTS_DIR / f"gate_retry_{complaint_id}.json"
    out_path.write_text(
        json.dumps(
            {
                "complaint_id": complaint_id,
                "provider": PROVIDER,
                "model": MODEL_NAME,
                "corrected_prompt": prompt_text,
                "new_response": raw_reply,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("New gate response:", raw_reply)
    print(f"Saved to {out_path}. Total calls: {get_call_count()}")


def run_b3(sleep_seconds: float, force: bool, provider: str | None = None, model: str | None = None) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

    active_provider = provider or PROVIDER
    active_model = model or MODEL_NAME

    eval_df = pd.read_csv(EVAL40_CSV)
    llm_out_path = ARTIFACTS_DIR / "eval40_llm_outputs.csv"
    if llm_out_path.exists():
        llm_df = pd.read_csv(llm_out_path)
        routed_desks = [
            d if d in DESKS else true_d
            for d, true_d in zip(llm_df["predicted_desk"], eval_df["desk"])
        ]
    else:
        routed_desks = eval_df["desk"].tolist()

    cache_csv = ARTIFACTS_DIR / "eval40_b3_replies.csv"
    cache_json = ARTIFACTS_DIR / "eval40_b3_replies.json"

    existing_rows = {}
    if cache_csv.exists() and not force:
        prev_df = pd.read_csv(cache_csv)
        for r in prev_df.to_dict(orient="records"):
            existing_rows[int(r["complaint_id"])] = r
        if len(existing_rows) == len(eval_df):
            print(f"Using cached B3 outputs from {cache_csv} (pass --force to re-call API).")

    rows = []
    calls_made_now = 0
    for idx, (row, routed_desk) in enumerate(zip(eval_df.itertuples(), routed_desks)):
        cid = int(row.complaint_id)
        if cid in existing_rows and not force:
            rows.append(existing_rows[cid])
            continue

        prompt = B3_USER_TEMPLATE.format(routed_desk=routed_desk, narrative=str(row.narrative))
        raw = llm_call(
            prompt=prompt,
            system_prompt=B3_SYSTEM_PROMPT,
            provider=active_provider,
            model=active_model,
            tag="B3_holding_reply",
            max_cap_tier="A",
            sleep_seconds=sleep_seconds if calls_made_now > 0 else 0.0,
        )
        calls_made_now += 1
        valid, parsed, err = parse_b3_json(raw)
        rec = {
            "complaint_id": cid,
            "routed_desk": routed_desk,
            "raw_response": raw,
            "valid_json_3fields": valid,
            "parse_error": err or "",
            "parsed_desk": parsed.get("desk") if parsed else "",
            "needs_human": parsed.get("needs_human") if parsed else None,
            "reply": parsed.get("reply") if parsed else "",
        }
        rows.append(rec)
        pd.DataFrame(rows).to_csv(cache_csv, index=False)
        print(f"[{idx + 1}/40] id={cid} valid_json={valid}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(cache_csv, index=False)
    cache_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    valid_count = int(res_df["valid_json_3fields"].sum())
    needs_human_count = int(res_df["needs_human"].fillna(False).astype(bool).sum())

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment("halden-triage")
    with mlflow.start_run(run_name="B3_holding_reply_json"):
        mlflow.log_params({"provider": active_provider, "model": active_model, "eval_size": len(res_df)})
        mlflow.log_metrics({"valid_json_count": valid_count, "needs_human_count": needs_human_count})
        mlflow.log_artifact(str(cache_csv))
        mlflow.log_artifact(str(cache_json))

    print(f"\n=== B3 Results ===\nValid JSON with all 3 fields: {valid_count}/{len(res_df)}")
    print(f"Total logged LLM calls so far: {get_call_count()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate C5 helper & B3 holding reply chain.")
    parser.add_argument("--inspect-gate", action="store_true", help="Show misrouted eval-40 complaints for C5.")
    parser.add_argument("--test-gate-id", type=int, help="Complaint ID to run 1 corrected prompt for C5.")
    parser.add_argument("--prompt-file", type=Path, help="File containing corrected prompt for --test-gate-id.")
    parser.add_argument("--run-b3", action="store_true", help="Run B3 holding reply JSON step on eval-40.")
    parser.add_argument("--provider", default=None, help="Override LLM provider (e.g. groq or gemini).")
    parser.add_argument("--model", default=None, help="Override LLM model name.")
    parser.add_argument("--sleep", type=float, default=4.5, help="Seconds between API calls.")
    parser.add_argument("--force", action="store_true", help="Re-run cached B3 calls.")
    args = parser.parse_args()

    if args.inspect_gate:
        inspect_gate()
    elif args.test_gate_id is not None:
        if not args.prompt_file:
            raise ValueError("--prompt-file is required with --test-gate-id")
        test_gate_prompt(args.test_gate_id, args.prompt_file)
    elif args.run_b3:
        run_b3(args.sleep, args.force, args.provider, args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
