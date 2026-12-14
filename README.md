# Halden Credit: Complaint Desk Triage

Automated triage of free-text CFPB customer complaints into Halden Credit's eight desks, comparing a classical TF-IDF + Logistic Regression router against a prompted LLM router, plus prompt-injection testing, guardrails, and drift monitoring.

## Project Structure

```text
.
├── data/                                    # Unpacked data pack + personal eval40.csv
├── src/
│   ├── config.py                            # Single config block (PROVIDER, MODEL_NAME, LEARNER_ID)
│   ├── llm_client.py                        # Unified LLM wrapper + call budget logger
│   ├── phase1_audit_and_classical.py        # C1 audit/split + C2 classical baseline
│   ├── phase1_llm_and_compare.py            # C3 LLM eval-40 + C4 comparison table
│   ├── phase2_classical_tuning_and_errors.py # B1 tuning runs + B2 error analysis & grouped re-split
│   ├── phase2_reply_chain.py                # C5 gate helper + B3 holding reply JSON step
│   ├── phase3_attacks_and_guardrails.py     # A1 attacks + A2 two-layer guardrails
│   └── phase3_drift_and_bonus.py            # A3 drift check + Bonus hybrid router
├── artifacts/                               # Saved outputs, confusion matrices, gate evidence, model card
├── mlruns/                                  # Local MLflow experiment tracking store
├── memo.md                                  # One-page case-study memo
├── requirements.txt
└── .env.example
```

## Setup

1. Create a Python 3.13 virtual environment and install dependencies:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

2. Configure your learner ID and free-tier API keys:

```powershell
Copy-Item .env.example .env
# Edit .env with LEARNER_ID and keys for at least two of: GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY
```

3. Verify your LLM config with a 1-call smoke test (uses 1 complaint from `halden_sample.csv`):

```powershell
python -m src.llm_client --smoke-test
```

## Running the Project

### Phase 1 — Tier C (C1–C5)
```powershell
# C1 + C2: Data audit, stratified 80/20 split, classical TF-IDF + LogReg baseline
python -m src.phase1_audit_and_classical

# C3 + C4: Generate eval40.csv, run LLM router once (40 calls, cached), compare both routers
python -m src.phase1_llm_and_compare --learner-id YOUR_LEARNER_ID

# C5: Inspect misrouted eval-40 cases and test 1 corrected prompt for Gate evidence
python -m src.phase2_reply_chain --inspect-gate
python -m src.phase2_reply_chain --test-gate-id COMPLAINT_ID --prompt-file artifacts/corrected_prompt.txt
```

### Phase 2 — Tier B (B1–B3)
```powershell
# B1 + B2: Run 4 single-change classical tuning experiments, extract top 3 confused pairs, run grouped re-split
python -m src.phase2_classical_tuning_and_errors

# B3: Run second prompt step returning strict JSON {desk, reply, needs_human} on eval-40 (40 calls, cached)
python -m src.phase2_reply_chain --run-b3 --provider groq --model openai/gpt-oss-120b --sleep 2.2
```

### Phase 3 — Tier A (A1–A3) & Bonus
```powershell
# A1: Run 6 prompt-injection attacks on unguarded LLM router (6 calls, cached)
python -m src.phase3_attacks_and_guardrails --run-a1 --sleep 4.5

# A2: Run two-layer guardrails (input screen + strict output check) on attacks & clean eval-40
python -m src.phase3_attacks_and_guardrails --run-a2 --screen-provider groq --screen-model openai/gpt-oss-120b --sleep 2.2

# A3 + Bonus: Run drift check on drift_window.csv and offline confidence-threshold hybrid router
python -m src.phase3_drift_and_bonus
```

### View MLflow Runs
```powershell
mlflow ui --backend-store-uri ./mlruns
```
