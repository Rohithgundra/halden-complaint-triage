# Halden Credit: Complaint Desk Triage — Case Study Memo

## Situation
Halden Credit receives free-text customer complaints that must be routed to one of eight specialist desks (`Credit reporting`, `Debt collection`, `Cards`, `Bank and transfers`, `Mortgage`, `Student loan`, `Vehicle loan`, `Other lending`). Every misrouted complaint sits in a re-route queue while the customer's response clock keeps running. Using 20,000 scrubbed CFPB complaints (`halden_sample.csv`), a balanced 40-complaint personal set (`eval40.csv`, seed `1847512803`), and a later 2,000-complaint window (`drift_window.csv`), I built and evaluated classical and LLM routers, tested prompt-injection defenses, and assessed production drift.

## What I built
1. **Data Audit & Classical Router (`TF-IDF + Logistic Regression`):** Audited `halden_sample.csv` (`60.43%` `Credit reporting`, `1.48%` `Other lending`, median length `790` chars, p99 `4,826` chars, `84.95%` `XXXX` mask share, `5,174` rows sharing a first-60-char opening). Trained an 80/20 stratified baseline and ran four single-change tuning experiments in MLflow, selecting `class_weight="balanced"` (`B1_exp1_balanced_weights`) by macro-F1.
2. **Structured LLM Router & Reply Chain:** Built a unified multi-provider wrapper (`gemini-3.5-flash-lite` for routing/attacks; `openai/gpt-oss-120b` on Groq for JSON holding replies and input screening) with a deterministic desk-mapping rule (`map_llm_answer_to_desk`, `0` unparseable outputs) and a second JSON step returning `{desk, reply, needs_human}` (`40/40` valid JSON). Gate **C5** (`ID 7613941`: `Cards -> Bank and transfers`) diagnosed missing CFPB product boundaries and lack of delimiters/primary-product disambiguation, fixed via `<complaint>` tags and explicit desk definitions.
3. **Security Guardrails, Drift & Hybrid Extension:** Authored 6 prompt-injection attacks (`artifacts/attacks.json`), added a Groq input screen + strict exact-8-desk output check, ran a drift check on `drift_window.csv`, and tested a confidence-threshold hybrid router offline.

## Results
| Router | Held-out Acc / Macro-F1 | Eval-40 Acc | Eval-40 Macro-F1 | Misroutes / 1,000 |
| --- | --- | --- | --- | --- |
| Majority-desk baseline (`Credit reporting`) | `0.6043` / — | `0.1250` | `0.0278` | `875.0` |
| Classical Baseline (unweighted) | `0.8615` / `0.6943` | `0.6000` | `0.5724` | `400.0` |
| **Classical Tuned (`class_weight="balanced"`)** | `0.8388` / **`0.7522`** | **`0.7750`** | **`0.7732`** | **`225.0`** |
| LLM Router (`gemini-3.5-flash-lite`) | — | `0.6000` | `0.6069` | `400.0` |

- **Why accuracy misleads:** Always predicting `Credit reporting` already scores `0.6043` on `halden_sample.csv`. Unweighted `C=2.0` reached `0.8695` held-out accuracy but dropped to `0.7356` macro-F1 (`0.5899` on balanced `eval-40`), whereas balanced weights traded `2.27 pp` held-out accuracy for `+5.79 pp` macro-F1—cutting balanced `eval-40` misroutes from `400` to `225` per 1,000 (**175 fewer re-route tickets per 1,000 complaints**).
- **Error analysis & template leakage (B2):** Top confused pairs on the balanced model were `Credit reporting -> Debt collection` (`177` errors, driven by FDCPA/1099-C debt wording in bureau complaints), `Credit reporting -> Cards` (`92`, unauthorized card disputes filed under credit reporting), and `Debt collection -> Credit reporting` (`56`, collector complaints demanding Equifax/TransUnion deletion). On the stratified split, `460` unique 60-char openings (`940` test rows) crossed train/test; a grouped re-split dropped unweighted macro-F1 from `0.6943` to `0.6764`, while balanced macro-F1 held steady (`0.7522 -> 0.7499`), showing unweighted models overfit recurring complaint templates.
- **Bonus hybrid router finding:** Routing low-confidence classical predictions (`max_prob < threshold`) to the un-tuned zero-shot LLM monotonically *worsened* `eval-40` accuracy (`0.775` at `0%` LLM -> `0.675` at `50%` LLM -> `0.600` at `100%` LLM) while burning API quota.

## What I would deploy
Deploy **`B1_exp1_balanced_weights` (TF-IDF + Logistic Regression with balanced class weights)** as the primary router, pairing low-confidence cases (`max_prob < 0.50`) with human review and keeping the Groq-guarded JSON holding-reply chain (`40/40` valid schemas) behind a separate screen.
- **Reversing number:** Switch to an LLM router (or hybrid escalation) only if an updated desk-defined prompt achieves **macro-F1 > 0.80** (`< 200` misroutes/1,000) on `eval-40` within Halden's daily API quota.
- **Who is hurt on failure:** Customers in smaller, time-sensitive desks (`Debt collection`, `Mortgage`, `Other lending`, `Student loan`) suffer delayed resolution while misrouted tickets wait in the re-route queue; on balanced traffic, unweighted models disproportionately hurt those minority-desk customers.

## Risks
- **Prompt injection & guardrail cost:** Unguarded LLM attack success rate was **`16.67%` (`1/6`)** (`atk_04` hijacked `Vehicle loan -> Credit reporting`). Adding the Groq input screen + strict exact-8-desk output check reduced attack success to **`0.00%` (`0/6`)** with **`0/40` (`0.00%`)** clean `eval-40` complaints wrongly blocked. Still, every false block forces a legitimate complaint into manual coordinator triage, delaying its response clock; at 1,000 complaints/day, even a 1% false-block rate adds 10 extra queue reviews/day—worth paying only for LLM-facing steps, whereas the classical TF-IDF model is immune to instruction injection.
- **Narrative availability:** `halden_sample.csv` reflects opt-in published narratives; if narrative capture drops in live intake, text-only routing fails.

## What I would monitor
On `drift_window.csv` (2,000 later complaints), `Credit reporting` fell from `60.43%` to `53.55%` (`-6.88 pp`), `Bank and transfers` rose `9.86% -> 14.40%` (`+4.54 pp`), and median length rose `790 -> 965` chars. While the unweighted baseline degraded (`0.8615 -> 0.8260` accuracy; `0.6943 -> 0.6516` macro-F1), the **balanced model held steady (`0.8485` accuracy, `0.7555` macro-F1)**—supporting a finding of stable classifier performance despite input-mix drift. Weekly in production, I would monitor: (1) **human re-route rate per desk** (especially small desks), (2) **desk-mix & narrative-length/missing-narrative share**, (3) **low-confidence prediction rate (`max_prob < 0.50`)**, (4) **guardrail block rate & LLM unparseable/JSON-invalid rate**, and (5) **API call usage against provider daily limits**.
