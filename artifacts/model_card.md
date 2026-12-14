# Model Card: Halden Credit Complaint Desk Router (Task A3)

## Model Overview
- **Chosen Router:** TF-IDF (`ngram_range=(1,2)`, `min_df=2`, `max_features=50000`, `sublinear_tf=True`) + Logistic Regression (`C=1.0`, `class_weight="balanced"`), run `B1_exp1_balanced_weights`.
- **Version / Date:** `v1.0` (December 2026)

## Intended Use
- Automated first-pass triage of free-text customer complaints into Halden Credit's eight desks (`Credit reporting`, `Debt collection`, `Cards`, `Bank and transfers`, `Mortgage`, `Student loan`, `Vehicle loan`, `Other lending`) to reduce re-route queue delays.
- Decision-support routing with human re-route fallback and optional downstream holding-reply generation (guarded against prompt injection).

## Training & Evaluation Data
- **Train / Held-out:** `halden_sample.csv` (20,000 scrubbed CFPB complaints; 80/20 stratified split, seed `42`). Imbalanced mix (`Credit reporting` 60.43% down to `Other lending` 1.48%), 84.95% contain `XXXX` redaction tokens, median length 790 chars, and 5,174 rows share a first-60-char opening with another row.
- **Balanced Eval-40:** Personal 40-complaint test set (`5` per desk, seed `1847512803`) drawn from disjoint `eval_pool.csv`.
- **Drift Window:** `drift_window.csv` (2,000 complaints from Nov–Dec 2025).

## Metrics
- **Held-out Split (4,000 rows):** Accuracy `0.8388` | Macro-F1 `0.7522` (vs. majority-desk baseline `0.6043`).
- **Grouped Re-Split (first-60-char holdout, 4,387 test rows):** Accuracy `0.8625` | Macro-F1 `0.7499`.
- **Balanced Eval-40:** Accuracy `0.7750` | Macro-F1 `0.7732` | `225.0` misroutes per 1,000 complaints.
- **Drift Window (2,000 rows):** Accuracy `0.8485` | Macro-F1 `0.7555`.

## Known Failure Modes
- **Cross-desk lexical overlap:** `Credit reporting` narratives citing FDCPA/debt statutes look like `Debt collection` (177 errors); credit-report disputes about unauthorized cards trigger `Cards` (92 errors); `Debt collection` disputes demanding bureau deletion look like `Credit reporting` (56 errors).
- **Template sensitivity:** 460 unique 60-char template openings crossed the naive stratified split (940 test rows); unweighted models drop sharply when templates shift (`0.6943 -> 0.6764` macro-F1).
- **Missing narratives & adversarial text:** Cannot route complaints without narrative text; any LLM step exposed to raw text requires input screening + strict output validation (unguarded LLM ASR was `16.67%`).

## Out-of-Scope Uses (Must Never Be Used For)
- **Must never** auto-close, deny, or send unreviewed binding legal/financial decisions to customers.
- **Must never** be used for credit underwriting, fraud adjudication, or regulatory compliance sign-off.
- **Must never** be deployed on intake channels lacking narrative text without retraining on structured fields.
