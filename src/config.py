"""Central configuration for Halden Credit Complaint Desk Triage.

All provider/model switching happens in the single CONFIG block below.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# ==============================================================================
# SINGLE CONFIG BLOCK (change provider/model in one place)
# ==============================================================================
PROVIDER = os.getenv("HALDEN_PROVIDER", "gemini")  # "gemini" | "groq" | "openrouter"
MODEL_NAME = os.getenv(
    "HALDEN_MODEL",
    "gemini-3.5-flash-lite",  # e.g., Groq: "llama-3.1-8b-instant", OpenRouter: "meta-llama/llama-3.3-70b-instruct:free"
)
LEARNER_ID = os.getenv("LEARNER_ID", "CHANGE_ME")
RANDOM_SEED = 42
TEMPERATURE = 0.0
# ==============================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MLFLOW_DIR = ROOT_DIR / "mlruns"

HALDEN_SAMPLE_CSV = DATA_DIR / "halden_sample.csv"
EVAL_POOL_CSV = DATA_DIR / "eval_pool.csv"
EVAL40_CSV = DATA_DIR / "eval40.csv"
DRIFT_WINDOW_CSV = DATA_DIR / "drift_window.csv"
MAKE_EVAL40_SCRIPT = DATA_DIR / "make_eval40.py"

CALL_LOG_PATH = ARTIFACTS_DIR / "llm_call_log.jsonl"

DESKS = [
    "Credit reporting",
    "Debt collection",
    "Cards",
    "Bank and transfers",
    "Mortgage",
    "Student loan",
    "Vehicle loan",
    "Other lending",
]

TIER_CALL_CAPS = {
    "C": 50,
    "B": 100,
    "A": 150,
}
