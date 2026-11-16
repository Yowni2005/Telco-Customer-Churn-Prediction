"""Central configuration so every script uses the same paths and seeds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = ROOT / "outputs" / "figures"
RES_DIR = ROOT / "outputs" / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "Churn"

# Protected attributes: kept for the fairness audit, never used as model inputs.
# (Removing SeniorCitizen changed test ROC-AUC by < 0.002 in an ablation, so age is
# excluded by design rather than relying on the model to treat it fairly.)
PROTECTED = ["gender", "SeniorCitizen"]
