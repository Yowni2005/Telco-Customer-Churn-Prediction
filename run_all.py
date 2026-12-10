"""Reproduce the whole study: EDA -> training/tuning -> evaluation -> fairness audit."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import eda              # noqa: E402
import train_evaluate   # noqa: E402

if __name__ == "__main__":
    eda.main()
    for m in ["KNN", "LogisticRegression", "RandomForest"]:
        train_evaluate.main(m)   # tunes and caches one model at a time
    train_evaluate.main()        # aggregates tables, figures and the fairness audit
