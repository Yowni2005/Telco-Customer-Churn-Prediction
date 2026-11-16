"""Task 3 support - group fairness audit of model predictions on the test set."""
import numpy as np
import pandas as pd


def _rates(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum()
    fn = ((p == 0) & (y == 1)).sum(); tn = ((p == 0) & (y == 0)).sum()
    return {"n": int(len(y)), "base_rate": round(y.mean(), 3),
            "selection_rate": round(p.mean(), 3),
            "TPR_recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "FPR": round(fp / (fp + tn), 3) if fp + tn else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None}


def fairness_audit(y_true, y_pred, groups: pd.DataFrame) -> dict:
    """Per-group metrics plus equal-opportunity gap (TPR difference), the
    false-positive-rate gap (equalised odds) and the disparate-impact ratio (min/max selection rate; < 0.8 fails the 4/5ths rule)."""
    out = {}
    y_true, y_pred = pd.Series(np.asarray(y_true)), pd.Series(np.asarray(y_pred))
    for col in groups.columns:
        g = groups[col].reset_index(drop=True)
        per = {str(v): _rates(y_true[g == v], y_pred[g == v]) for v in g.unique()}
        sel = [m["selection_rate"] for m in per.values()]
        tpr = [m["TPR_recall"] for m in per.values()]
        fpr = [m["FPR"] for m in per.values()]
        out[col] = {"groups": per,
                    "disparate_impact_ratio": round(min(sel) / max(sel), 3),
                    "equal_opportunity_gap": round(max(tpr) - min(tpr), 3),
                    "fpr_gap": round(max(fpr) - min(fpr), 3)}
    return out
