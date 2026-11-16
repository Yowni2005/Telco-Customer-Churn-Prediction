"""Task 2 - KNN, Logistic Regression and Random Forest under two experimental settings.

Setting A (baseline): library-default hyperparameters, no class-imbalance handling.
Setting B (optimised): class-imbalance handling + GridSearchCV hyperparameter tuning
                       (5-fold stratified CV on the training set only, refit on F1).
The 20% hold-out test set is used only for the final report; the model is SELECTED on
cross-validated F1 from the training set, never on test scores.
"""
import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier

from config import CV_FOLDS, FIG_DIR, RANDOM_STATE, RES_DIR
from data_prep import (build_encoder, build_onehot, column_split, feature_names,
                       prepare, split)
from fairness import fairness_audit

sns.set_theme(style="whitegrid", rc={"axes.axisbelow": True})
# Cache entries are only reused if the source code is unchanged (no stale results).
FINGERPRINT = hashlib.md5(b"".join((Path(__file__).parent / f).read_bytes() for f in
                                   ("config.py", "data_prep.py", "train_evaluate.py"))).hexdigest()
CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"f1": "f1", "roc_auc": "roc_auc", "recall": "recall",
           "precision": "precision", "accuracy": "accuracy"}


def make_pipe(X, model, scale=True):
    # Stage 1 scales numerics and ordinal-encodes categoricals; 'sampler' is a placeholder
    # so the grid can switch SMOTENC on/off; stage 2 one-hot encodes. SMOTENC (not plain
    # SMOTE) is used so synthetic customers keep valid categorical values instead of
    # fractional dummies. Inside an imblearn Pipeline the sampler runs only on training
    # folds -> no leakage into validation data.
    return Pipeline([("encode", build_encoder(X, scale)),
                     ("sampler", "passthrough"),
                     ("onehot", build_onehot(X)),
                     ("clf", model)])


def models(X):
    knn = KNeighborsClassifier()
    lr = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    n_num, n_cat = map(len, column_split(X))
    smote = ["passthrough", SMOTENC(categorical_features=list(range(n_num, n_num + n_cat)),
                                    random_state=RANDOM_STATE)]
    return {
        "KNN": (make_pipe(X, knn), {
            "clf__n_neighbors": [5, 11, 21, 31, 51, 71, 91, 121],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],                       # Manhattan vs Euclidean distance
            "sampler": smote,                       # KNN has no class_weight -> SMOTENC
        }),
        "LogisticRegression": (make_pipe(X, lr), {
            "clf__C": np.logspace(-3, 2, 8).round(4).tolist(),
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],
            "clf__class_weight": [None, "balanced"],
        }),
        "RandomForest": (make_pipe(X, rf, scale=False), {
            "clf__n_estimators": [300],             # more trees only reduce variance
            "clf__max_depth": [None, 10],
            "clf__min_samples_leaf": [1, 5, 10],
            "clf__max_features": ["sqrt", 0.3],
            "clf__class_weight": [None, "balanced"],
        }),
    }


def test_metrics(y, pred, proba):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba)}


def bootstrap_ci(y, pred, proba, n=1000):
    """95% percentile bootstrap CI for test-set F1 and ROC-AUC."""
    rng = np.random.default_rng(RANDOM_STATE)
    y, pred, proba = map(np.asarray, (y, pred, proba))
    f1s, aucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        f1s.append(f1_score(y[i], pred[i])); aucs.append(roc_auc_score(y[i], proba[i]))
    return {"f1_ci": np.percentile(f1s, [2.5, 97.5]).round(3).tolist(),
            "roc_auc_ci": np.percentile(aucs, [2.5, 97.5]).round(3).tolist()}


def paired_bootstrap(y, preds, probas, n=1000):
    """Paired bootstrap of test-set differences between tuned models (same resamples),
    so 'model A beats model B' is backed by an interval rather than eyeballed."""
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y)
    names = list(preds)
    d = {}
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    f1 = {m: np.array([f1_score(y[i], np.asarray(preds[m])[i]) for i in idx]) for m in names}
    auc = {m: np.array([roc_auc_score(y[i], np.asarray(probas[m])[i]) for i in idx]) for m in names}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ma, mb = names[a], names[b]
            row = {}
            for k, v in (("f1", f1), ("roc_auc", auc)):
                diff = v[ma] - v[mb]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                row[k] = {"mean_diff": round(float(diff.mean()), 4),
                          "ci95": [round(float(lo), 4), round(float(hi), 4)],
                          "significant": bool(lo > 0 or hi < 0)}
            d[f"{ma} - {mb}"] = row
    return d


def evaluate(name, setting, pipe, Xtr, ytr, Xte, yte):
    cv = cross_validate(pipe, Xtr, ytr, cv=CV, scoring=SCORING, n_jobs=-1,
                        return_train_score=True)
    pipe.fit(Xtr, ytr)
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    row = {"model": name, "setting": setting,
           **{f"cv_{k}": cv[f"test_{k}"].mean() for k in SCORING},
           "cv_f1_std": cv["test_f1"].std(),
           "train_f1": cv["train_f1"].mean(),
           **{f"test_{k}": v for k, v in test_metrics(yte, pred, proba).items()},
           **bootstrap_ci(yte, pred, proba)}
    return row, pipe, proba, pred


def main(only=None):
    df, X, y, groups = prepare()
    Xtr, Xte, ytr, yte, gtr, gte = split(X, y, groups)
    print(f"train {Xtr.shape}, test {Xte.shape}, churn rate train {ytr.mean():.3f} "
          f"test {yte.mean():.3f}")

    rows, fitted, probas, preds, best_params, tune_info = [], {}, {}, {}, {}, {}
    for name, (pipe, grid) in models(X).items():
        if only and name != only:
            continue
        cache = RES_DIR / f"cache_{name}.joblib"   # lets long runs resume per model
        c = joblib.load(cache) if cache.exists() else None
        if c is not None and c.get("fingerprint") == FINGERPRINT:
            rows += c["rows"]; fitted[name] = c["fitted"]; preds[name] = c["pred"]
            probas[(name, "A")], probas[(name, "B")] = c["probaA"], c["probaB"]
            best_params[name], tune_info[name] = c["params"], c["tune"]
            continue
        # ---- Setting A: defaults --------------------------------------------------
        r, p, pr, pd_ = evaluate(name, "A: default", pipe, Xtr, ytr, Xte, yte)
        rows.append(r); probas[(name, "A")] = pr
        # ---- Setting B: tuned -----------------------------------------------------
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=CV, scoring=SCORING, refit="f1", n_jobs=-1)
        gs.fit(Xtr, ytr)
        tune_info[name] = {"candidates": len(gs.cv_results_["params"]),
                           "fits": len(gs.cv_results_["params"]) * CV_FOLDS,
                           "seconds": round(time.time() - t0, 1),
                           "best_cv_f1": round(float(gs.best_score_), 4)}
        best_params[name] = {k: str(v) for k, v in gs.best_params_.items()}
        r, p, pr, pd_ = evaluate(name, "B: tuned", gs.best_estimator_, Xtr, ytr, Xte, yte)
        rows.append(r); fitted[name] = p; probas[(name, "B")] = pr; preds[name] = pd_
        joblib.dump({"rows": rows[-2:], "fitted": p, "pred": pd_, "probaA": probas[(name, "A")],
                     "probaB": pr, "params": best_params[name], "tune": tune_info[name],
                     "fingerprint": FINGERPRINT}, cache)
        pd.DataFrame(gs.cv_results_).to_csv(RES_DIR / f"cv_results_{name}.csv", index=False)
        print(name, best_params[name], tune_info[name])

    if only:
        return
    res = pd.DataFrame(rows)
    res.round(4).to_csv(RES_DIR / "model_comparison.csv", index=False)
    print(res[["model", "setting", "cv_f1", "cv_roc_auc", "train_f1", "test_accuracy",
               "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
               "f1_ci"]].round(3).to_string())

    # ---------- Figures -----------------------------------------------------------
    names = list(fitted)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, n in zip(axes, names):
        ConfusionMatrixDisplay(confusion_matrix(yte, preds[n]),
                               display_labels=["Stay", "Churn"]).plot(ax=ax, colorbar=False,
                                                                      cmap="Blues", values_format="d")
        ax.set_title(f"{n} (tuned)"); ax.grid(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_confusion_matrices.png", dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = dict(zip(names, sns.color_palette("Set1", 3)))
    for n in names:
        for s, ls in (("A", "--"), ("B", "-")):
            pr = probas[(n, s)]
            fpr, tpr, _ = roc_curve(yte, pr)
            a1.plot(fpr, tpr, ls=ls, c=colors[n], label=f"{n} {s} (AUC {roc_auc_score(yte, pr):.3f})")
            if s == "B":
                p_, r_, _ = precision_recall_curve(yte, pr)
                a2.plot(r_, p_, c=colors[n], label=f"{n} (AP {average_precision_score(yte, pr):.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=1)
    a1.set(title="ROC curves (A = default, B = tuned)", xlabel="FPR", ylabel="TPR (recall)")
    a2.axhline(yte.mean(), c="k", ls=":", lw=1, label=f"No-skill ({yte.mean():.3f})")
    a2.set(title="Precision-recall curves (tuned)", xlabel="Recall", ylabel="Precision")
    a1.legend(fontsize=8); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_roc_pr_curves.png", dpi=150); plt.close(fig)

    # Setting A vs B comparison bar chart
    m = res.melt(id_vars=["model", "setting"], value_vars=["test_recall", "test_f1", "test_roc_auc"],
                 var_name="metric", value_name="score")
    m["metric"] = m["metric"].str.replace("test_", "")
    g = sns.catplot(data=m, x="model", y="score", hue="setting", col="metric", kind="bar",
                    height=3.6, aspect=1.05, palette="Set2")
    for ax in g.axes.flat:
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8)
        ax.set_ylim(0, 1); ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=8)
    g.savefig(FIG_DIR / "08_setting_comparison.png", dpi=150); plt.close("all")

    # KNN: k vs CV F1 (bias-variance)
    cvk = pd.read_csv(RES_DIR / "cv_results_KNN.csv")
    bp = best_params["KNN"]
    sel = cvk[(cvk["param_clf__weights"] == bp["clf__weights"]) &
              (cvk["param_clf__p"].astype(str) == bp["clf__p"])].copy()
    sel["sampler"] = np.where(sel["param_sampler"].astype(str).str.contains("SMOTE"),
                              "SMOTE", "none")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for s, d in sel.groupby("sampler"):
        d = d.sort_values("param_clf__n_neighbors")
        ax.errorbar(d["param_clf__n_neighbors"], d["mean_test_f1"], yerr=d["std_test_f1"],
                    marker="o", capsize=3, label=f"sampler={s}")
    ax.set(title=f"KNN: k vs 5-fold CV F1 (weights={bp['clf__weights']}, p={bp['clf__p']})",
           xlabel="k (n_neighbors)", ylabel="CV F1"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_knn_k_curve.png", dpi=150); plt.close(fig)

    # Interpretability: LR coefficients and permutation importance of all tuned models
    lr = fitted["LogisticRegression"]
    coef = pd.Series(lr.named_steps["clf"].coef_[0],
                     index=feature_names(lr, Xtr)).sort_values()
    pd.DataFrame({"coef": coef}).round(4).to_csv(RES_DIR / "lr_coefficients.csv")
    coef = pd.concat([coef.head(8), coef.tail(8)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    a1.barh(coef.index, coef.values, color=np.where(coef > 0, "#d73027", "#4575b4"))
    a1.set(title="Logistic regression: largest coefficients", xlabel=
           "log-odds change (numerics per 1 SD; categories vs reference)")
    imp = {}
    for n in names:
        pi = permutation_importance(fitted[n], Xte, yte, scoring="roc_auc", n_repeats=10,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        imp[n] = pd.Series(pi.importances_mean, index=Xte.columns)
    imp = pd.DataFrame(imp)
    imp.round(4).to_csv(RES_DIR / "permutation_importance.csv")
    top = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index[:10]]
    top[::-1].plot.barh(ax=a2)
    a2.set(title="Permutation importance (drop in test ROC-AUC)", xlabel="mean decrease in AUC")
    fig.tight_layout(); fig.savefig(FIG_DIR / "10_interpretability.png", dpi=150); plt.close(fig)

    # ---------- Best model, fairness audit, persistence ----------------------------
    tuned = res[res["setting"] == "B: tuned"].set_index("model")
    best = tuned["cv_f1"].idxmax()          # selection uses CV on the TRAINING set only
    audit = {n: fairness_audit(yte, preds[n], gte) for n in names}
    ptest = {n: probas[(n, "B")] for n in names}
    with open(RES_DIR / "paired_bootstrap.json", "w") as f:
        json.dump(paired_bootstrap(yte, preds, ptest), f, indent=2)
    with open(RES_DIR / "fairness_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    joblib.dump(fitted[best], RES_DIR / f"best_model_{best}.joblib")
    with open(RES_DIR / "best_params.json", "w") as f:
        json.dump({"best_params": best_params, "tuning": tune_info, "selected": best}, f, indent=2)
    print("Selected model:", best)
    print(json.dumps(audit[best], indent=1))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)  # optional: train one model only
