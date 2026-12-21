"""Compare models with cross-validation, then train and save the best one.

Run from the project folder:  python model_2/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from model_2.features import FEATURES, TARGET  # noqa: E402

SEED = 42
THRESHOLD = 0.5
SCORES = ["accuracy", "precision", "recall", "f1", "roc_auc"]
# The six columns used by the first version of this project.
OLD_FEATURES = [
    "profile pic", "name==username", "private", "#posts", "#followers", "#follows",
]


def candidates():
    return {
        "baseline (always one class)": DummyClassifier(strategy="most_frequent"),
        # Counts range from 0 to millions, so logistic regression needs a log scale.
        "logistic regression": make_pipeline(
            FunctionTransformer(np.log1p),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=SEED
        ),
        "gradient boosting": GradientBoostingClassifier(random_state=SEED),
    }


def cross_val(model, x, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scoring = {s: s for s in SCORES}
    # The baseline never predicts "fake", which leaves precision undefined.
    scoring["precision"] = make_scorer(precision_score, zero_division=0)
    result = cross_validate(model, x, y, cv=cv, scoring=scoring)
    return {
        s: {
            "mean": round(float(result[f"test_{s}"].mean()), 4),
            "std": round(float(result[f"test_{s}"].std()), 4),
        }
        for s in SCORES
    }


def evaluate(model, x, y):
    proba = model.predict_proba(x)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred).ravel())
    return {
        "rows": len(y),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "brier": round(float(brier_score_loss(y, proba)), 4),
        "genuine_correct": tn,
        "genuine_flagged_as_fake": fp,
        "fake_missed": fn,
        "fake_caught": tp,
    }


def main():
    train = pd.read_csv(HERE / "data" / "train.csv").drop_duplicates()
    test = pd.read_csv(HERE / "data" / "test.csv")
    x, y = train[FEATURES], train[TARGET]

    models = candidates()
    cv = {name: cross_val(model, x, y) for name, model in models.items()}
    cv_old = cross_val(models["random forest"], x[OLD_FEATURES], y)

    # Choose on cross-validation only. The test set is used once, at the end.
    best = max(cv, key=lambda name: cv[name]["roc_auc"]["mean"])
    model = models[best].fit(x, y)
    metrics = {
        "selected_model": best,
        "threshold": THRESHOLD,
        "training_rows": len(train),
        "cross_validation": cv,
        "random_forest_with_old_6_features": cv_old,
        "test_set": evaluate(model, test[FEATURES], test[TARGET]),
    }

    joblib.dump(
        {
            "model": model,
            "name": best,
            "features": FEATURES,
            "threshold": THRESHOLD,
            "sklearn_version": sklearn.__version__,
            # Typical profiles the server compares against to explain a prediction.
            "background": x.sample(100, random_state=SEED).reset_index(drop=True),
        },
        HERE / "model.joblib",
        compress=3,
    )
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    for name, scores in {**cv, "random forest, old 6 features": cv_old}.items():
        print(f"{name:32}", "  ".join(f"{s}={scores[s]['mean']:.3f}" for s in SCORES))
    print("\nSelected:", best)
    print(json.dumps(metrics["test_set"], indent=2))


if __name__ == "__main__":
    main()
