"""Day 4: dummy baseline + Logistic Regression, same test split.

Dummy baseline = a model that learns nothing from the student features.
Here it always predicts the most common class in training data
("placed", about 70%). It looks decent on accuracy (correct guesses)
while catching zero not-placed students. Any real model must clearly
beat it, especially on the not-placed class.

Logistic Regression = a simple real model that learns a weight
(importance number) for each cleaned feature and turns the total
into a placed probability (chance between 0 and 1).

Both models use the Day 3 leakage-safe preprocessing pipeline, fit
on training students only, and are judged on the same 1,800 test
students they never saw during training.
"""

import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from preprocess import build_preprocessor, load_and_split

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "baseline-metrics.json"


def score_model(name, model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_test, pred)), 4),
        "precision_placed": round(
            float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall_placed": round(float(recall_score(y_test, pred)), 4),
        "recall_not_placed": round(
            float(recall_score(y_test, pred, pos_label=0)), 4),
        "f1_placed": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        # [[true not-placed, predicted placed],
        #  [true placed, predicted placed]] rows=true, cols=predicted
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def run_baselines():
    x_train, x_test, y_train, y_test = load_and_split()
    dummy = Pipeline([
        ("prep", build_preprocessor()),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    logistic = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    return [
        score_model("Dummy (always placed)", dummy,
                    x_train, y_train, x_test, y_test),
        score_model("Logistic Regression", logistic,
                    x_train, y_train, x_test, y_test),
    ]


def main():
    results = run_baselines()
    for r in results:
        print(f"\n{r['model']}")
        print(f"  accuracy          {r['accuracy']:.1%}")
        print(f"  balanced accuracy {r['balanced_accuracy']:.1%}")
        print(f"  precision placed  {r['precision_placed']:.1%}")
        print(f"  recall placed     {r['recall_placed']:.1%}")
        print(f"  recall not-placed {r['recall_not_placed']:.1%}")
        print(f"  F1 placed         {r['f1_placed']:.3f}")
        print(f"  ROC-AUC           {r['roc_auc']:.3f}")
        print(f"  confusion matrix  {r['confusion_matrix']}")
    REPORT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
