"""Day 5: model comparison with 5-fold cross-validation.

Cross-validation (CV) = testing on rotating folds (parts) of the data.
The training students are split into 5 folds. Each round, 4 folds train
the model and the remaining fold tests it, so every training student is
tested exactly once. The final score is mean +/- std (average, plus how
much the 5 scores spread out). One single split can be lucky or unlucky;
5 rotating splits give a more honest comparison.

Rules used here, so the comparison is fair and leakage-safe:
- Same folds, same seed, same Day 3 preprocessing pipeline for all models.
  In every fold the cleaning values are learned from that fold's training
  part only, because preprocessing lives inside the pipeline.
- CV runs on the 7,200 training students only. The 1,800 test students
  stay locked (untouched) until the final check, so we never choose a
  model by peeking at the test answers.
- Models use plain default settings today. Tuning (trying settings) is
  Day 6, and it will also use CV, not the test set.
- Primary ranking metric: balanced accuracy (average recall of placed
  and not-placed), because accuracy alone flatters the majority class
  (see Day 4). ROC-AUC breaks ties.

Data: simulated (made by code), not real students.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import SEED, build_preprocessor, load_and_split

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "model-comparison.json"
N_SPLITS = 5

# Plain-language meaning of each model, for the notes/viva.
MODEL_NOTES = {
    "Logistic Regression": "learns a weight (importance number) per feature",
    "Random Forest": "many decision trees vote together",
    "Gradient Boosting": "small trees added one by one, each fixing "
                         "the previous trees' mistakes",
    "SVM": "draws the widest possible boundary between the two classes",
    "KNN": "copies the majority answer of the k nearest similar students",
}


def get_models():
    """The 5 models compared today, each behind the same preprocessing."""
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "SVM": SVC(random_state=SEED),
        "KNN": KNeighborsClassifier(),
    }
    return {
        name: Pipeline([("prep", build_preprocessor()), ("model", est)])
        for name, est in estimators.items()
    }


def make_cv():
    """Stratified folds: every fold keeps the same placed % as the train set."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def get_scoring():
    return {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "f1_placed": "f1",
        "roc_auc": "roc_auc",
        "recall_not_placed": make_scorer(recall_score, pos_label=0),
    }


def run_comparison():
    """5-fold CV for every model on training students only.

    Returns a list of dicts sorted best-first by balanced accuracy
    (mean), with ROC-AUC (mean) as tie-breaker.
    """
    x_train, _x_test, y_train, _y_test = load_and_split()
    cv = make_cv()
    scoring = get_scoring()

    results = []
    for name, model in get_models().items():
        scores = cross_validate(model, x_train, y_train, cv=cv,
                                scoring=scoring)
        entry = {"model": name, "note": MODEL_NOTES[name], "folds": {}}
        for metric in scoring:
            fold_scores = scores[f"test_{metric}"]
            entry["folds"][metric] = [round(float(s), 4)
                                      for s in fold_scores]
            entry[f"{metric}_mean"] = round(float(np.mean(fold_scores)), 4)
            entry[f"{metric}_std"] = round(float(np.std(fold_scores)), 4)
        results.append(entry)

    results.sort(key=lambda r: (r["balanced_accuracy_mean"],
                                r["roc_auc_mean"]), reverse=True)
    return results


def main():
    x_train, _x_test, y_train, _y_test = load_and_split()
    results = run_comparison()

    print(f"5-fold cross-validation on {len(x_train)} training students "
          f"(placed rate {y_train.mean():.1%}); test set untouched.")
    print("Ranked by balanced accuracy (mean of 5 folds).\n")
    header = (f"{'Model':<22}{'Accuracy':>16}{'Balanced acc':>16}"
              f"{'F1 placed':>16}{'ROC-AUC':>16}{'Recall not-pl.':>16}")
    print(header)
    print("-" * len(header))
    for r in results:
        def cell(metric):
            return f"{r[metric + '_mean']:.1%} ± {r[metric + '_std']:.1%}"
        print(f"{r['model']:<22}{cell('accuracy'):>16}"
              f"{cell('balanced_accuracy'):>16}{cell('f1_placed'):>16}"
              f"{cell('roc_auc'):>16}{cell('recall_not_placed'):>16}")

    report = {
        "data": "simulated (made by code), not real students",
        "method": f"{N_SPLITS}-fold stratified cross-validation on the "
                  f"{len(x_train)} training students only; "
                  "1,800 test students untouched",
        "seed": SEED,
        "ranked_by": "balanced_accuracy_mean, then roc_auc_mean",
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nBest by balanced accuracy: {results[0]['model']} "
          f"({results[0]['balanced_accuracy_mean']:.1%} ± "
          f"{results[0]['balanced_accuracy_std']:.1%})")
    print(f"Saved {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
