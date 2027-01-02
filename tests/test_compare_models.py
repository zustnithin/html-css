import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compare_models import get_models, make_cv, run_comparison  # noqa: E402
from preprocess import load_and_split  # noqa: E402

EXPECTED_MODELS = {
    "Logistic Regression", "Random Forest", "Gradient Boosting", "SVM", "KNN",
}
METRICS = ["accuracy", "balanced_accuracy", "f1_placed", "roc_auc",
           "recall_not_placed"]


@pytest.fixture(scope="module")
def results():
    # One full 5-fold comparison, shared by the tests below.
    return run_comparison()


def test_all_five_models_compared(results):
    assert {r["model"] for r in results} == EXPECTED_MODELS
    assert set(get_models()) == EXPECTED_MODELS


def test_every_model_has_five_fold_scores_in_range(results):
    for r in results:
        for metric in METRICS:
            folds = r["folds"][metric]
            assert len(folds) == 5
            assert all(0.0 <= s <= 1.0 for s in folds)
            assert min(folds) - 0.001 <= r[f"{metric}_mean"] <= max(folds) + 0.001
            assert r[f"{metric}_std"] >= 0.0


def test_ranked_by_balanced_accuracy(results):
    means = [r["balanced_accuracy_mean"] for r in results]
    assert means == sorted(means, reverse=True)


def test_every_model_beats_dummy_floor(results):
    # Day 4 dummy: 50.0% balanced accuracy, 0% not-placed recall.
    # Every real model must clearly clear that floor in CV too.
    for r in results:
        assert r["balanced_accuracy_mean"] > 0.55
        assert r["recall_not_placed_mean"] > 0.2
        assert r["roc_auc_mean"] > 0.6


def test_folds_are_stratified():
    # Each fold's test part keeps roughly the train placed rate (~70.4%),
    # so no fold is accidentally all-placed or all-not-placed.
    x_train, _x_test, y_train, _y_test = load_and_split()
    overall = y_train.mean()
    seen = []
    for _train_idx, fold_idx in make_cv().split(x_train, y_train):
        fold_rate = y_train.iloc[fold_idx].mean()
        assert abs(fold_rate - overall) < 0.02
        seen.extend(fold_idx.tolist())
    # Every training student is tested exactly once across the 5 folds.
    assert sorted(seen) == list(range(len(x_train)))
