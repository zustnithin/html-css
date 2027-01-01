import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_baselines import run_baselines  # noqa: E402


def test_dummy_catches_zero_not_placed():
    dummy, _ = run_baselines()
    # Always "placed": every not-placed test student is missed.
    assert dummy["recall_not_placed"] == 0.0
    assert dummy["recall_placed"] == 1.0
    assert dummy["balanced_accuracy"] == 0.5
    assert dummy["roc_auc"] == 0.5
    cm = dummy["confusion_matrix"]
    assert cm[0][0] == 0 and cm[1][0] == 0  # never predicts not-placed


def test_logistic_beats_dummy_where_it_matters():
    dummy, logistic = run_baselines()
    assert logistic["accuracy"] > dummy["accuracy"]
    assert logistic["balanced_accuracy"] > dummy["balanced_accuracy"]
    assert logistic["roc_auc"] > 0.7
    assert logistic["recall_not_placed"] > 0.3


def test_confusion_matrices_cover_all_test_students():
    for result in run_baselines():
        total = sum(sum(row) for row in result["confusion_matrix"])
        assert total == 1800
