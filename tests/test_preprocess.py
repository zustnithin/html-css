import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import (  # noqa: E402
    NUMERIC_FEATURES, add_features, build_preprocessor, load_and_split,
)


def test_engineered_features_are_row_wise_correct():
    df = pd.DataFrame({
        "dsa_score": [80.0], "python_score": [60.0],
        "ml_score": [np.nan], "coding_score": [70.0],
        "backlogs": [2], "internships": [1], "projects": [3],
    })
    out = add_features(df)
    assert out.loc[0, "avg_skill_score"] == 70.0  # missing ml_score skipped
    assert out.loc[0, "has_backlog"] == 1
    assert out.loc[0, "experience_count"] == 4


def test_split_is_stratified_and_target_not_a_feature():
    x_train, x_test, y_train, y_test = load_and_split()
    assert len(x_train) == 7200 and len(x_test) == 1800
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert "placed" not in x_train.columns


def test_pipeline_output_has_no_missing_values():
    x_train, x_test, _, _ = load_and_split()
    pre = build_preprocessor()
    train_clean = pre.fit_transform(x_train)
    test_clean = pre.transform(x_test)
    assert not np.isnan(train_clean).any()
    assert not np.isnan(test_clean).any()
    assert train_clean.shape[1] == test_clean.shape[1] == len(NUMERIC_FEATURES) + 6


def test_imputer_learns_median_from_train_only():
    """Leakage guard: learned median must equal the train median."""
    x_train, _, _, _ = load_and_split()
    pre = build_preprocessor()
    pre.fit(x_train)
    learned = pre.named_transformers_["num"].named_steps["imputer"].statistics_
    train_medians = x_train[NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(learned, train_medians)


def test_unknown_branch_does_not_crash():
    x_train, x_test, _, _ = load_and_split()
    pre = build_preprocessor().fit(x_train)
    weird = x_test.head(1).copy()
    weird.loc[:, "branch"] = "NEW_BRANCH"
    out = pre.transform(weird)
    assert out.shape[0] == 1 and not np.isnan(out).any()
