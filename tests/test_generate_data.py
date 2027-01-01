"""Day-1 tests: the simulated dataset is reproducible and sane."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate_data import BRANCHES, generate_dataframe  # noqa: E402

EXPECTED_COLUMNS = [
    "cgpa", "branch", "dsa_score", "python_score", "ml_score",
    "coding_score", "internships", "projects", "backlogs",
    "communication_score", "placed",
]


def test_shape_and_columns():
    df = generate_dataframe()
    assert len(df) == 9000
    assert list(df.columns) == EXPECTED_COLUMNS


def test_reproducible_same_seed():
    first = generate_dataframe(n_students=500, seed=42)
    second = generate_dataframe(n_students=500, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_target_is_binary_and_balanced_enough():
    df = generate_dataframe()
    assert set(df["placed"].unique()) == {0, 1}
    assert 0.60 < df["placed"].mean() < 0.80


def test_ranges_are_sane():
    df = generate_dataframe()
    assert df["cgpa"].between(5.0, 10.0).all()
    for col in ["dsa_score", "python_score", "coding_score"]:
        assert df[col].between(0, 100).all()
    assert set(df["branch"].unique()) <= set(BRANCHES)
    assert df["backlogs"].between(0, 3).all()


def test_missing_values_only_where_designed():
    df = generate_dataframe()
    assert df["ml_score"].isna().sum() > 0
    assert df["communication_score"].isna().sum() > 0
    for col in ["cgpa", "branch", "dsa_score", "placed"]:
        assert df[col].isna().sum() == 0
