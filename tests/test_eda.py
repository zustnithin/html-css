"""Day 2 tests: EDA summary matches the simulated dataset's known facts."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from eda import DATA, summarise  # noqa: E402


def test_summary_shape_and_balance():
    s = summarise(pd.read_csv(DATA))
    assert s["rows"] == 9000
    assert s["columns"] == 11
    assert s["duplicates"] == 0
    assert 0.65 < s["placed_rate"] < 0.75


def test_missing_only_where_designed():
    s = summarise(pd.read_csv(DATA))
    assert set(s["missing"]) == {"ml_score", "communication_score"}
    assert all(v > 0 for v in s["missing"].values())
