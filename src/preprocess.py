"""Day 3: leakage-safe preprocessing (cleaning data before modelling).

Leakage = using information the model should not see yet, for example
filling missing values with the median (middle value) of the *whole*
dataset including the test students. That makes the test score look
better than real life.

Rule used here: split first, then fit (learn) every cleaning value --
medians, means, scales, branch categories -- on the training students
only. The test students are only transformed (changed using those
already-learned values), never learned from.

The three engineered features are row-wise (each student alone), so
they cannot leak information between students:
- avg_skill_score: mean of dsa/python/ml/coding scores
- has_backlog: 1 if backlogs > 0 else 0
- experience_count: internships + projects
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "students_simulated.csv"
TARGET = "placed"
SEED = 42

BASE_NUMERIC = [
    "cgpa", "dsa_score", "python_score", "ml_score", "coding_score",
    "internships", "projects", "backlogs", "communication_score",
]
ENGINEERED_NUMERIC = ["avg_skill_score", "has_backlog", "experience_count"]
NUMERIC_FEATURES = BASE_NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = ["branch"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add row-wise features. Safe before or after the split."""
    out = df.copy()
    skill_cols = ["dsa_score", "python_score", "ml_score", "coding_score"]
    out["avg_skill_score"] = out[skill_cols].mean(axis=1, skipna=True)
    out["has_backlog"] = (out["backlogs"] > 0).astype(int)
    out["experience_count"] = out["internships"] + out["projects"]
    return out


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median-fill missing, then scale. Branch: one-hot encode."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def load_and_split(test_size: float = 0.2):
    """Load simulated data, add features, stratified train/test split."""
    df = add_features(pd.read_csv(DATA_PATH))
    features = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = df[TARGET]
    return train_test_split(
        features, target, test_size=test_size,
        random_state=SEED, stratify=target,
    )


def main() -> None:
    x_train, x_test, y_train, y_test = load_and_split()
    print(f"Train: {x_train.shape[0]} students, placed rate {y_train.mean():.1%}")
    print(f"Test:  {x_test.shape[0]} students, placed rate {y_test.mean():.1%}")
    print(f"Missing values before cleaning (train): "
          f"{int(x_train.isna().sum().sum())}")

    preprocessor = build_preprocessor()
    train_clean = preprocessor.fit_transform(x_train)   # learn: train only
    test_clean = preprocessor.transform(x_test)         # apply: test

    names = preprocessor.get_feature_names_out()
    print(f"Features after cleaning: {len(names)} "
          f"({len(NUMERIC_FEATURES)} numeric + branch one-hot)")
    print(f"Clean train shape: {train_clean.shape}, "
          f"clean test shape: {test_clean.shape}")
    import numpy as np
    print(f"Missing values after cleaning: "
          f"{int(np.isnan(train_clean).sum() + np.isnan(test_clean).sum())}")
    print("Leakage check: medians/scales/categories learned from train only.")


if __name__ == "__main__":
    main()
