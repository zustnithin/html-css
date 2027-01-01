"""Generate the simulated student placement dataset.

IMPORTANT: this data is SIMULATED (made by code, not collected from real
students). It is not IIT (ISM) records and must never be described as real.
The simulation rules are written below so anyone can read exactly how every
column and the target were created. Same seed -> same dataset, every time.

Run:  python src/generate_data.py
Output: data/students_simulated.csv  (9,000 rows)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_STUDENTS = 9000
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "students_simulated.csv"

BRANCHES = ["CSE", "ECE", "EE", "ME", "CE", "Chemical"]
BRANCH_PROBABILITY = [0.30, 0.22, 0.16, 0.14, 0.10, 0.08]
# Small branch effect in the simulation (log-odds scale). This is a made-up
# rule for learning, not a claim about real branches.
BRANCH_EFFECT = {"CSE": 0.55, "ECE": 0.30, "EE": 0.10,
                 "ME": -0.05, "CE": -0.15, "Chemical": -0.10}


def generate_dataframe(n_students: int = N_STUDENTS, seed: int = SEED) -> pd.DataFrame:
    """Return the simulated dataset as a DataFrame (reproducible)."""
    rng = np.random.default_rng(seed)

    branch = rng.choice(BRANCHES, size=n_students, p=BRANCH_PROBABILITY)
    cgpa = np.clip(rng.normal(7.6, 0.9, n_students), 5.0, 10.0)
    # Skill scores move together a little, like real students' skills do.
    dsa_score = np.clip(rng.normal(55 + 4 * (cgpa - 7.6), 18, n_students), 0, 100)
    python_score = np.clip(rng.normal(58 + 3 * (cgpa - 7.6), 17, n_students), 0, 100)
    ml_score = np.clip(rng.normal(45 + 0.25 * (python_score - 58), 18, n_students), 0, 100)
    coding_score = np.clip(0.55 * dsa_score + 0.45 * python_score
                           + rng.normal(0, 8, n_students), 0, 100)
    internships = rng.choice([0, 1, 2, 3], size=n_students, p=[0.38, 0.37, 0.18, 0.07])
    projects = np.clip(rng.poisson(2.2, n_students), 0, 8)
    backlogs = rng.choice([0, 1, 2, 3], size=n_students, p=[0.78, 0.14, 0.05, 0.03])
    communication_score = np.clip(rng.normal(60, 15, n_students), 0, 100)

    # Placement chance: a logistic (S-curve) rule + random noise, so no model
    # can get 100% - the noise is the part of real life we cannot see.
    logit = (
        -7.7
        + 0.55 * cgpa
        + 0.022 * dsa_score
        + 0.012 * python_score
        + 0.010 * ml_score
        + 0.014 * coding_score
        + 0.55 * internships
        + 0.16 * projects
        - 0.85 * backlogs
        + 0.012 * communication_score
        + np.array([BRANCH_EFFECT[b] for b in branch])
        + rng.normal(0, 0.55, n_students)
    )
    probability = 1 / (1 + np.exp(-logit))
    placed = (rng.random(n_students) < probability).astype(int)

    df = pd.DataFrame({
        "cgpa": cgpa.round(2),
        "branch": branch,
        "dsa_score": dsa_score.round(1),
        "python_score": python_score.round(1),
        "ml_score": ml_score.round(1),
        "coding_score": coding_score.round(1),
        "internships": internships,
        "projects": projects,
        "backlogs": backlogs,
        "communication_score": communication_score.round(1),
        "placed": placed,
    })

    # Deliberate missing values (~2%) in two columns, so the imputation
    # (filling missing values) step in preprocessing is real, not decorative.
    for column in ["ml_score", "communication_score"]:
        missing_mask = rng.random(n_students) < 0.02
        df.loc[missing_mask, column] = np.nan

    return df


def main() -> None:
    df = generate_dataframe()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} simulated rows to {OUTPUT_PATH}")
    print(f"Placed rate: {df['placed'].mean():.1%}")
    print("Reminder: SIMULATED data - not real student records.")


if __name__ == "__main__":
    main()
