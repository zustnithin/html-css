# Day 4 — Dummy Baseline and Logistic Regression (1 Jan 2027)

Data: simulated (made by code), not real students. Both models judged on
the same 1,800 test students, after Day 3 leakage-safe cleaning learned
from the 7,200 training students only.

## Results (fresh run, `python src/train_baselines.py`)

| Model | Accuracy | Balanced accuracy | Recall placed | Recall not-placed | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (always "placed") | 70.4% | 50.0% | 100% | **0%** | 0.500 |
| Logistic Regression | **75.1%** | **64.7%** | 90.1% | **39.2%** | **0.783** |

Confusion matrix (rows = true, columns = predicted; order not-placed, placed):

- Dummy: `[[0, 533], [0, 1267]]` — it never predicts not-placed, so all
  533 truly not-placed test students are missed.
- Logistic Regression: `[[209, 324], [125, 1142]]` — it correctly catches
  209 of the 533 not-placed students, while missing 125 placed students.

## Why the dummy matters

- Accuracy alone lies: 70.4% sounds decent, but the dummy learned nothing.
  It only repeats the majority class (most common answer).
- Balanced accuracy (average recall of both classes) exposes it: 50.0% is
  coin-flip level. Logistic Regression reaches 64.7%.
- ROC-AUC (how well the model ranks a placed student above a not-placed
  one): dummy 0.500 = no ranking skill; Logistic Regression 0.783 = real
  signal (useful information) in the features.
- Honest limit: even the real model misses most not-placed students
  (324 of 533 predicted placed). Day 5 compares stronger models with
  cross-validation (testing on rotating folds) before claiming anything.

## Viva one line

"A dummy baseline that always says placed gets 70.4% accuracy but catches
zero not-placed students, so I judge my model against it with balanced
accuracy and ROC-AUC, not accuracy alone."
