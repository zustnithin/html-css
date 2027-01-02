# Day 5 — Model Comparison with Cross-Validation (2 Jan 2027)

Data: simulated (made by code), not real students.

## The idea in simple words

One train/test split can be lucky or unlucky — the score depends on which
students happened to land in the test part. **Cross-validation (CV)**
fixes this: split the 7,200 training students into 5 folds (parts).
Each round, 4 folds train the model and 1 fold tests it. Rotate 5 times,
so every training student is tested exactly once. Report the **mean ± std**
(average score, plus how much the 5 scores spread out). A small std means
a stable (steady) model; a big std means the score jumps around.

Rules kept today, so the comparison is fair:

- **Stratified folds** (each fold keeps the same ~70.4% placed rate), so
  no fold is accidentally easier than another.
- Same folds, same seed (42), same Day 3 cleaning pipeline for all
  5 models. Cleaning values are learned inside each fold from that
  fold's training part only — no leakage (using future information).
- CV runs on training students only. The 1,800 test students stay
  **locked** (untouched) until the final check, so we never pick a model
  by peeking at test answers.
- Plain default settings today. Tuning (trying different settings) is
  Day 6, also judged by CV.

## Results (fresh run, `python src/compare_models.py`)

Ranked by balanced accuracy (average recall of placed and not-placed),
because accuracy alone flatters the majority class (Day 4 lesson).

| Model | Accuracy | Balanced acc | F1 placed | ROC-AUC | Recall not-placed |
|---|---|---|---|---|---|
| **Logistic Regression** | **76.3% ± 1.0%** | **65.8% ± 1.5%** | 84.5% ± 0.6% | **0.780 ± 0.012** | **40.2% ± 2.7%** |
| Gradient Boosting | 75.8% ± 1.1% | 65.5% ± 1.9% | 84.1% ± 0.6% | 0.770 ± 0.015 | 40.1% ± 3.7% |
| Random Forest | 75.0% ± 1.1% | 64.5% ± 1.6% | 83.6% ± 0.7% | 0.758 ± 0.015 | 38.7% ± 2.6% |
| SVM | 75.8% ± 1.2% | 63.6% ± 1.6% | **84.5% ± 0.7%** | 0.737 ± 0.014 | 33.5% ± 2.9% |
| KNN | 71.9% ± 1.3% | 62.5% ± 1.7% | 81.1% ± 0.9% | 0.691 ± 0.020 | 39.5% ± 2.9% |

Full per-fold scores: `reports/model-comparison.json`.

## What this honestly says

- **Logistic Regression is first, but only just.** It beats Gradient
  Boosting by 0.3 points of balanced accuracy (65.8% vs 65.5%), which is
  smaller than the ±1.5–1.9% spread between folds. So the honest claim is
  "Logistic Regression and Gradient Boosting are tied at the top", not
  "Logistic Regression is clearly best". Its ROC-AUC (0.780 vs 0.770) is
  also the best, which supports keeping it as the leading candidate.
- **Simple beat fancy here.** The simulated data was generated from a
  mostly additive rule (each feature adds its own effect), so a linear
  model (straight-line weights) fits it well. Tree models shine when
  features interact in complicated ways; that signal is weak here.
- **SVM is the accuracy trap again:** joint-best F1 placed (84.5%) but the
  worst not-placed recall (33.5%). Judged by accuracy/F1 alone it looks
  top; judged fairly it is fourth.
- **KNN is last** on accuracy, balanced accuracy and ROC-AUC. Nearest
  neighbours suffer when many features are only weakly related — distance
  becomes noisy (unclear).
- Every model clearly beats the Day 4 dummy floor (50.0% balanced
  accuracy, 0% not-placed recall), but all still miss about 60% of
  not-placed students. Day 6 tunes the top models and studies the
  decision threshold (the probability cut-off for saying "placed").

## Viva one line

"I compared five models with stratified 5-fold cross-validation on the
training set only, ranked by balanced accuracy; Logistic Regression and
Gradient Boosting tied at the top around 65.5–65.8%, and the test set
stayed locked so model choice never peeked at it."
