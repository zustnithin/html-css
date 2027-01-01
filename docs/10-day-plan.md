# 10-Day Build Plan — Student Placement Prediction (ML)

One meaningful commit per day, 29 Dec 2026 → 7 Jan 2027. Each day:
1. **Research ~5 minutes** on that day's question; write what was learned and
   the source in `docs/research-log.md`.
2. **Build** that day's chunk properly.
3. **Test** it (run the code / tests, check real output).
4. **Commit + push** (the user approves the push card each day).
5. Report: what was built, real numbers, what is next. No fake metrics.

Quality rules every day: simulated data always labelled; leakage-safe
(preprocessing fit on train data only); real measured numbers only; simple
English with hard words explained in brackets in docs/viva notes.

| Day | Date | Research question (5 min) | Build deliverable | Commit message | Verification |
|---|---|---|---|---|---|
| 1 | 29 Dec 2026 | How should an ML repo be structured so it is reproducible (anyone can re-run it)? | Repo, README, project structure, `src/generate_data.py`, data dictionary, research log, this plan, requirements, .gitignore, first tests | `Day 1: project structure, simulated data generation and data dictionary` | Generate data fresh; check 9,000 rows, placed rate, missing values; run Day-1 tests |
| 2 | 30 Dec 2026 | What EDA (exploratory data analysis = looking at data before modelling) checks catch problems early? | `src/eda.py`, saved charts in `reports/figures/`, EDA findings written in `docs/eda-findings.md` | `Day 2: exploratory data analysis with charts and findings` | Charts regenerate from script; findings match printed numbers |
| 3 | 31 Dec 2026 | What preprocessing mistakes cause leakage, and how do pipelines prevent them? | `src/preprocess.py` (imputation, scaling, one-hot encoding in one pipeline), feature engineering with reasons | `Day 3: leakage-safe preprocessing pipeline and feature engineering` | Pipeline fits on train only; unit tests for transform shape/no NaNs |
| 4 | 1 Jan 2027 | Why is a dummy baseline (always predict the majority class) necessary? | `src/train_baselines.py`: dummy + Logistic Regression, first metrics table | `Day 4: dummy baseline and logistic regression` | Metrics printed from a fresh run; dummy confusion matrix checked |
| 5 | 2 Jan 2027 | How does cross-validation (testing on rotating folds) give a more honest score than one split? | Model comparison: Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN with 5-fold CV | `Day 5: model comparison with cross-validation` | CV table saved to `reports/`; same split/seed for all models |
| 6 | 3 Jan 2027 | How do we tune hyperparameters (model settings) without overfitting the test set? | Tuning for the best model (grid/random search on train CV), threshold analysis | `Day 6: hyperparameter tuning and decision threshold analysis` | Best params chosen by CV only; test set touched once at the end |
| 7 | 4 Jan 2027 | How do we explain a model (feature importance, permutation importance) and check fairness across groups? | Interpretation, error analysis (where the model fails), fairness check by branch, limitations/ethics doc | `Day 7: model interpretation, error analysis and fairness check` | Importance chart + per-branch metrics from real run |
| 8 | 5 Jan 2027 | What makes a prediction app usable and safe (input validation, clear output)? | `app.py` (Streamlit) + `src/predict.py` CLI, saved model pipeline, example inputs | `Day 8: prediction app (Streamlit) and CLI` | Predict on example students; bad input handled with clear error |
| 9 | 6 Jan 2027 | What should tests cover in an ML project (data, preprocessing, model, prediction)? | Full test suite, `docs/VIVA_NOTES.md`, report outline | `Day 9: full test suite, viva notes and report outline` | All tests pass; viva notes in simple English |
| 10 | 7 Jan 2027 | What does a final reproducibility check look like (fresh clone, one-command run)? | Final polish, fresh end-to-end run, final README with real results table | `Day 10: final polish and verified end-to-end results` | Delete generated files, re-run everything from scratch, numbers match README |

## Notes for whoever runs a day

- Charts (PNG) and the saved model (joblib) are binary files: keep them in the
  local project, push the code that regenerates them. The GitHub snapshot push
  used here accepts UTF-8 text files only.
- The dataset CSV is text and can be pushed, but it is also regenerable from
  `src/generate_data.py` with seed 42.
- If a day's research changes the plan, write why in `docs/research-log.md`
  instead of silently changing direction.
