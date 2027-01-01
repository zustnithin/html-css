# Day 3 — Preprocessing (cleaning data before the model)

## The one idea to explain in viva
Split first. Learn cleaning values from training students only.
Then apply those same values to test students.

If we fill missing values using all 9,000 students, the model has
already seen a little information from the test students. That is
**leakage** (using information from the future / from the test set).
The score looks better than real life, so the result is fake-good.

## What the pipeline does (`src/preprocess.py`)
1. **Stratified split** (split keeping the same placed % in both parts):
   7,200 train / 1,800 test, seed 42.
2. **Numeric columns:** missing values filled with the train **median**
   (middle value), then **scaled** (brought to a similar range so no
   column wins only because its numbers are bigger).
3. **Branch:** one-hot encoding (one 0/1 column per branch). An unknown
   branch later becomes all zeros instead of crashing.
4. **New features** (each from that student's own row only, so no leakage):
   - `avg_skill_score` — average of DSA/Python/ML/coding scores
   - `has_backlog` — 1 if any backlog, else 0
   - `experience_count` — internships + projects

## Why median, not mean?
Median is not pulled by extreme values (very high/low outliers).
For scores with a few missing values, median is the safer fill.

## Proof it is leakage-safe
`tests/test_preprocess.py` checks the learned fill values equal the
**train** medians exactly, output has zero missing values, an unknown
branch does not crash, and the target `placed` is never a feature.
