# Evaluation protocol

Written: 2026-12-13 05:35:46 +0530 (before any model was fitted and before any result was looked at; only the file layout of the raw data had been viewed).

## Data and randomisation
- Hillstrom MineThatData e-mail challenge, 64,000 rows, three randomised arms (Mens E-Mail, Womens E-Mail, No E-Mail).
- Outcomes: visit, conversion, spend (two weeks after the e-mail).

## Part 1: randomised readout (full 64,000 rows, no modelling)
- Each e-mail arm vs No E-Mail, on visit, conversion and spend.
- Conversion and visit: difference in proportions, 95% Wald interval, two-sided z-test. Spend: difference in means, 95% Welch interval, plus a 2,000-resample bootstrap interval as a check.
- Balance: standardised mean difference of every covariate (dummies for categoricals) between each arm and control, plus a chi-square or F test per covariate. Threshold for concern: |SMD| > 0.1.
- Minimum detectable effect at 80% power, alpha 0.05, from the control rate and arm size.
- The "naive" readouts shown for contrast: average spend of e-mail recipients, and conversions credited to the e-mail as if all of them were caused by it.

## Part 2: observational trap (full 64,000 rows)
- Treatment is pooled: any e-mail (Mens or Womens) vs No E-Mail. The randomised truth is the pooled difference from Part 1 logic on all rows.
- Selection score s = z(-recency) + z(log(1 + history)), where z is standardisation over all rows. High s means a recent, high-value customer.
- Selection probability p(x) = 1 / (1 + exp(-1.5 * s)).
- Observational dataset: keep an e-mailed row with probability p(x), keep a No E-Mail row with probability 1 - p(x). The kept rows look like a campaign where the marketer mostly e-mailed recent, high-value customers. Outcomes are the real recorded outcomes, nothing is simulated.
- Estimators on the kept rows: (1) naive difference in means, (2) inverse-propensity weighting (IPW) with a logistic propensity model on all observed covariates, weights stabilised and clipped to the 1st and 99th percentile, (3) the same IPW but with the propensity model not allowed to see history (a hidden confounder).
- Intervals: 300 bootstrap resamples of the kept rows, refitting the propensity model each time. The main construction uses seed 7. A robustness check repeats the construction with 100 other seeds and reports the spread of the point estimates.
- Nothing here is tuned. The selection strength (1.5) is fixed above.

## Part 3: uplift targeting
- Treatment is pooled: any e-mail vs No E-Mail (e = share e-mailed, about 2/3, known from the design). Primary outcome: conversion. Secondary: spend, using the same scores.
- Split: 50% train, 50% holdout, stratified on the three arms, seed 42. The holdout is touched only once, at the end, to score the already fitted models. No tuning, model choice or depth choice uses it.
- Features: recency, log(1 + history), mens, womens, newbie, zip_code (one-hot), channel (one-hot). The history_segment column is dropped because it is a bucket of history.
- Candidate uplift models, hyperparameters fixed here and never changed:
  1. T-learner with logistic regression (C = 1).
  2. T-learner with gradient boosting (HistGradientBoosting, max_depth 3, learning_rate 0.05, max_iter 150, min_samples_leaf 200, l2 1.0).
  3. Class transformation (outcome flipped for controls, treated and control weighted to equal total weight, classifier is the same gradient boosting, uplift = 2 * P(Z=1) - 1).
  4. X-learner (same gradient boosting for all stages, blended with weight e).
- Baselines, scored on the same holdout with the same metric:
  - Email everyone (the straight line on the Qini plot).
  - Response model: gradient boosting trained on treated customers only to predict conversion, rank by predicted probability (the common mistake).
  - Rule of thumb: rank by recency (recent first) then history (high first), equal-weighted ranks.
- Model choice: 5-fold out-of-fold scores on the TRAIN half only, pick the candidate with the highest Qini coefficient. Then refit on all of train and score the holdout.
- Targeting depth choice: on the TRAIN out-of-fold scores of the chosen model, the smallest depth on a 5% grid where cumulative incremental conversions reaches at least 90% of their peak over the grid. This is a coverage rule. The full depth table is reported so a reader can apply their own cost per e-mail.
- Metrics (holdout): Qini curve (cumulative incremental conversions per 1,000 customers), Qini coefficient (area between the curve and the straight line, in conversions per 1,000 customers, averaged over depth), uplift at k (treated rate minus control rate among the top k%), incremental conversions per 1,000 e-mails at depth k = 1000 x uplift at k.
- Uncertainty: 500 bootstrap resamples of the holdout rows (same resample for every scorer), reported as 95% percentile intervals, including paired differences against both baselines.
- Robustness (reported, never used to choose anything): the whole Part 3 pipeline repeated for split seeds 1 to 5.

## Reporting rules
- Every run is written to a new folder under results/ and never overwritten. This file's SHA-256 is stored in each run.
- Any change to this protocol after a run is listed in a "Changes after first run" section below with the reason.

## Changes after first run
Logged 2026-12-13, after a first full run that crashed while writing its output file (no results were saved, and the holdout numbers it computed were never displayed or looked at).

1. Candidate models revised (Part 3). In that first run the train out-of-fold Qini coefficients of all four original candidates were at or below zero (about -0.05 to -0.4, the straight line being 0). I then looked at TRAIN data only: the effect of the e-mail by customer group (it is fairly uniform, 4 to 8 extra conversions per 1,000 in most groups) and a scan of regularisation strength with 3 repeated 5-fold runs on train. The scan showed single-run Qini values swing by +-0.1 to +-0.4 from fold noise alone, and that stronger regularisation helped. The candidate set is now: T-learner (logistic, C = 0.01), S-learner (one logistic model on x, t and x*t, C = 0.01), class transformation (logistic, C = 0.01), T-learner (shallow gradient boosting: max_depth 2, 60 rounds, learning_rate 0.05, min_samples_leaf 1000, l2 1.0), X-learner (same shallow boosting). The response-model baseline keeps its original setting (max_depth 3, 150 rounds, min_samples_leaf 200).
2. Out-of-fold scores are now the average of 3 repeated 5-fold runs (fold seeds 42, 43, 44) to reduce selection noise. Model choice and depth choice use these averaged train scores, still never the holdout.
3. Part 2 gains a third weighted estimator, "recency hidden" (propensity model not allowed to see recency), added because the first run showed that hiding history barely changes the answer, so it does not illustrate the hidden-confounder risk. The original "history hidden" estimator is kept and reported.
4. Honest caveat: the holdout split (seed 42) and split seeds 1 to 5 were scored by the first-run models in memory before the crash. I never saw those numbers, but the same rows are used again for the final run.
5. Part 2 gains an "unclipped" weighted estimator (same propensity model, no weight clipping). Reason: a diagnostic on 40 other random subsets (Part 2 does not use the Part 3 split) showed that the 1st/99th percentile clipping specified above leaves a visible upward bias (mean 0.0060 vs randomised 0.0050 conversion lift) and that unclipped weights are unbiased but noisier. Both are now reported. The clipped version stays the main weighted estimator as specified.
6. Part 3 gains a break-even e-mail cost: the cost per e-mail above which targeting the top k (k = 30%, 50% and the chosen depth) creates more net spend than e-mailing everyone, computed from the holdout spend gain curve of the chosen model, with a bootstrap interval. Reason: the coverage rule for depth picked a depth of 90% in the second run, so depth really is a cost decision, and this makes the cost explicit instead of assumed.
7. Run history: run_20261213_054338 used items 1 to 4 and is kept in results/ as a record. Items 5 and 6 were added after reading its output, so the final run is a later folder.

8. Clarification, logged 2026-12-14, no numbers changed. Part 2 weights: the text above says "stabilised and clipped". What the code does is compute raw inverse-propensity weights (1/e for e-mailed, 1/(1-e) for not e-mailed), clip them at the 1st and 99th percentile of all weights pooled across both arms, then use the normalised (Hajek) weighted means. Pooled clipping trims the control arm harder, because control weights are larger here, which is a likely cause of the upward bias in the clipped estimate. The unclipped estimator is reported next to it. The protocol SHA stored in earlier runs is of the file before this entry. Runs saved on 14 Dec 2026 or later store the SHA of this version. Same code path, same numbers.
9. Part 3 wording: the holdout is never used to choose a model, depth or setting, but it was scored more than once across the saved runs (see item 4 and the run history). Part 3 now also records the Python and package versions and the SHA-256 of the data file in each run.
