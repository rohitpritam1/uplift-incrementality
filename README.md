# Did the campaign actually cause the sales?

**The e-mail causes about 4.4 extra conversions per 1,000 customers e-mailed. In a campaign aimed at good customers, comparing recipients with non-recipients would have claimed 73% more. And on this data, no targeting method reliably beats e-mailing everyone.**

**Personal demonstration project.** It uses a public randomised e-mail experiment to answer the question every marketing team gets asked, and then shows how wrong the answer can be when there is no control group.

## The decision

A retailer runs an e-mail campaign. Someone has to decide two things:

1. Did the campaign cause the extra sales, or would those customers have bought anyway?
2. Next time, who should get the e-mail?

The first question needs an honest experiment readout. The second needs a model of who is *persuadable*, which is different from who is likely to buy.

## Data

- **Source:** Kevin Hillstrom's MineThatData E-Mail Analytics and Data Mining Challenge (2008), downloaded by `uplift/fetch.py` from the original link (`minethatdata.com`). The author published it for public analysis. No formal licence is stated, so the file is fetched, not copied into this repository.
- **Size:** 64,000 customers, 12 columns, about 3.9 MB.
- **A row:** one past customer. Covariates are recency (months since last purchase), past spend, whether they bought men's or women's items, new customer or not, zip type and channel.
- **Randomisation:** each customer was assigned at random to Men's e-mail (21,307), Women's e-mail (21,387) or No e-mail (21,306).
- **Outcomes** (two weeks after the e-mail): visited the site, converted, spend in dollars.

## Part 1: the honest readout

Each e-mail against the no-e-mail group, 95% confidence intervals (Wald for rates, Welch for spend). All 64,000 rows.

| | Men's e-mail | Women's e-mail | No e-mail |
|---|---|---|---|
| Visit rate | 18.28% | 15.14% | 10.62% |
| Lift in visit rate | +7.66 pts [7.00, 8.32] | +4.52 pts [3.89, 5.16] | |
| Conversion rate | 1.25% | 0.88% | 0.57% |
| Lift in conversion | +0.68 pts [0.50, 0.86] | +0.31 pts [0.15, 0.47] | |
| Spend per customer | $1.42 | $1.08 | $0.65 |
| Lift in spend | +$0.77 [0.49, 1.05] | +$0.42 [0.17, 0.68] | |

- Both e-mails work on all three outcomes. Men's e-mail beats Women's e-mail on conversion by 0.37 points [0.17, 0.56].
- **Balance check.** Customers in the three arms look the same before the e-mail. The largest standardised difference on any covariate is 0.014 (the usual worry level is 0.1) and no covariate test has p below 0.45. The randomisation did its job. This is the reason the comparison can be read causally.
- **Power.** With about 21,300 customers per arm and a 0.57% control conversion rate, the smallest lift this test could reliably detect (80% power, 5% significance) is 0.22 points, or 39% relative. The Women's e-mail lift of 0.31 points clears that bar, but not by much. Spend is noisier still: the smallest detectable spend lift is $0.37 to $0.41 per customer.
- **Why "people who got the e-mail spent $X" is not the answer.** Men's-e-mail recipients spent $1.42 each on average. Last-touch thinking credits the e-mail with all of it. The control group spent $0.65 with no e-mail at all, so only 54% of that spend is incremental for the Men's e-mail and 39% for the Women's e-mail. For conversions the incremental share is 54% and 35%. The e-mails work by getting more people to buy, not by making buyers spend more: the average order value among buyers is $113.5 (Men's), $121.9 (Women's) and $114.0 (control).

![Effect sizes with confidence intervals](docs/effect_sizes.png)

## Part 2: the trap (no control group)

**Question:** what would we have concluded if the marketer, as usual, had e-mailed mostly recent, high-value customers, and we compared e-mailed with not-e-mailed?

**How it is built.** Nothing is simulated. Each customer gets a score for "recent and high-value". An e-mailed customer is kept in the dataset with a probability that rises with that score. A not-e-mailed customer is kept with the opposite probability. Because the real assignment was random, the kept rows are exactly what a campaign aimed at good customers would have produced, with real outcomes (31,778 rows kept). In the kept data the e-mailed customers bought 3.9 months ago on average against 7.6 for the others, and had $359 of history against $131. Both e-mails are pooled as "e-mail" here. The randomised truth for that pooled e-mail is +0.50 points of conversion [0.35, 0.64] and +$0.60 of spend [0.38, 0.82].

| Method on the kept rows | Conversion lift (points) | Spend lift ($) |
|---|---|---|
| Randomised truth (all 64,000 rows) | 0.50 [0.35, 0.64] | 0.60 [0.38, 0.82] |
| Naive: e-mailed vs not e-mailed | **0.86** [0.66, 1.05] (1.73x the truth) | **0.97** [0.69, 1.25] (1.63x) |
| Weighted by propensity (clipped weights) | 0.61 [0.27, 0.99] (1.24x) | 0.79 [0.36, 1.25] (1.33x) |
| Weighted by propensity (no clipping) | 0.42 [-0.22, 1.05] (0.84x) | 0.72 [0.17, 1.35] (1.21x) |
| Weighted, but history hidden from the model | 0.63 [0.37, 0.92] | 0.82 [0.50, 1.13] |
| Weighted, but recency hidden from the model | 0.75 [0.52, 0.98] | 0.89 [0.61, 1.14] |

Intervals for the observational rows are bootstrap intervals (300 resamples, the propensity model refitted each time). Across 100 other random subsets the naive conversion lift averaged 0.90 points, the clipped weighted estimate 0.60 and the unclipped weighted estimate 0.50 (the truth is 0.50).

![Observational vs randomised](docs/bias_observational_vs_randomised.png)

What a leader should take from this:

- **The naive comparison overstates the lift by about 1.7x**, and its interval is tight and confidently wrong. The truth (0.50) sits below the bottom of the naive interval for conversion. A bigger dataset makes it more confident, not more correct.
- **Propensity weighting helps, but it is not a rescue.** With every driver of the selection visible to the model, weighting removes most of the bias. The clipped version still sits about 0.1 points high because clipping the large weights trades bias for stability. The unclipped version is right on average but each single estimate is so noisy that its interval runs from a negative lift to double the truth. In practice you get a choice between "stable and a bit biased" and "unbiased and too noisy to use".
- **It only fixes what you measured.** Hide recency from the model and the weighted answer is back to 1.5x the truth. Real campaigns are chosen by things the data does not hold (a manager's hunch, a promotion calendar), so there is always something hidden.
- **This is the best case for the method.** The selection rule here is a clean function of two columns that the model can see, so the propensity model is correctly specified. Real selection is messier.
- The fix is cheap: keep a small random holdout in every campaign.

## Part 3: who should get the e-mail next time

Pooled treatment (either e-mail against no e-mail), outcome is conversion. Spend is reported as a secondary check.

**Protocol** (written to `eval/PROTOCOL.md` before any model was fitted, with its changes logged):

- 50/50 train and holdout split stratified on the arm (seed 42), 32,000 customers each. The holdout is scored once, at the end.
- Five uplift models: T-learner (logistic), S-learner (one logistic model with e-mail interactions), class transformation (logistic), T-learner (shallow gradient boosting) and X-learner (shallow gradient boosting). All are written on scikit-learn in `uplift/models.py` so they run on any machine without extra libraries.
- Model and depth are chosen on train only, from out-of-fold scores (5 folds, averaged over 3 repeats). The chosen model is the S-learner. The depth rule picks the smallest share of customers that reaches 90% of the peak out-of-fold gain, which came out at **90%**.
- Baselines on the same holdout and the same metric: (a) e-mail everyone, (b) a response model that predicts who buys after getting the e-mail and targets the likeliest buyers (the common mistake), and (c) a rule of thumb that mails recent, high-value customers first.
- Intervals are 95% bootstrap intervals over the holdout (500 resamples, same resample for every method).

**Results on the held-out half.** Extra conversions per 1,000 e-mails sent, by targeting depth (share of customers e-mailed, highest scores first):

| Depth | S-learner (chosen) | Response model | Rule of thumb | E-mail everyone |
|---|---|---|---|---|
| 10% | 5.16 | 1.70 | 8.04 | 4.39 |
| 20% | 6.03 | 4.64 | 4.63 | 4.39 |
| 30% | 7.87 [3.13, 12.25] | 5.92 [1.85, 10.34] | 3.79 [-1.10, 8.37] | 4.39 |
| 50% | 6.04 [3.00, 9.27] | 5.96 [3.04, 9.13] | 6.00 [2.73, 9.64] | 4.39 |
| **90% (chosen depth)** | **4.61 [2.49, 6.99]** | 4.34 [2.37, 6.62] | 4.64 [2.65, 7.02] | 4.39 [2.43, 6.50] |

- **At the chosen depth the answer is 4.6 extra conversions per 1,000 e-mails, against 4.4 for e-mailing everyone.** The difference is +0.2 [-0.3, +0.9]. Taken at face value the S-learner is ahead in 79% of bootstrap resamples, which is not strong evidence.
- Qini coefficient (area between the Qini curve and the e-mail-everyone line, in extra conversions per 1,000 customers, averaged over depth): S-learner 0.41 [-0.21, 1.05], response model 0.22 [-0.40, 0.84], rule of thumb 0.26 [-0.36, 0.90]. The S-learner minus the response model is 0.19 [-0.34, 0.73]. Every interval includes zero.
- Secondary (spend): at 90% depth the S-learner yields $552 of extra spend per 1,000 e-mails against $573 for e-mailing everyone, difference [-$100, +$63].
- **The small-depth numbers look better (7.9 at 30%) but they are the least trustworthy.** A top slice is a small sample (about 9,600 customers at 30%, roughly 3,200 of them in the control group), and the interval at 30% runs from 3.1 to 12.2.
- **Repeating the whole pipeline on five other random splits** (reported, never used to choose anything) gives the same message. The chosen model changes from split to split (on the five other splits: T-learner boosted three times, T-learner logistic once, class transformation once). Across the 6 splits including the main one, the chosen model beat the response model on Qini in 2, beat the rule of thumb in 2, and beat e-mailing everyone at its chosen depth by more than 0.2 per 1,000 e-mails in 2. Its Qini was negative in 2 of the 6. The per-split numbers are in `results.json` under `robustness`.

![Qini curves and return per e-mail](docs/qini_curves.png)

**What this means.** The lift from the e-mail is similar for most kinds of customer. In `results.json` (`part1.heterogeneity`, full data) most groups sit between 3 and 6 extra conversions per 1,000. A few small groups are higher (customers who bought both men's and women's items 10.2 [4.4, 16.0], past spend $750 to $1,000 14.6 [5.2, 24.0]) but their intervals are wide. With that little to find, an uplift model has little to gain. The honest recommendation is:

- E-mail almost everyone. The e-mail does not cost much, and every group responds a little.
- The one thing the models can do is rank, and ranking only pays when sending has a real cost (send fees, unsubscribes, fatigue). The break-even cost per e-mail above which targeting the top 30% would beat e-mailing everyone is about $0.40 [0.03, 0.76] per e-mail, and for the top 50% $0.47 [0.08, 0.84]. Those intervals are wide, so treat them as a rough scale: if an e-mail costs a few cents, send to everyone.
- Do not rank by purchase probability. The response model has the lowest Qini of the three (0.22, though the gap is inside the noise) and in the top 10% it gets 1.7 extra conversions per 1,000 e-mails against 4.4 for e-mailing everyone. The likeliest buyers are often the ones who would have bought anyway.

## What I would do in production

- **Keep a randomised control in every campaign** (say 5 to 10% of the list, drawn at random and never e-mailed). It is the only thing that keeps the measurement honest after launch, and it provides the training data for the next model.
- **Measure incrementality, not attribution.** The weekly report is lift against the control group with an interval, not "conversions after e-mail".
- **Retrain on the latest randomised data** about every quarter, and score on the rolling holdout. Alert if the targeted group's lift over the control stops being above the e-mail-everyone lift.
- **Cost and ownership.** The data science team owns the model and its holdout evaluation. Marketing owns the cost per e-mail and the depth decision. The depth is chosen by cost, not by the model.
- **Failure modes to watch:** drift in who is on the list, a change in the offer between training and scoring, customers who see several campaigns at once (this data has one e-mail per customer), and models that look good only because the holdout is small.
- **If targeting stays marginal**, put the effort into the offer and the creative. Men's e-mail has the higher conversion rate than Women's e-mail in all three purchase-history groups (men's items only, women's only, both), which looks like a bigger lever than who gets mailed.

## Honest limits

- **One experiment, two weeks, 2008.** Outcomes are a short window and there is no long-run effect, no unsubscribe cost, and no effect on later purchases.
- **The uplift signal in this dataset is weak.** The holdout has 232 conversions among e-mailed customers and 69 among control customers, which makes Qini estimates noisy. The honest result is "no reliable gain from targeting", not "targeting does not work in general".
- **Model choice was revised once.** The first four candidates scored at or below zero on train out-of-fold Qini, so I read train-only diagnostics and switched to more regularised models. Holdout numbers were never seen before that, but the protocol file lists this and three other changes in full. Run history: `results/run_20261213_054338` (first revised candidate set), `results/run_20261213_054712` (adds the unclipped weights and the break-even cost), `results/run_20261213_055039` (same numbers, chart layout fixed) and `results/run_20261213_060332` (same numbers, adds the group table and split tallies). The numbers here come from the last run. All are kept, and a repeat run gives identical numbers.
- **Pooled treatment.** The two e-mails are pooled for targeting. A real programme would also choose *which* e-mail each customer gets. The data hints at it (Men's e-mail wins widely) but it was not modelled.
- **Part 2 is a construction.** It shows how a selection rule distorts a comparison. It does not measure any real campaign's bias.
- **Weighting method is basic.** Logistic propensity model, inverse-propensity weights. No doubly robust estimator, no matching.
- **The depth rule is lenient under noise.** The out-of-fold gain curve is close to a straight line, so the rule picked 90%. A different rule would pick a different depth.
- **Dataset is public and widely used.** It is a good test for method, not new evidence about any business.

## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uplift.run          # fetches the data, runs all three parts, writes results/run_<time>/ and docs/*.png
python -m pytest              # 19 tests
```

- `python -m uplift.run --skip-robustness` skips the five extra splits.
- Runtime: about 3 minutes for the full run (171 seconds in the final one) and under a minute for the tests on a desktop PC.
- Cost: no API calls and no paid services.
- Every run is written to a new folder under `results/`: `results.json` has every number in this README and `summary.md` is a readable version.
- If Windows antivirus intercepts HTTPS, `pip install --use-feature=truststore -r requirements.txt` fixes the download. The fetch script also uses the system certificate store.

Layout: `uplift/` (code: `fetch`, `data`, `stats`, `metrics`, `models`, `observational`, `pipeline`, `part1`, `plots`, `run`), `tests/` (confidence intervals, power, balance, uplift metrics, the observational construction and the learners), `eval/PROTOCOL.md`, `docs/` (charts and `DECISIONS.md`), `results/`.
