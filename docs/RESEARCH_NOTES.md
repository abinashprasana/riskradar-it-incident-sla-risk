# Research notes

What was wrong, what the literature says, what was done, and what it measured.
Ideas that did not help are kept. Numbers are filled in from `artifacts/` by
`scripts/render_docs.py`.

**How decisions were made.** Candidates were compared on three earlier time
splits inside the UCI modelling period (4, 11 and 18 April 2016), averaged over
three seeds. The rule was fixed first: gain on average, and lose no more than
0.005 on any split. Two exceptions to a clean protocol should be known. The test
period had been scored in earlier versions of the study, and once during this
revision, before notes 2b and the next point were fixed and everything was rerun.
And two candidate families were added after seeing earlier selection results:
dropping arrival counts, and averaging XGBoost with logistic regression. The
splits use the training and validation folds only. An earlier pass also used the
calibration fold, which conformal prediction needs untouched.

---

## 1. Fields filled from the future

**Problem.** `groupby().first()` returns the first *non-null* value. A category
left blank at event 1 was read from whichever later event filled it in.

**Sources.** The pandas documentation states that missing values are skipped by
default. Kapoor & Narayanan (2023) classify this as an illegitimate feature (L2).

**Done.** Fields are read from the literal first row. `tests/test_time_cut.py`
deletes every raw row after a cut-off and requires all earlier features to be
unchanged. It failed on the old code for four fields.

**Result.** No measurable effect: AUC moved by about as much as changing the
random seed (standard deviation 0.004 at k=1).

## 2. Arrival counts that knew the future

**Problem.** The same test found this one. Tickets made only of closing events
are dropped from the study, and were dropped from the arrival counts as well.
Nobody watching the queue could have known to leave them out.

**Done.** `QueueHistory` counts every ticket from its first logged row.

**Also corrected.** The model card said an open-ticket count needs future
information. It does not: whether a ticket is open *now* depends only on its rows
so far, and Teinemaa et al. (2019) use such a feature. It was built and tried. On UCI
it gained <!--v:uci.sel.open_cases.gain-->+0.008<!--/v--> on average but changed one split by <!--v:uci.sel.open_cases.worst-->−0.019<!--/v-->, so the rule
rejected it.

## 2b. A resolution flag used at the first event

**Problem.** `knowledge` was a model input and the third strongest at the first
event. <!--v:backfill.knowledge-->97.1%<!--/v--> of its final `True` values are already there
on the first row. It also marks a period: 37% of March tickets have it, and three
later ones.

**Source.** The UCI dataset page defines it as "whether a knowledge base document
was used to resolve the incident". Nobody knows that when a ticket opens.

**Done.** Excluded, with a test. The time-cut test cannot catch this kind, because
the export itself carries the late value in early rows. Only the field's meaning
gives it away, which is why inputs are declared one by one.

**Result.** Removing it helped. With nothing else changed, the original recipe
went from 0.764 to <!--v:uci.agg_original.pw-->0.772<!--/v--> over all prefixes: a flag that stops being used after
March taught the model something that no longer held.

## 3. BPI 2013 was sampled by closing date

**Problem.** Every case in the file closed between 30 April and 22 May 2012. With
a 240-hour deadline, a case opened well before that window has breached by
construction; all 886 opened before 22 April did. Opening date alone scores AUC
0.88 over the whole file, and the seven-day arrival count is a perfect stand-in
for the date. The published 0.91 was mostly this. It surfaced when removing two
arrival features cost 0.13 AUC, far more than queue length should be worth.

**Sources.** Kapoor & Narayanan (2023) list sampling bias in the test
distribution as leakage type L3.3. In epidemiology it is length bias in a
prevalent cohort (Brookmeyer, Gail & Polk 1987; Shen, Ning & Qin 2009), and the
standard remedy is to study cases that *begin* inside the window.

**Done.** The cohort is now the <!--v:bpi.n_cases_dense_window-->5,181<!--/v--> cases opened from
1 May. Every run records how well opening date alone predicts the label.

**Result.** AUC is <!--v:bpi.agg.pw-->0.684<!--/v-->. Date alone now scores <!--v:bpi.date_auc_test-->0.587<!--/v--> in
test. What remains is probably the other edge: cases still open when the file was
cut are missing.

**Also corrected.** The README said a time split of the whole BPI file drops
1,456 cases, "correcting" an earlier 4,081. The original code gives 4,081.

## 4. BPI folds were filtered differently

**Problem.** Prefixes already past the deadline were removed from test only, and
not at all for the GRU. The "fixed" cohort shrank from 309 to 251 cases along k.

**Sources.** Teinemaa et al. (2019) and Fahrenkrog-Petersen et al. (2022) cut
traces before the outcome is trivially known, in every fold.

**Done.** The cut is made once, in `pipeline.prepare`, for every fold and model.

## 5. The GRU comparison

**Problem.** The text set a pooled AUC against a gap averaged over the fixed
cohort. A paired comparison of the original results had the GRU *ahead* by 0.034
at k=1 and k=2. Vocabularies and scaling also used the test period.

**Sources.** Bouthillier et al. (2021): pair the comparison and account for
variance. TabReD (Rubachev et al. 2025): boosted trees lose part of their lead
under time-based splits.

**Done.** Same rows, five averaged seeds each, one measure, and a bootstrap that
resamples whole tickets.

**Result, UCI.** <!--v:uci.gru_vs_tabular.variable.all-->−0.024<!--/v--> overall
(<!--v:uci.gru_vs_tabular.variable.all.ci-->−0.034 to −0.015<!--/v-->); <!--v:uci.gru_vs_tabular.variable.k1-->−0.010<!--/v--> at
k=1 and <!--v:uci.gru_vs_tabular.variable.k4-->−0.043<!--/v--> at k=4. **BPI.** <!--v:bpi.gru_vs_tabular.variable.all-->−0.034<!--/v-->
(<!--v:bpi.gru_vs_tabular.variable.all.ci-->−0.080 to +0.011<!--/v-->). A blend, weighted on earlier splits,
changes UCI by <!--v:uci.blend_vs_tabular.variable.all-->+0.000<!--/v-->. On BPI it promised <!--v:bpi.blend.sel_gain-->+0.044<!--/v--> on its single validation fold and
delivered <!--v:bpi.blend_vs_tabular.variable.all-->−0.019<!--/v--> on test, a fair picture of what one small fold is worth. Not adopted.

## 6. Improving the model

| Idea | Source | UCI mean gain | Worst split | BPI |
|:--|:--|--:|--:|--:|
| One vote per ticket | Teinemaa et al. 2019, §4.1 | <!--v:uci.sel.case_weight.gain-->+0.001<!--/v--> | <!--v:uci.sel.case_weight.worst-->−0.009<!--/v--> | <!--v:bpi.sel.case_weight.gain-->+0.036<!--/v--> |
| No class weights | van den Goorbergh et al. 2022 | <!--v:uci.sel.no_class_weight.gain-->−0.003<!--/v--> | <!--v:uci.sel.no_class_weight.worst-->−0.006<!--/v--> | <!--v:bpi.sel.no_class_weight.gain-->+0.006<!--/v--> |
| Open-ticket count | Teinemaa et al. 2019 | <!--v:uci.sel.open_cases.gain-->+0.008<!--/v--> | <!--v:uci.sel.open_cases.worst-->−0.019<!--/v--> | <!--v:bpi.sel.open_cases.gain-->+0.001<!--/v--> |
| No arrival counts | note 3 | <!--v:uci.sel.no_arrivals.gain-->+0.027<!--/v--> | <!--v:uci.sel.no_arrivals.worst-->+0.011<!--/v--> | <!--v:bpi.sel.no_arrivals.gain-->+0.021<!--/v--> |
| Recent tickets count more | common practice | <!--v:uci.sel.recency.gain-->−0.009<!--/v--> | <!--v:uci.sel.recency.worst-->−0.023<!--/v--> | <!--v:bpi.sel.recency.gain-->−0.000<!--/v--> |
| Target encoding | Pargent et al. 2022 | <!--v:uci.sel.target_encoding.gain-->−0.072<!--/v--> | <!--v:uci.sel.target_encoding.worst-->−0.090<!--/v--> | <!--v:bpi.sel.target_encoding.gain-->−0.055<!--/v--> |
| Logistic regression | baseline | <!--v:uci.sel.logreg.gain-->+0.032<!--/v--> | <!--v:uci.sel.logreg.worst-->+0.010<!--/v--> | <!--v:bpi.sel.logreg.gain-->+0.004<!--/v--> |
| Random forest | baseline | <!--v:uci.sel.random_forest.gain-->+0.034<!--/v--> | <!--v:uci.sel.random_forest.worst-->+0.015<!--/v--> | <!--v:bpi.sel.random_forest.gain-->+0.049<!--/v--> |
| XGBoost + logistic regression | TabReD | <!--v:uci.sel.xgboost_logreg.gain-->+0.033<!--/v--> | <!--v:uci.sel.xgboost_logreg.worst-->+0.022<!--/v--> | <!--v:bpi.sel.xgboost_logreg.gain-->+0.011<!--/v--> |
| … with one vote per ticket | both | <!--v:uci.sel.xgboost_logreg.case_weight.gain-->+0.039<!--/v--> | <!--v:uci.sel.xgboost_logreg.case_weight.worst-->+0.028<!--/v--> | <!--v:bpi.sel.xgboost_logreg.case_weight.gain-->+0.048<!--/v--> |
| All three averaged | both | <!--v:uci.sel.xgboost_logreg_forest.gain-->+0.040<!--/v--> | <!--v:uci.sel.xgboost_logreg_forest.worst-->+0.033<!--/v--> | <!--v:bpi.sel.xgboost_logreg_forest.gain-->+0.028<!--/v--> |

UCI adopted the last row, tuned (<!--v:uci.sel.chosen.gain-->+0.048<!--/v-->). BPI adopted the random forest, on a single
random validation fold, which is weak evidence.

**On the test period.** UCI <!--v:uci.vs_original.variable.all-->+0.014<!--/v-->
(<!--v:uci.vs_original.variable.all.ci-->+0.008 to +0.020<!--/v-->), most of it in the first three events.
On the fixed cohort <!--v:uci.vs_original.fixed.all-->−0.003<!--/v-->
(<!--v:uci.vs_original.fixed.all.ci-->−0.020 to +0.014<!--/v-->). BPI <!--v:bpi.vs_original.variable.all-->+0.017<!--/v-->
(<!--v:bpi.vs_original.variable.all.ci-->−0.013 to +0.054<!--/v-->), which may be nothing.

**Why target encoding fails here.** The benchmark that favours it used ordinary
cross-validation. Each level is replaced by its past breach rate, and in this log
those rates fall from <!--v:drift.2016-03-->0.642<!--/v--> to <!--v:drift.2016-05-->0.234<!--/v--> in two months.

## 7. "How early" was never computed

**Problem.** The text said acting pays from the fifth or sixth event. No code
produced that.

**Sources.** Achenchabe et al. (2021) define the right moment by cost: the value
of a better decision against the price of waiting.

**Done.** `decision_value_by_k` tunes a threshold on validation tickets that
reached k, applies it to test tickets that did, and compares it with the better
of escalating all or none, with an interval.

**Result.** First event with a clear saving, for cheap / reference / expensive
escalation: UCI <!--v:uci.earliest.cheap-->1<!--/v--> / <!--v:uci.earliest.reference-->1<!--/v--> /
<!--v:uci.earliest.expensive-->1<!--/v-->, BPI <!--v:bpi.earliest.cheap-->1<!--/v--> /
<!--v:bpi.earliest.reference-->4<!--/v--> / <!--v:bpi.earliest.expensive-->7<!--/v-->.

## 8. Alarm thresholds

**Problem.** The search stopped at 0.98. Where escalating cannot pay, it still had
to fire sometimes, and the loss was blamed on the model.

**Sources.** Fahrenkrog-Petersen et al. (2022) compare against never and always
alarming. They also propose thresholds that depend on prefix length and a delay.

**Done.** Never and always are in the search. Both extensions are implemented.

**Result.** The policy is clearly worse than doing the simple thing in
<!--v:uci.alarm.cells_clearly_worse-->0<!--/v--> of <!--v:uci.alarm.sweep_cells-->24<!--/v--> UCI settings. The
extensions helped in <!--v:uci.alarm.cells_flexible_beats_plain-->8<!--/v--> and hurt in
<!--v:uci.alarm.cells_flexible_worse-->5<!--/v--> on UCI, and in
<!--v:bpi.alarm.cells_flexible_beats_plain-->13<!--/v--> and <!--v:bpi.alarm.cells_flexible_worse-->3<!--/v-->
on BPI. The simple threshold remains the reported policy.

## 9. Calibration

**Problem.** The breach rate was estimated by EM from uncalibrated scores, with
the label rate as the source prior.

**Sources.** Alexandari, Kundaje & Shrikumar (2020): calibrate first with a map
that has a bias term, and use the mean calibrated score as the source prior.
Kumar, Liang & Ma (2019) and Roelofs et al. (2022): binned calibration error is
biased upwards in small samples, and equal-mass bins with a correction reduce it.

**Result.** The corrected estimate works on BPI (<!--v:bpi.prior.em-->0.147<!--/v-->, true
<!--v:bpi.prior.test-->0.144<!--/v-->) and still fails on UCI (<!--v:uci.prior.em-->0.232<!--/v-->, true
<!--v:uci.prior.test-->0.396<!--/v-->). The method assumes only the breach rate moved. On UCI that
is not so, and supplying the true rate does not help either.

## 10. Conformal prediction

**Problem.** Averages over k were quoted as coverage. Bins too small for the
requested level used the largest observed score, which breaks the guarantee.

**Sources.** Podkopaev & Ramdas (2021): sets conditioned on the class stay valid
if only the breach rate shifts. Gibbs & Candès (2021): adapt the level online.

**Result at 90%.** UCI, per class: <!--v:uci.conf.90.label_conditional.coverage-->86.6%<!--/v-->
overall, <!--v:uci.conf.90.label_conditional.coverage_breach-->74.9%<!--/v--> of breaches. That
independently confirms the shift is more than the breach rate. BPI, per class:
<!--v:bpi.conf.90.label_conditional.coverage_breach-->87.3%<!--/v--> of breaches, up from
<!--v:bpi.conf.90.standard.coverage_breach-->45.4%<!--/v-->.

**A caution about adaptive conformal.** It lowers coverage on both logs: to
<!--v:uci.conf.90.adaptive.coverage-->78.2%<!--/v--> on UCI, where instant feedback would give <!--v:uci.conf.90.adaptive_no_delay.coverage-->90.4%<!--/v-->, and on BPI to
<!--v:bpi.conf.90.adaptive.coverage-->76.1%<!--/v-->. On BPI breaching tickets take about twice as
long to close, and none closes before the last prediction is made. The method hears only
about successes and tightens. Given outcomes instantly, which is impossible in
practice, it would have
reached <!--v:bpi.conf.90.adaptive_no_delay.coverage-->89.7%<!--/v-->.

## 11. Reproducibility

- The README's own example command overwrote the headline results. Output folders
  are now named by configuration and guarded.
- The leakage screen existed but only a test called it. It now runs on the
  training cases of every experiment and stores its report.
- PyTorch and SHAP were undeclared, and a missing SHAP left an old attribution
  file beside a new model. Both are extras now, and a missing one is an error.
- One XGBoost seed moves fixed-cohort AUC by about 0.004 at k=1, so every model is
  averaged over five.
- Python tests run in CI. BPI tests skip there because the data is not in the
  repository.

---

## Sources

Read in the relevant sections: Teinemaa, Weytjens, Fahrenkrog-Petersen, Podkopaev,
Alexandari, Gibbs, Kumar, Roelofs, Bouthillier, Achenchabe, Kapoor, Pargent, van
den Goorbergh, Rubachev. Abstract only: Brookmeyer, Shen.

- Achenchabe et al. (2021). Early Classification of Time Series. https://arxiv.org/abs/2005.09945
- Alexandari, Kundaje & Shrikumar (2020). Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat at Label Shift Adaptation. https://arxiv.org/abs/1901.06852
- Bouthillier et al. (2021). Accounting for Variance in Machine Learning Benchmarks. https://arxiv.org/abs/2103.03098
- Brookmeyer, Gail & Polk (1987). The prevalent cohort study and the acquired immunodeficiency syndrome. https://doi.org/10.1093/oxfordjournals.aje.a114646
- Fahrenkrog-Petersen et al. (2022). Fire Now, Fire Later. https://arxiv.org/abs/1905.09568
- Gibbs & Candès (2021). Adaptive Conformal Inference Under Distribution Shift. https://arxiv.org/abs/2106.00170
- Kapoor & Narayanan (2023). Leakage and the reproducibility crisis in machine-learning-based science. https://doi.org/10.1016/j.patter.2023.100804
- Kumar, Liang & Ma (2019). Verified Uncertainty Calibration. https://arxiv.org/abs/1909.10155
- pandas: GroupBy.first. https://pandas.pydata.org/docs/reference/api/pandas.api.typing.SeriesGroupBy.first.html
- Pargent et al. (2022). Regularized target encoding outperforms traditional methods. https://arxiv.org/abs/2104.00629
- Podkopaev & Ramdas (2021). Distribution-free uncertainty quantification for classification under label shift. https://arxiv.org/abs/2103.03323
- Roelofs et al. (2022). Mitigating Bias in Calibration Error Estimation. https://arxiv.org/abs/2012.08668
- Rubachev et al. (2025). TabReD. https://arxiv.org/abs/2406.19380
- Shen, Ning & Qin (2009). Analyzing Length-biased Data. https://doi.org/10.1198/jasa.2009.tm08614
- Teinemaa et al. (2019). Outcome-Oriented Predictive Process Monitoring. https://arxiv.org/abs/1707.06766
- van den Goorbergh et al. (2022). The harm of class imbalance corrections. https://arxiv.org/abs/2202.09101
- Weytjens & De Weerdt (2021). Creating Unbiased Public Benchmark Datasets. https://arxiv.org/abs/2107.01905
