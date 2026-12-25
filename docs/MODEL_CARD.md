# Model card — KAIROS

Prefix-based SLA-breach risk scoring for IT incident management, evaluated as
outcome-oriented predictive process monitoring. Regenerate every result with
`python scripts/run_all.py`. Numbers here are filled in from `artifacts/`.

## What the model does

Given the first `k` events of an incident, it scores how likely that incident is
to breach its SLA. One row per `(case, k)`, from what was logged by event `k`.

**Intended use.** Research and method demonstration. Ranking an open queue to
prioritise human review.

**Not for.** Automated action without a human in the loop; performance assessment
of the staff named in `resource` or owner fields; any organisation other than the
one whose log it was fitted on; reading a score as a probability.

## The models

| | UCI ServiceNow | BPI 2013 |
|:--|:--|:--|
| Learner | <!--v:uci.learner-->XGBoost + logistic regression + random forest<!--/v-->, averaged on the log-odds scale with equal weights | <!--v:bpi.learner-->random forest<!--/v--> |
| Seeds averaged | 5 | 5 |
| Training weight | <!--v:uci.weighting-->one vote per prefix, classes balanced<!--/v--> | <!--v:bpi.weighting-->one vote per prefix, classes balanced<!--/v--> |
| Chosen on | three earlier time splits | one random validation fold |
| Training cases | <!--v:uci.n_train-->9,602<!--/v--> | <!--v:bpi.n_train-->2,590<!--/v--> |

## Results

| | UCI | BPI 2013 |
|:--|--:|--:|
| AUC, all prefixes | <!--v:uci.agg.pw-->0.786<!--/v--> | <!--v:bpi.agg.pw-->0.684<!--/v--> |
| AUC at k=1, every ticket | <!--v:uci.agg.variable.k1-->0.782<!--/v--> (<!--v:uci.agg.variable.k1.ci-->0.771 to 0.795<!--/v-->) | <!--v:bpi.agg.variable.k1-->0.685<!--/v--> (<!--v:bpi.agg.variable.k1.ci-->0.629 to 0.736<!--/v-->) |
| AUC, long tickets, k=1 | <!--v:uci.agg.fixed.k1-->0.589<!--/v--> (<!--v:uci.agg.fixed.k1.ci-->0.528 to 0.645<!--/v-->) | <!--v:bpi.agg.fixed.k1-->0.597<!--/v--> (<!--v:bpi.agg.fixed.k1.ci-->0.504 to 0.683<!--/v-->) |
| AUC, long tickets, k=8 | <!--v:uci.agg.fixed.k8-->0.882<!--/v--> (<!--v:uci.agg.fixed.k8.ci-->0.854 to 0.909<!--/v-->) | <!--v:bpi.agg.fixed.k8-->0.698<!--/v--> (<!--v:bpi.agg.fixed.k8.ci-->0.618 to 0.773<!--/v-->) |
| Long tickets in test | <!--v:uci.agg.fixed.k8.n-->478<!--/v--> | <!--v:bpi.agg.fixed.k8.n-->186<!--/v--> |
| Change from the original recipe | <!--v:uci.vs_original.variable.all-->+0.014<!--/v--> (<!--v:uci.vs_original.variable.all.ci-->+0.008 to +0.020<!--/v-->) | <!--v:bpi.vs_original.variable.all-->+0.017<!--/v--> (<!--v:bpi.vs_original.variable.all.ci-->−0.013 to +0.054<!--/v-->) |

The first row averages per-length AUCs by how many prefixes each length has.
Version 1 displayed <!--v:leaky.auc-->0.967<!--/v-->, from features that exist only after closure.

## Data

**UCI ServiceNow** (DOI 10.24432/C57S4H). 24,918 cases, of which 1,816 contain
only closing events and are dropped. They breach at 0.163 against 0.382 for the
rest, so results describe tickets with at least one working event. The study uses
the <!--v:uci.n_cases_dense_window-->22,828<!--/v--> opened in March–May 2016.

The file is a snapshot of closed tickets: `closed_at`, `closed_code`,
`resolved_by` and `resolved_at` hold their final values from the first row. The
breach rate falls from <!--v:drift.2016-03-->0.642<!--/v--> in March to <!--v:drift.2016-05-->0.234<!--/v--> in May.

**BPI 2013** (DOI 10.4121/500573e6-accc-4b0c-9576-aa5468b10cee). There is no SLA
field: a case breaches if it runs longer than a stated 240 hours. The file was
sampled by closing date, so only the <!--v:bpi.n_cases_dense_window-->5,181<!--/v--> cases opened
from 1 May 2012 are used; for older ones the label follows from the sampling.
Prefixes already past the deadline are removed from every fold.

| Issue | Handling |
|:--|:--|
| `?` as missing token | parsed as missing at load |
| 5 events with `incident_state == '-100'` | dropped, counted in `run_config.json` |
| 5 events logged before `opened_at` | elapsed time clipped to 0 |
| 8 BPI cases still open at log end | dropped |
| Missing categories | an explicit `__MISSING__` level |

## Evaluation

| Fold | UCI cases | Job |
|:--|--:|:--|
| train | <!--v:uci.n_train-->9,602<!--/v--> | fit the model |
| val | <!--v:uci.n_val-->2,881<!--/v--> | alarm thresholds, GRU early stopping |
| calib | <!--v:uci.n_calib-->1,920<!--/v--> | calibrators and conformal quantiles |
| test | <!--v:uci.n_test-->5,707<!--/v--> | reported results |

Model choices are made on rolling splits of the first three folds. UCI test cases
all open after every training case has closed. The test period was scored in
earlier versions of this study, so it is held out but not never-opened. The
calibration fold is drawn at random from the modelling period, because the last
weeks before the boundary contain only short tickets.

## Features

Whitelisted by prefix: `static__` (first row), `dyn_cat__` / `dyn_num__` (value at
event k) and `num__` (running values and queue load). Excluded:

- `made_sla` (the label) and `active` (equivalent to `Closed`)
- `closed_at`, `closed_code`, `resolved_by`, `resolved_at` (back-filled)
- whole-trace totals such as resolution time
- `problem_id`, `rfc`, `vendor`, `caused_by` (98%+ missing, linked afterwards)
- BPI `SR Latest Impact` (constant within a case, so when it was set is unknown)

Guards: a forbidden-name check, a screen of the raw training log that stops a run
if an input describes the future, and a test that deletes everything after a
cut-off and requires earlier features not to change.

## Limitations

1. **One organisation per log.** Nothing transfers without refitting.
2. **Not calibrated.** No tested method fixes UCI's probabilities under its drift.
   Long-ticket calibration error is <!--v:uci.agg.fixed.k1.ece-->0.413<!--/v--> at k=1.
3. **Uncertainty sets fall short.** Nominal 90% sets cover
   <!--v:uci.conf.90.standard.coverage-->85.2%<!--/v--> of UCI rows and only
   <!--v:uci.conf.90.standard.coverage_breach-->67.4%<!--/v--> of those that breach.
4. **Costs are assumed.** The log has no interventions, so how many breaches an
   escalation prevents is a stated input, not a finding.
5. **BPI is a narrow check.** Random split, constructed label, one week of
   arrivals, <!--v:bpi.agg.fixed.k8.n-->186<!--/v--> long test tickets.
6. **Elapsed time at the first event** scores AUC <!--v:uci.elapsed_auc-->0.654<!--/v--> alone for
   reasons this log cannot explain. Do not read it causally.
7. **Never run on a live queue.** Drift this size would need monitoring and
   regular refitting.

These numbers are not a benchmark win; no published result is compared against.

## Governance

The intended use — ranking an internal IT queue for human review — would not
normally fall within EU AI Act Annex III high-risk categories, which for
critical infrastructure require the system to be a safety component in the
management or operation of that infrastructure. That assessment is stated here
so it can be checked, not asserted as a clearance, and it has not been reviewed
by anyone qualified to give a legal opinion.

Practices adopted regardless: this card; whitelist-based feature governance with
an automated leakage screen; recorded provenance (`run_config.json` captures
interpreter and library versions, dropped-row counts, and split configuration);
a test suite asserting fold disjointness and the absence of forbidden columns;
and human-in-the-loop framing throughout.

**Not yet done:** decision logging, drift monitoring, and any review of the
fairness implications of features naming individual staff (`opened_by`,
`resource`, owner fields). Those fields improve accuracy and carry obvious
potential for misuse as performance measures; the "not for" line above is a
statement of intent, not an enforced control.

## Reproducibility

Seeded, with pinned versions in `pyproject.toml`; `run_config.json` in each results
folder records the configuration and interpreter. Results were generated on Python
3.13.3. Fitted models are written to `artifacts/` but not committed.
