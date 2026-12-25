<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo-light.svg" alt="KAIROS" width="420">
</picture>

# 🕰️ KAIROS — Incident SLA Breach Risk, Scored Early

**Ranking a live IT incident queue by SLA-breach risk from partial information, and measuring how early that call can be trusted.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://web-azx5.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-blend-189FDD?style=for-the-badge)](https://xgboost.readthedocs.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20control-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)](https://nextjs.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![WebGL](https://img.shields.io/badge/WebGL-3D%20room-990000?style=for-the-badge&logo=webgl&logoColor=white)](https://web-azx5.vercel.app/)

[![Tests](https://img.shields.io/github/actions/workflow/status/abinashprasana/riskradar-it-incident-sla-risk/python.yml?branch=main&style=for-the-badge&label=tests)](https://github.com/abinashprasana/riskradar-it-incident-sla-risk/actions/workflows/python.yml)
[![Site build](https://img.shields.io/github/actions/workflow/status/abinashprasana/riskradar-it-incident-sla-risk/web.yml?branch=main&style=for-the-badge&label=site%20build)](https://github.com/abinashprasana/riskradar-it-incident-sla-risk/actions/workflows/web.yml)
[![AUC](https://img.shields.io/badge/held--out%20AUC-0.786-ff4a1c?style=for-the-badge)](reports/)

<br/>

*UCI ServiceNow · BPI Challenge 2013 (Volvo IT) · prefix-based · out-of-time evaluation · CPU only*

</div>

---

## 📖 What this project is

A service desk lead looking at an open queue has a question that no accuracy figure answers: *which of these is going to miss its SLA, and do I know that yet?* KAIROS is my attempt to answer both halves properly.

Most tabular write-ups of this problem score one row per **finished** ticket. That is a post-mortem. It uses columns like total event count and resolution time, which only exist once the case is already closed. KAIROS treats every incident as a sequence and produces one row for each point along it: after the first event, after the first two, and so on. Each row carries only what the service desk could see at that moment.

On the UCI ServiceNow log, held out over time, the model ranks every incoming ticket at AUC **<!--v:uci.agg.variable.k1-->0.782<!--/v-->** from its first event. Escalating on that score already beats escalating everything or nothing, so the useful answer to "how early?" is: straight away, for the question of whom to look at first.

The name is the Greek word for the opportune moment, as distinct from *chronos*, clock time.

---

## 🖥️ Front end

<div align="center">

[![The KAIROS site: a photographic darkroom under red light](web/src/app/opengraph-image.jpg)](https://web-azx5.vercel.app/)

**[🔴 Open the live site](https://web-azx5.vercel.app/)**

</div>

The site explains the study as a photographic darkroom. A ticket becomes clear one event at a time, like a print in the developer.

- 💡 **Light switch:** red light shows what the model knew, white light shows what really happened
- ☎️ **Develop a ticket:** four real test tickets on their real clock, including a miss and a false alarm
- 🎞️ **Test strip:** accuracy after one to eight events
- ⏱️ **Timing:** turn the clock to see when escalating pays
- 🔎 **Contact sheet:** 478 real tickets re-rank as events arrive
- 🕳️ **Light leaks:** four data leaks, drawn and sealed

`web/` is a Next.js 16 static export. Every result it shows is read from `web/src/data/`, which `scripts/export_web_data.py` writes straight out of `artifacts/`, and a test checks that they still match.

```bash
cd web && npm install && npm run build && npx serve out
```

---

## ⚡ Quick stats

<div align="center">

|  | 🎯 AUC, whole queue | 📉 Long tickets, k=1 | 📈 Long tickets, k=8 | 🎫 Incidents | 🔢 Scored moments | 💰 Alarm saving |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **UCI ServiceNow** | **<!--v:uci.agg.pw-->0.786<!--/v-->** | **<!--v:uci.agg.fixed.k1-->0.589<!--/v-->** | **<!--v:uci.agg.fixed.k8-->0.882<!--/v-->** | **<!--v:uci.n_cases_dense_window-->22,828<!--/v-->** | **<!--v:uci.n_prefixes_total-->80,483<!--/v-->** | **<!--v:uci.alarm.saving-->23.6%<!--/v-->** |

</div>

---

## 🗃️ Datasets

| | UCI ServiceNow | BPI Challenge 2013 (Volvo IT) |
|:---|:---|:---|
| 📚 Cases / events in the file | 24,918 / 141,712 | 7,554 / 65,533 |
| ✂️ Cases used | <!--v:uci.n_cases_dense_window-->22,828<!--/v--> | <!--v:bpi.n_cases_dense_window-->5,181<!--/v--> |
| 📅 Opened | March–May 2016 | 1–6 May 2012 |
| 🏷️ Label | native `made_sla` flag | constructed: duration > 240 h |
| 📊 Breach rate in test | <!--v:uci.breach_test-->0.232<!--/v--> | <!--v:bpi.breach_test-->0.085<!--/v--> |
| 🔀 Split | out-of-time, straddlers dropped | random by case |
| 🪟 Longest prefix | 8 events | 8 events |

The UCI split tests on everything opened after **2016-05-05 15:00:15**: <!--v:uci.n_train-->9,602<!--/v--> training cases, <!--v:uci.n_val-->2,881<!--/v--> validation, <!--v:uci.n_calib-->1,920<!--/v--> calibration, <!--v:uci.n_test-->5,707<!--/v--> test. Another 2,718 cases were still running at the boundary and are dropped from training, because their outcome was not yet known. The test set is also reported with the <!--v:uci.running.n-->705<!--/v--> of them that were still producing events added back, as a live queue would have it: AUC <!--v:uci.running.auc-->0.813<!--/v-->.

**Only part of the BPI file can be used with a duration label.** Every case in it closed between 30 April and 22 May 2012, whenever it was opened. A ticket opened in March is there only because it was still open in May, so it has missed a ten-day deadline by construction: all 886 cases opened before 22 April breach. Epidemiologists call this length bias in a prevalent cohort. Keeping tickets opened inside the window removes most of it, and leaves one week of arrivals, too short for an out-of-time split.

> Amaral, C., Fantinato, M., & Peres, S. (2018). *Incident management process enriched event log* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57S4H
>
> Steeman, W. (2013). *BPI Challenge 2013, incidents* [Dataset]. 4TU.ResearchData. https://doi.org/10.4121/500573e6-accc-4b0c-9576-aa5468b10cee

---

## 🧠 How it works

```mermaid
flowchart TD
    classDef io    fill:#1d4ed8,color:#fff,stroke:#1e40af,rx:8
    classDef prep  fill:#4f46e5,color:#fff,stroke:#4338ca,rx:8
    classDef guard fill:#b45309,color:#fff,stroke:#92400e,rx:8
    classDef model fill:#7c3aed,color:#fff,stroke:#6d28d9,rx:8
    classDef eval  fill:#065f46,color:#fff,stroke:#064e3b,rx:8

    A["📄  Raw event log<br/>ServiceNow CSV · VINST CSV"]:::io
    B["Adapter<br/>canonical case / activity / timestamp<br/>+ declared feature whitelist"]:::prep
    C["Prefix log<br/>one row per k = 1..K per case<br/>features from the first k events only"]:::prep
    D["🔒  Leakage guards<br/>raw-log screen · forbidden names<br/>time-cut test: delete the future, features must not change"]:::guard
    E["Out-of-time split<br/>train · val · calib · test<br/>straddling cases removed"]:::guard
    F["Encoding<br/>aggregation, single bucket<br/>(index encoding runs as a control)"]:::prep

    A --> B --> C --> D --> E --> F --> G

    subgraph G["🧮  Model and decision layer"]
        direction TB
        M1["Candidate recipes<br/>learners · weights · load features<br/>chosen on earlier time splits, never on test"]:::model
        M2["Random search, 25 configs<br/>same earlier splits · seeds averaged"]:::model
        M3["Calibration on its own fold<br/>Platt · isotonic · beta · prior shift"]:::model
        M4["Split conformal, three ways<br/>label sets at 80 / 90 / 95%"]:::model
        M5["Cost-sensitive alarm<br/>one alarm per incident, threshold tuned on val"]:::model
        M1 --> M2 --> M3 --> M4 --> M5
    end

    G --> H["📊  Per-k evaluation<br/>fixed and variable cohorts<br/>1000-resample bootstrap intervals"]:::eval
    H --> I["📈  Figures · artifacts · KAIROS web export"]:::io
```

Features are **whitelisted, never blacklisted**, because the leaks in this log are not the ones you would think to exclude. A whitelist checks names, though, and one of the leaks was an allowed column holding a later value. So a test also deletes everything after a cut-off time and requires every earlier feature to stay identical.

### Choosing the model

Candidates are compared on three earlier time splits inside the modelling period. A change is adopted only if it gains on average and loses no more than 0.005 on any split. On UCI, <!--v:uci.sel.n-->48<!--/v--> candidates were tried:

| Change to the original XGBoost recipe | Mean gain | Worst split | |
|:--|--:|--:|:--|
| Average of XGBoost, logistic regression and random forest, tuned | <!--v:uci.sel.chosen.gain-->+0.048<!--/v--> | <!--v:uci.sel.chosen.worst-->+0.027<!--/v--> | **adopted** |
| Average of all three, untuned | <!--v:uci.sel.xgboost_logreg_forest.gain-->+0.040<!--/v--> | <!--v:uci.sel.xgboost_logreg_forest.worst-->+0.033<!--/v--> | |
| Average with logistic regression, one vote per ticket | <!--v:uci.sel.xgboost_logreg.case_weight.gain-->+0.039<!--/v--> | <!--v:uci.sel.xgboost_logreg.case_weight.worst-->+0.028<!--/v--> | |
| Average with logistic regression | <!--v:uci.sel.xgboost_logreg.gain-->+0.033<!--/v--> | <!--v:uci.sel.xgboost_logreg.worst-->+0.022<!--/v--> | |
| Random forest instead | <!--v:uci.sel.random_forest.gain-->+0.034<!--/v--> | <!--v:uci.sel.random_forest.worst-->+0.015<!--/v--> | |
| Logistic regression instead | <!--v:uci.sel.logreg.gain-->+0.032<!--/v--> | <!--v:uci.sel.logreg.worst-->+0.010<!--/v--> | |
| No arrival counts | <!--v:uci.sel.no_arrivals.gain-->+0.027<!--/v--> | <!--v:uci.sel.no_arrivals.worst-->+0.011<!--/v--> | |
| One vote per ticket | <!--v:uci.sel.case_weight.gain-->+0.001<!--/v--> | <!--v:uci.sel.case_weight.worst-->−0.009<!--/v--> | rejected |
| Favour recent tickets | <!--v:uci.sel.recency.gain-->−0.009<!--/v--> | <!--v:uci.sel.recency.worst-->−0.023<!--/v--> | rejected |
| Count of open tickets | <!--v:uci.sel.open_cases.gain-->+0.008<!--/v--> | <!--v:uci.sel.open_cases.worst-->−0.019<!--/v--> | rejected |
| Target encoding | <!--v:uci.sel.target_encoding.gain-->−0.072<!--/v--> | <!--v:uci.sel.target_encoding.worst-->−0.090<!--/v--> | rejected |

On the test period the adopted recipe gains **<!--v:uci.vs_original.variable.all-->+0.014<!--/v-->** over the original (<!--v:uci.vs_original.variable.all.ci-->+0.008 to +0.020<!--/v-->), and <!--v:uci.vs_original.variable.k1-->+0.020<!--/v--> at the first event. That is less than selection promised, as it should be when the best of many is picked. On the long-ticket cohort the change is <!--v:uci.vs_original.fixed.all-->−0.003<!--/v--> (<!--v:uci.vs_original.fixed.all.ci-->−0.020 to +0.014<!--/v-->), not distinguishable from zero. BPI's gain of <!--v:bpi.vs_original.variable.all-->+0.017<!--/v--> is not either (<!--v:bpi.vs_original.variable.all.ci-->−0.013 to +0.054<!--/v-->).

---

## 📊 Evaluation results

<div align="center">

| | UCI ServiceNow | BPI 2013 (Volvo IT) |
|:--|--:|--:|
| Model | <!--v:uci.learner-->XGBoost + logistic regression + random forest<!--/v--> | <!--v:bpi.learner-->random forest<!--/v--> |
| Test incidents | <!--v:uci.n_test-->5,707<!--/v--> | <!--v:bpi.n_test-->1,296<!--/v--> |
| Breach rate in test | <!--v:uci.breach_test-->0.232<!--/v--> | <!--v:bpi.breach_test-->0.085<!--/v--> |
| **AUC, all prefixes** (weighted by how many reach each length) | **<!--v:uci.agg.pw-->0.786<!--/v-->** | **<!--v:bpi.agg.pw-->0.684<!--/v-->** |
| AUC at the first event, every ticket | <!--v:uci.agg.variable.k1-->0.782<!--/v--> | <!--v:bpi.agg.variable.k1-->0.685<!--/v--> |
| 95% interval | <!--v:uci.agg.variable.k1.ci-->0.771 to 0.795<!--/v--> | <!--v:bpi.agg.variable.k1.ci-->0.629 to 0.736<!--/v--> |
| AUC on long tickets only, k=1 → k=8 | <!--v:uci.agg.fixed.k1-->0.589<!--/v--> → <!--v:uci.agg.fixed.k8-->0.882<!--/v--> | <!--v:bpi.agg.fixed.k1-->0.597<!--/v--> → <!--v:bpi.agg.fixed.k8-->0.698<!--/v--> |
| Split | out-of-time | random by case |

</div>

![earliness curve](reports/earliness_curve_uci.png)

**Two cohorts, two questions.** The *variable* cohort is every ticket still open at each `k`, which is what a queue looks like. Its breach rate climbs from <!--v:uci.agg.variable.k1.breach-->0.232<!--/v--> to <!--v:uci.agg.variable.k8.breach-->0.730<!--/v--> as short tickets close and leave. The *fixed* cohort follows the <!--v:uci.agg.fixed.k8.n-->478<!--/v--> tickets that reach eight events, so a change along that curve is a change in what the model knows.

**What the optimistic protocol would have claimed.** The same recipe on a random split of the UCI log scores <!--v:uci.agg_randomsplit.pw-->0.846<!--/v--> instead of <!--v:uci.agg.pw-->0.786<!--/v-->. Version 1 of this project, which used whole-trace features, displayed <!--v:leaky.auc-->0.967<!--/v-->.

<details>
<summary><b>🔁 What changed in the December 2026 revision</b></summary>

<br/>

The first published version of this study contained errors. They are corrected here, and [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md) gives the evidence and sources for each.

| Was published | Now | Why |
|:--|:--|:--|
| BPI AUC 0.91, "signal is present at intake" | <!--v:bpi.agg.pw-->0.684<!--/v--> | The file was sampled by closing date, so opening date alone gave the label away at AUC 0.88 |
| "Index encoding loses heavily on BPI" | <!--v:bpi.index.pw-->0.667<!--/v--> against <!--v:bpi.agg_logreg.pw-->0.634<!--/v--> | The gap was the same artefact |
| The GRU "genuinely loses" by 0.035 on UCI | Behind, by a fair measure: <!--v:uci.gru_vs_tabular.variable.all-->−0.024<!--/v-->, clearest from k=3 | Two different measures had been compared, and the original model was in fact behind at k=1–2 |
| Acting pays from "the fifth or sixth event" | From the first | Nothing had computed it |
| Conformal coverage 84.0% at a nominal 90% | <!--v:uci.conf.90.standard.coverage-->85.2%<!--/v--> | Averages over `k` were reported as row coverage |
| The alarm "loses" in 7 of 24 cost settings | It ties in them | The threshold search could not choose "never" |

Three leaks were also removed: blank ticket fields filled from later events, arrival counts that left out tickets which would later turn out to be resolved immediately, and the `knowledge` flag, which records how a ticket was resolved.

</details>

---

## 🔍 What the audit found

**The UCI log is a snapshot export of closed tickets, not an event stream.** Closure fields are back-filled onto every row. At the *first* event of each case:

| Column | Already populated | Equals the final value |
|:--|--:|--:|
| `closed_at` | <!--v:backfill.closed_at-->100.0%<!--/v--> | 100% |
| `closed_code` | <!--v:backfill.closed_code-->99.6%<!--/v--> | 100% |
| `resolved_by` | <!--v:backfill.resolved_by-->99.6%<!--/v--> | 100% |
| `resolved_at` | <!--v:backfill.resolved_at-->93.8%<!--/v--> | 100% |

The `knowledge` flag is subtler. It is defined as whether a knowledge article was used to *resolve* the ticket, yet <!--v:backfill.knowledge-->97.1%<!--/v--> of its final `True` values are present from the first row.

**There is heavy drift.** The monthly breach rate runs <!--v:drift.2016-03-->0.642<!--/v--> in March, <!--v:drift.2016-04-->0.243<!--/v--> in April and <!--v:drift.2016-05-->0.234<!--/v--> in May. In the training period the opening date alone separates outcomes at AUC <!--v:uci.date_auc_train-->0.785<!--/v-->. In the test period it scores <!--v:uci.date_auc_test-->0.501<!--/v-->, so the calendar is no help there.

**Dropping terminal-only cases costs something.** 1,816 cases consist solely of `Resolved` / `Closed` events and leave the study. Their breach rate is 0.163 against 0.382 for the cases retained.

---

## 🔬 Beyond the curve

<details open>
<summary><b>💰 When is it worth acting?</b></summary>

<br/>

An alarm fires once per ticket, under a stated cost model tuned on validation data. If escalating costs a tenth of a breach and prevents half of them:

| | Cost per ticket |
|:--|--:|
| never escalate | <!--v:uci.alarm.never_alarm-->2.32<!--/v--> |
| escalate everything | <!--v:uci.alarm.always_alarm_at_k1-->2.16<!--/v--> |
| **escalate at score ≥ <!--v:uci.alarm.tau_star-->0.38<!--/v-->** | **<!--v:uci.alarm.mean_cost-->1.65<!--/v-->** |

That saves <!--v:uci.alarm.saving-->23.6%<!--/v--> against the better trivial policy (<!--v:uci.alarm.saving_lo-->22.1%<!--/v--> to <!--v:uci.alarm.saving_hi-->25.1%<!--/v-->), catching <!--v:uci.alarm.recall-->89.4%<!--/v--> of breaches at <!--v:uci.alarm.precision-->56.4%<!--/v--> precision.

![value of deciding at each event](reports/decision_by_k.png)

Deciding once, at the first event, already saves <!--v:uci.act.reference.k1-->12.3%<!--/v--> (<!--v:uci.act.reference.k1.ci-->11.3% to 13.4%<!--/v-->). Among tickets that survive to later events most go on to breach, so at this price escalating all of them is hard to beat. On BPI it takes until event <!--v:bpi.earliest.reference-->4<!--/v-->.

Across <!--v:uci.alarm.sweep_cells-->24<!--/v--> combinations of cost and effectiveness the policy clearly wins in <!--v:uci.alarm.cells_clearly_beating_trivial-->17<!--/v--> and is clearly worse in <!--v:uci.alarm.cells_clearly_worse-->0<!--/v-->. In the rest it correctly chooses never to escalate. Separate early and late thresholds and a firing delay were also tried. On UCI they helped in <!--v:uci.alarm.cells_flexible_beats_plain-->8<!--/v--> settings and hurt in <!--v:uci.alarm.cells_flexible_worse-->5<!--/v-->, so the single threshold stays.

</details>

<details>
<summary><b>📐 Calibration: nothing fixes the UCI scores, and that is informative</b></summary>

<br/>

| Expected calibration error, all prefixes | UCI (drifting) | BPI (stable) |
|:--|--:|--:|
| uncalibrated | <!--v:uci.cal.uncalibrated.variable-->0.035<!--/v--> | <!--v:bpi.cal.uncalibrated.variable-->0.153<!--/v--> |
| Platt | <!--v:uci.cal.platt.variable-->0.037<!--/v--> | <!--v:bpi.cal.platt.variable-->0.042<!--/v--> |
| isotonic | <!--v:uci.cal.isotonic.variable-->0.039<!--/v--> | <!--v:bpi.cal.isotonic.variable-->0.043<!--/v--> |
| beta | <!--v:uci.cal.beta.variable-->0.037<!--/v--> | <!--v:bpi.cal.beta.variable-->0.041<!--/v--> |
| Platt + estimated breach rate (EM) | <!--v:uci.cal.prior_shift_em.variable-->0.164<!--/v--> | <!--v:bpi.cal.prior_shift_em.variable-->0.032<!--/v--> |
| Platt + true breach rate (needs test labels) | <!--v:uci.cal.prior_shift_oracle.variable-->0.086<!--/v--> | <!--v:bpi.cal.prior_shift_oracle.variable-->0.030<!--/v--> |

On BPI every method helps, and the EM estimate of the breach rate is right: <!--v:bpi.prior.em-->0.147<!--/v--> against a true <!--v:bpi.prior.test-->0.144<!--/v-->. On UCI the same procedure says <!--v:uci.prior.em-->0.232<!--/v--> against <!--v:uci.prior.test-->0.396<!--/v-->, and even the true rate makes calibration worse. A change in breach rate alone cannot do that, so what a risky ticket looks like has changed too.

</details>

<details>
<summary><b>🎯 Conformal sets: three methods, none reaches its target on UCI</b></summary>

<br/>

At a nominal 90%:

| Method | UCI covered | of breaches | single answer | BPI covered | of breaches | single answer |
|:--|--:|--:|--:|--:|--:|--:|
| standard | <!--v:uci.conf.90.standard.coverage-->85.2%<!--/v--> | <!--v:uci.conf.90.standard.coverage_breach-->67.4%<!--/v--> | <!--v:uci.conf.90.standard.decided_rate-->76.8%<!--/v--> | <!--v:bpi.conf.90.standard.coverage-->86.9%<!--/v--> | <!--v:bpi.conf.90.standard.coverage_breach-->45.4%<!--/v--> | <!--v:bpi.conf.90.standard.decided_rate-->84.9%<!--/v--> |
| per class | <!--v:uci.conf.90.label_conditional.coverage-->86.6%<!--/v--> | <!--v:uci.conf.90.label_conditional.coverage_breach-->74.9%<!--/v--> | <!--v:uci.conf.90.label_conditional.decided_rate-->70.1%<!--/v--> | <!--v:bpi.conf.90.label_conditional.coverage-->88.8%<!--/v--> | <!--v:bpi.conf.90.label_conditional.coverage_breach-->87.3%<!--/v--> | <!--v:bpi.conf.90.label_conditional.decided_rate-->38.9%<!--/v--> |
| adaptive | <!--v:uci.conf.90.adaptive.coverage-->78.2%<!--/v--> | <!--v:uci.conf.90.adaptive.coverage_breach-->72.8%<!--/v--> | <!--v:uci.conf.90.adaptive.decided_rate-->28.4%<!--/v--> | <!--v:bpi.conf.90.adaptive.coverage-->76.1%<!--/v--> | <!--v:bpi.conf.90.adaptive.coverage_breach-->28.6%<!--/v--> | <!--v:bpi.conf.90.adaptive.decided_rate-->81.1%<!--/v--> |

Overall coverage hides the problem: the standard method misses breaches far more often than its label suggests. Per-class sets repair that on BPI. On UCI they only narrow the gap, for the reason the calibration table gives.

The adaptive method learns from each outcome as the ticket closes, and it backfires on both logs. Breaching tickets close later, so at first it hears mostly about tickets that went well, and it tightens its sets when it should not. Any SLA problem has this delay built in.

</details>

<details>
<summary><b>🔤 Does the order of events matter?</b></summary>

<br/>

| Log | Cross-fitted gain from order | Same test in-sample |
|:--|--:|--:|
| UCI | <!--v:uci.order.cv-->−0.0014<!--/v--> | <!--v:uci.order.insample-->+0.0116<!--/v--> |
| BPI 2013 | <!--v:bpi.order.cv-->+0.0020<!--/v--> | <!--v:bpi.order.insample-->+0.0375<!--/v--> |

The activity sequence adds nothing over the same activities sorted. A <!--v:uci.gru.params-->28,603<!--/v-->-parameter GRU agrees. Averaged over five seeds and scored on the same rows, its prefix-weighted AUC differs from the headline model's by <!--v:uci.gru_vs_tabular.variable.all-->−0.024<!--/v--> on UCI (<!--v:uci.gru_vs_tabular.variable.all.ci-->−0.034 to −0.015<!--/v-->) and <!--v:bpi.gru_vs_tabular.variable.all-->−0.034<!--/v--> on BPI (<!--v:bpi.gru_vs_tabular.variable.all.ci-->−0.080 to +0.011<!--/v-->). On UCI the gap is small at the first two events and widens from the third. A blend of the two, weighted on earlier splits, changes AUC by <!--v:uci.blend_vs_tabular.variable.all-->+0.000<!--/v--> on UCI and <!--v:bpi.blend_vs_tabular.variable.all-->−0.019<!--/v--> on BPI, so it was not adopted.

</details>

---

## 🧪 Encoding comparison

![encoding](reports/encoding_comparison.png)

With logistic regression held fixed, prefix-weighted AUC is <!--v:uci.agg_logreg.pw-->0.763<!--/v--> for aggregation and <!--v:uci.index.pw-->0.766<!--/v--> for index encoding on UCI, and <!--v:bpi.agg_logreg.pw-->0.634<!--/v--> and <!--v:bpi.index.pw-->0.667<!--/v--> on BPI. Index encoding, with its separate model per length, does better early and worse late. Neither is a clear winner here.

---

## 📁 Project structure

```
riskradar/
├── logspec.py              LogSpec + the feature whitelist
├── adapters/               one module per log → canonical event frame
├── pipeline.py             load, split, label, prefixes: the same rows for every script
├── prefix_log.py           prefix construction, queue history, leakage screen
├── splitting.py            out-of-time split, rolling selection splits, random fallback
├── encoding.py             aggregation + index encoding
├── models.py               Recipe: every choice that defines the model, seed averaging
├── evaluation.py           per-k metrics, paired bootstrap, calibration error
├── calibration.py          Platt · isotonic · beta · EM prior shift
├── conformal.py            standard · per-class · adaptive
├── alarm.py                cost model, alarm policies, value of acting at k
└── torch_seq.py            PrefixGRU, the sequence-model control

scripts/                    run_all.py runs everything in dependency order
tests/                      leakage, folds, cohorts, decision layer, runners, docs
docs/MODEL_CARD.md          intended use and limits
docs/RESEARCH_NOTES.md      each problem: sources, decision, measured result
artifacts/, reports/        results, figures, web export
legacy/                     version 1, kept to reproduce its 0.967
web/                        the Next.js site: components, data, artwork
```

---

## ⚙️ How to run

**1. Clone and install**
```bash
git clone https://github.com/abinashprasana/riskradar-it-incident-sla-risk.git
cd riskradar-it-incident-sla-risk
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell; use source .venv/bin/activate elsewhere
pip install -e ".[all]"           # or ".[dev]" without PyTorch and SHAP
```

**2. Get the data.** `incident_event_log.csv` (UCI) is in the repository. Put the BPI Challenge 2013 export at `csv_files/VINST cases incidents.csv`.

**3. Run everything** (CPU only; about 30 minutes on an 8-thread laptop, mostly model selection and the GRU)
```bash
python scripts/run_all.py                 # everything, from raw logs to this README's numbers
python scripts/run_all.py --skip-select   # keep the committed recipes
```

**4. Test**
```bash
python -m pytest tests/ -q
python scripts/render_docs.py --check     # every marked number here matches artifacts/
```

<details>
<summary>⚙️ Run individual steps</summary>

```bash
# One arm, any combination
python scripts/run_experiment.py --log uci_servicenow --learner logreg

# Choose the model again on earlier time splits
python scripts/select_model.py --log uci_servicenow

# The as-shipped baseline, from the original v1 modules
python scripts/run_leaky_baseline.py

# Calibration, conformal, alarm
python scripts/run_calibration.py --log uci_servicenow
python scripts/run_conformal.py   --log uci_servicenow
python scripts/run_alarm.py       --log uci_servicenow

# The sequence-model control (needs torch)
python scripts/run_gru.py --log uci_servicenow --seeds 5

# Figures, web data, and the numbers in this README
python scripts/make_figures.py
python scripts/export_web_data.py
python scripts/render_docs.py
```

Each configuration gets its own folder, and writing over a different one needs `--force`.

</details>

---

## ⚠️ Limitations

**One organisation per log.** Nothing here transfers to another service desk without refitting.

**The test period is not untouched.** It was scored in earlier versions of this study. Model choices no longer depend on it, but it cannot be called never-opened.

**Scores rank; they are not probabilities.** On long UCI tickets the calibration error is <!--v:uci.agg.fixed.k1.ece-->0.413<!--/v--> at the first event and <!--v:uci.agg.fixed.k8.ece-->0.038<!--/v--> at the eighth.

**One feature is not understood.** Hours elapsed at the first event scores AUC <!--v:uci.elapsed_auc-->0.654<!--/v--> alone, though its median is zero. Creation channel was the suspected reason, but every test ticket has the same `contact_type`, so this log cannot confirm it.

**BPI answers a narrower question.** Random split, constructed deadline, one week of arrivals, and some length bias left at the late edge.

**The cost model is assumed.** The log records no interventions, so how many breaches an escalation prevents cannot be estimated from it.

**No benchmark win is claimed.** No published result on either log is compared against.

---

## 📚 Method references

- Teinemaa, Dumas, La Rosa & Maggi (2019). Outcome-Oriented Predictive Process Monitoring. *ACM TKDD* 13(2). https://doi.org/10.1145/3301300
- Weytjens & De Weerdt (2021). Creating Unbiased Public Benchmark Datasets with Data Leakage Prevention for Predictive Process Monitoring. https://arxiv.org/abs/2107.01905
- Kapoor & Narayanan (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9). https://doi.org/10.1016/j.patter.2023.100804
- Fahrenkrog-Petersen et al. (2022). Fire Now, Fire Later. *KAIS* 64, 559–587. https://doi.org/10.1007/s10115-021-01633-w

The full list is in [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md).

---

## 👤 Author

**Abinash Prasana Selvanathan**

*If this was useful, a ⭐ on the repo is welcome.*
