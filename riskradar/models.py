"""Learners, and the `Recipe` that fixes every choice behind the headline model.

Selection happens in `scripts/select_model.py`, on earlier time splits and never
on test. Version 1 picked its winner by test AUC, which makes the reported number
a best-of-N and no longer held out.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .encoding import aggregation_encode, build_preprocess_pipeline


def make_candidates(
    seed: int = 42,
    balanced: bool = True,
    pos_weight: float | None = None,
) -> list[tuple[str, object]]:
    """The candidate learners, all CPU-only and all available in this env.

    `balanced=False` drops every class-weighting term, which is the control
    arm for the imbalance question. AUC is invariant to a monotone rescaling
    of scores, so re-weighting is expected to move discrimination barely at
    all while moving calibration a lot -- and demonstrating that is the point
    of running the arm rather than assuming it.
    """
    cw = "balanced" if balanced else None
    cw_forest = "balanced_subsample" if balanced else None
    cands: list[tuple[str, object]] = [
        (
            "logreg",
            LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                random_state=seed,
                class_weight=cw_forest,
                n_jobs=-1,
            ),
        ),
    ]
    try:
        from xgboost import XGBClassifier

        cands.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    tree_method="hist",
                    # XGBoost has no `class_weight`; re-weighting goes here.
                    scale_pos_weight=(pos_weight if balanced and pos_weight else 1.0),
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
        )
    except ImportError:
        pass
    return cands


class SeedAverage(ClassifierMixin, BaseEstimator):
    """The same classifier fitted under several seeds, probabilities averaged.

    One XGBoost seed moves fixed-cohort AUC by about 0.004 at k=1 on this data,
    as much as several of the effects being measured. Averaging removes most of
    that and gives the tabular arm the same treatment the GRU already had.
    """

    def __init__(self, estimator, seeds=(42, 43, 44, 45, 46)):
        self.estimator = estimator
        self.seeds = seeds

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        self.estimators_ = [
            clone(self.estimator).set_params(random_state=s).fit(X, y, sample_weight=sample_weight)
            for s in self.seeds
        ]
        return self

    def predict_proba(self, X):
        return np.mean([e.predict_proba(X) for e in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MeanLogOdds(ClassifierMixin, BaseEstimator):
    """Several fitted models averaged on the log-odds scale, equal weights.

    Boosted trees fit this log better; logistic regression drifts less badly.
    Equal weights on purpose: with three selection splits there is not enough
    evidence to estimate better ones.
    """

    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.unique(y)
        self.estimators_ = [clone(e).fit(X, y, sample_weight=sample_weight) for e in self.estimators]
        return self

    def predict_proba(self, X):
        p = np.clip([e.predict_proba(X)[:, 1] for e in self.estimators_], 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)).mean(axis=0)
        p1 = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


@dataclass(frozen=True)
class Recipe:
    """Every choice that defines the headline model, in one place."""

    learner: str = "xgboost"  # or several joined by "+", averaged
    class_weight: bool = True
    case_weight: bool = False
    open_cases: bool = False
    arrivals: bool = True
    params: tuple = ()

    @classmethod
    def load(cls, path) -> "Recipe":
        d = json.loads(Path(path).read_text())["recipe"]
        return cls(**{**d, "params": tuple(sorted(d.get("params", {}).items()))})

    def as_dict(self) -> dict:
        return {**asdict(self), "params": dict(self.params)}

    def columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop the queue-load features this recipe does not use."""
        drop = [] if self.open_cases else ["num__open_cases"]
        if not self.arrivals:
            drop += ["num__arrivals_24h", "num__arrivals_7d"]
        return X.drop(columns=drop, errors="ignore")

    def weights(self, prefix: pd.DataFrame) -> np.ndarray | None:
        """One vote per incident instead of one per prefix.

        A prefix log repeats long cases, so an unweighted fit is biased towards
        them (Teinemaa et al. 2019, section 4.1). Long cases are also the ones
        that breach, so this moves the training base rate too.
        """
        if not self.case_weight:
            return None
        return 1.0 / prefix.groupby("case_id")["k"].transform("size").to_numpy()

    def classifier(self, y: pd.Series, w: np.ndarray | None, seeds=(42, 43, 44, 45, 46)):
        w = np.ones(len(y)) if w is None else w
        pos = float(w[np.asarray(y) == 1].sum())
        ratio = float(w[np.asarray(y) == 0].sum()) / pos if pos else 1.0
        pool = dict(make_candidates(balanced=self.class_weight, pos_weight=ratio))

        def one(name: str) -> SeedAverage:
            # `params` tunes the boosted trees; logistic regression is
            # deterministic, so averaging its seeds would only repeat it.
            params = dict(self.params) if name == "xgboost" else {}
            return SeedAverage(
                pool[name].set_params(**params), seeds[:1] if name == "logreg" else seeds
            )

        names = self.learner.split("+")
        return one(names[0]) if len(names) == 1 else MeanLogOdds([one(n) for n in names])

    def fit(self, prefix: pd.DataFrame, seeds=(42, 43, 44, 45, 46)) -> Pipeline:
        X, w = self.columns(aggregation_encode(prefix)), self.weights(prefix)
        pipe = Pipeline(
            [
                ("preprocess", build_preprocess_pipeline(X)),
                ("model", self.classifier(prefix["y"], w, seeds)),
            ]
        )
        return pipe.fit(X, prefix["y"], model__sample_weight=w)

    def score(self, pipe: Pipeline, prefix: pd.DataFrame) -> np.ndarray:
        return pipe.predict_proba(self.columns(aggregation_encode(prefix)))[:, 1]


def make_index_bucket_model(seed: int = 42) -> Pipeline:
    """The learner used for every index-encoded prefix-length bucket.

    Deliberately just L2 logistic regression, and deliberately not selected per
    bucket.  Index encoding multiplies categorical width by k while the bucket's
    training set shrinks with k -- UCI bucket 8 has roughly 1,500 training cases
    against several hundred one-hot columns.  Running a model search in that
    regime would mostly be selecting noise on the calibration fold, and the
    point of this arm is to compare encodings, not to find the best learner for
    each of eight separate small problems.
    """
    return Pipeline(
        [
            ("preprocess", None),  # filled per bucket, needs that bucket's columns
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=0.5,
                    random_state=seed,
                ),
            ),
        ]
    )


def train_prefix_length_buckets(
    X_by_k: dict[int, pd.DataFrame],
    y_by_k: dict[int, pd.Series],
    seed: int = 42,
    min_rows: int = 100,
    min_frequency: int = 50,
) -> dict[int, Pipeline]:
    """Fit one model per prefix length.

    Buckets with too few rows, or with only one class present, are skipped and
    simply absent from the returned mapping -- an unfitted bucket must produce
    no prediction rather than a fabricated one.
    """
    models: dict[int, Pipeline] = {}
    for k, X in X_by_k.items():
        y = y_by_k[k]
        if X is None or len(X) < min_rows or y.nunique() < 2:
            continue
        pipe = make_index_bucket_model(seed)
        pipe.set_params(
            preprocess=build_preprocess_pipeline(X, min_frequency=min_frequency)
        )
        pipe.fit(X, y)
        models[k] = pipe
    return models
