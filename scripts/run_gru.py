"""The sequence model, compared with the tabular one on equal terms.

    python scripts/run_gru.py --log uci_servicenow --seeds 5

Same prepared rows, same number of seeds averaged, same measure, and a paired
bootstrap on the difference. Then a blend of the two. Its weights are chosen on
the rolling time splits used by `select_model.py`, never on test, and it is
reported whether or not it helps.

Needs PyTorch: pip install -e ".[sequence]"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise SystemExit('run_gru.py needs PyTorch: pip install -e ".[sequence]"') from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from riskradar.calibration import _logit, _sigmoid  # noqa: E402
from riskradar.evaluation import (  # noqa: E402
    earliness_curve,
    fast_auc,
    paired_auc_difference,
    prefix_weighted_auc,
)
from riskradar.models import Recipe  # noqa: E402
from riskradar.pipeline import DEFAULT_PATHS, prepare  # noqa: E402
from riskradar.splitting import rolling_origin_folds  # noqa: E402
from riskradar.torch_seq import PrefixGRU, PrefixTensors, spec_for  # noqa: E402
from scripts.run_experiment import with_times  # noqa: E402
from scripts.select_model import BOUNDARIES, MAX_LOSS  # noqa: E402

# Where the blend may change its weight: before and from this prefix length.
LATE_FROM = 3


def predict(model, tensors, fold, batch=1024) -> np.ndarray:
    model.eval()
    ids, ks = fold["case_id"].to_numpy(), fold["k"].to_numpy()
    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(model(tensors.batch(ids[s : s + batch], ks[s : s + batch]))).numpy()
            for s in range(0, len(ids), batch)
        ])


def run_seed(tensors, train, stop, seed, epochs, patience=10, batch=256, lr=1e-3):
    """Fit on `train`, stopping when AUC on `stop` stops improving."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = PrefixGRU(tensors)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = train["y"].to_numpy(dtype=np.float32)
    ids, ks = train["case_id"].to_numpy(), train["k"].to_numpy()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - y.sum()) / y.sum()]))
    y_stop = stop["y"].to_numpy(dtype=np.int8)

    best_auc, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            sl = order[s : s + batch]
            opt.zero_grad()
            loss_fn(model(tensors.batch(ids[sl], ks[sl])), torch.from_numpy(y[sl])).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        auc = fast_auc(y_stop, predict(model, tensors, stop))
        if auc > best_auc + 1e-5:
            best_auc, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def fit_predict(P, train, stop, target, seeds, epochs) -> tuple[np.ndarray, int]:
    """One column of predictions per seed."""
    tensors = PrefixTensors(P.events, spec_for(P.events), P.k_max, train["case_id"].unique())
    out = []
    for s in seeds:
        t0 = time.time()
        out.append(predict(run_seed(tensors, train, stop, s, epochs), tensors, target))
        print(f"      seed {s} ({time.time() - t0:.0f}s)", flush=True)
    n_params = sum(p.numel() for p in PrefixGRU(tensors).parameters())
    return np.column_stack(out), n_params


def blend(gru, tab, k, w_early: float, w_late: float) -> np.ndarray:
    """Weighted mean of log-odds; the weight on the GRU may differ by k."""
    w = np.where(np.asarray(k) < LATE_FROM, w_early, w_late)
    return _sigmoid(w * _logit(gru) + (1 - w) * _logit(tab))


def choose_blend(P, recipe, seeds, epochs) -> dict:
    """Pick blend weights on earlier time splits, under the same adoption rule."""
    pool = P.split.train.union(P.split.val)
    if P.split_mode == "temporal":
        pairs = rolling_origin_folds(P.case_index.loc[pool], BOUNDARIES)
    else:
        pairs = [(P.split.train, P.split.val)]
    take = lambda ix: P.prefix[P.prefix["case_id"].isin(set(ix))]  # noqa: E731

    scored = []
    for i, (tr, va) in enumerate(pairs, 1):
        print(f"    split {i}/{len(pairs)}")
        train, val = take(tr), take(va)
        held = pd.Index(tr).to_series().sample(frac=0.15, random_state=42).index
        fit = train[~train["case_id"].isin(set(held))]
        g, _ = fit_predict(P, fit, train[train["case_id"].isin(set(held))], val, seeds, epochs)
        # The tabular model gets the same rows the GRU learned from.
        t = recipe.score(recipe.fit(fit, seeds), val)
        scored.append((val["y"].to_numpy(), val["k"].to_numpy(), g.mean(axis=1), t))

    auc = lambda a, b: np.array(  # noqa: E731
        [prefix_weighted_auc(y, blend(g, t, k, a, b), k) for y, k, g, t in scored]
    )
    base, grid = auc(0, 0), np.arange(0, 1.01, 0.1).round(1)
    best = {"w_early": 0.0, "w_late": 0.0, "mean_gain": 0.0, "worst_change": 0.0}
    for a, b in product(grid, grid):
        gain = auc(a, b) - base
        if gain.mean() > best["mean_gain"] and gain.min() >= -MAX_LOSS:
            best = {"w_early": float(a), "w_late": float(b),
                    "mean_gain": float(gain.mean()), "worst_change": float(gain.min())}
    return {**best, "late_from": LATE_FROM, "tabular_by_split": base.tolist(),
            "gru_by_split": auc(1, 1).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="uci_servicenow", choices=sorted(DEFAULT_PATHS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)

    art = ROOT / "artifacts" / args.log
    recipe = Recipe.load(art / "selection" / "chosen.json")
    P = prepare(args.log, open_cases=recipe.open_cases)
    test = P.folds["test"]
    seeds = tuple(range(42, 42 + args.seeds))

    print("[1/3] choosing blend weights on earlier splits")
    chosen = choose_blend(P, recipe, seeds[:2], args.epochs)
    print(f"      {json.dumps(chosen)}")

    print("[2/3] fitting on train, scoring test")
    by_seed, n_params = fit_predict(P, P.folds["train"], P.folds["val"], test, seeds, args.epochs)
    tab = pd.read_csv(art / "agg" / "scored_test.csv")
    if not (tab["case_id"].to_numpy() == test["case_id"].to_numpy()).all() or not (
        tab["k"].to_numpy() == test["k"].to_numpy()
    ).all():
        raise SystemExit("agg/scored_test.csv is not on the same rows; re-run run_experiment.py")

    y, k = test["y"].to_numpy(), test["k"].to_numpy()
    df = tab.rename(columns={"p": "tabular"}).assign(gru=by_seed.mean(axis=1))
    df["blend"] = blend(df["gru"], df["tabular"], k, chosen["w_early"], chosen["w_late"])

    print("[3/3] comparing")
    fixed = df[df["_n_nonterm"] >= P.k_max]
    comparisons = []
    for cohort, d in (("variable", df), ("fixed", fixed)):
        for a in ("gru", "blend"):
            r = paired_auc_difference(d, a, "tabular")
            comparisons.append(r.assign(cohort=cohort, model=a))
    comp = pd.concat(comparisons, ignore_index=True)

    for name in ("gru", "blend"):
        out = art / name
        out.mkdir(parents=True, exist_ok=True)
        scored = with_times(test, df[name].to_numpy())
        scored.to_csv(out / "scored_test.csv", index=False)
        pd.concat([earliness_curve(scored, cohort=c, k_max=P.k_max) for c in ("variable", "fixed")],
                  ignore_index=True).to_csv(out / "per_k.csv", index=False)
    comp.to_csv(art / "gru" / "comparison.csv", index=False)

    per_seed = [prefix_weighted_auc(y, by_seed[:, i], k) for i in range(len(seeds))]
    summary = {
        "log": args.log, "model": "PrefixGRU", "n_parameters": int(n_params),
        "seeds": len(seeds),
        "measure": "prefix-weighted AUC, variable cohort",
        "test_auc_by_seed": per_seed,
        "test_auc_mean": float(np.mean(per_seed)),
        "test_auc_std": float(np.std(per_seed, ddof=1)),
        "test_auc_seed_average": prefix_weighted_auc(y, df["gru"], k),
        "tabular_auc": prefix_weighted_auc(y, df["tabular"], k),
        "blend_auc": prefix_weighted_auc(y, df["blend"], k),
        "blend_weights": chosen,
    }
    (art / "gru" / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k_: v for k_, v in summary.items() if k_ != "blend_weights"}, indent=2))
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
