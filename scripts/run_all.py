"""Run every experimental arm in order, then the figures and exports.

    python scripts/run_all.py                 # everything
    python scripts/run_all.py --skip-select   # keep the committed recipes
    python scripts/run_all.py --skip-gru      # without PyTorch

Steps name what they depend on. When one fails, whatever needs it is skipped
rather than run against results left over from an earlier version.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Step:
    name: str
    cmd: str
    needs: tuple[str, ...] = ()


# `--force` because this script owns every arm it writes. The guard in
# run_experiment.py is for one-off runs; here it would stop the pipeline whenever
# selection picked a new recipe.
def steps(select: bool = True, gru: bool = True) -> list[Step]:
    out = [Step("v1 baseline", "run_leaky_baseline.py")]
    for log, short in (("uci_servicenow", "uci"), ("bpi2013", "bpi")):
        def s(name, cmd, *needs):
            out.append(Step(f"{short} {name}", f"{cmd} --log {log}", tuple(f"{short} {n}" for n in needs)))

        chosen = ("select",) if select else ()
        if select:
            s("select", "select_model.py --tune 25")
        s("headline", "run_experiment.py --force", *chosen)
        s("original recipe", "run_experiment.py --force --recipe original")
        s("logreg", "run_experiment.py --force --learner logreg")
        s("index encoding", "run_experiment.py --force --encoding index")
        if short == "uci":
            s("random split", "run_experiment.py --force --split-mode random_case", *chosen)
        s("calibration", "run_calibration.py", "headline")
        s("conformal", "run_conformal.py", "headline")
        s("alarm", "run_alarm.py", "headline")
        s("recipe comparison", "compare_recipes.py", "headline", "original recipe")
        if gru:
            s("gru", "run_gru.py", "headline")
    out.append(Step("uci error analysis", "run_error_analysis.py", ("uci headline",)))
    out.append(Step("order ablation", "run_order_ablation.py"))
    everything = tuple(x.name for x in out)
    out.append(Step("figures", "make_figures.py", everything))
    out.append(Step("web data", "export_web_data.py", everything))
    if gru:
        out.append(Step("docs", "render_docs.py", (*everything, "web data")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-select", action="store_true")
    ap.add_argument("--skip-gru", action="store_true")
    args = ap.parse_args()

    plan = steps(select=not args.skip_select, gru=not args.skip_gru)
    bad: dict[str, str] = {}
    for i, step in enumerate(plan, 1):
        print(f"\n{'=' * 78}\n[{i}/{len(plan)}] {step.name}\n{'=' * 78}", flush=True)
        blocked = [n for n in step.needs if n in bad]
        if blocked:
            bad[step.name] = f"skipped, needs {', '.join(blocked)}"
            print(f"  {bad[step.name]}")
            continue
        t0 = time.time()
        script, *rest = step.cmd.split()
        code = subprocess.run([sys.executable, f"scripts/{script}", *rest], cwd=ROOT).returncode
        if code:
            bad[step.name] = f"failed (exit {code})"
        print(f"  {bad.get(step.name, 'done')} in {time.time() - t0:.0f}s", flush=True)

    if bad:
        print("\n".join(["", *(f"{n}: {why}" for n, why in bad.items())]))
        sys.exit(1)
    print("\nall steps complete")


if __name__ == "__main__":
    main()
