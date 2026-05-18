from __future__ import annotations

import subprocess
import sys

import pandas as pd

from config import PROD, PROD_OUTPUTS, ROOT, check_exists


def wmape(actual: pd.Series, pred: pd.Series) -> float:
    den = actual.abs().sum()
    return float((actual - pred).abs().sum() / den * 100.0) if den else float("nan")


def validate_oos() -> None:
    p = PROD / "predictions_all_horizons_oos_current_routed.csv"
    usecols = ["horizon_months", "target_ds", "y_target", "pred_baseline_t12", "pred_lgbm"]
    parts = []
    for chunk in pd.read_csv(p, usecols=usecols, chunksize=250_000, low_memory=False):
        for col in ["y_target", "pred_baseline_t12", "pred_lgbm"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if sorted(df["horizon_months"].dropna().unique().tolist()) != [1, 3, 6, 9]:
        raise RuntimeError("OOS horizons are not exactly [1, 3, 6, 9].")
    grouped = df.groupby(["target_ds", "horizon_months"], as_index=False).agg(
        actual=("y_target", "sum"),
        baseline=("pred_baseline_t12", "sum"),
        pred=("pred_lgbm", "sum"),
    )
    b = wmape(grouped["actual"], grouped["baseline"])
    m = wmape(grouped["actual"], grouped["pred"])
    if not m < b:
        raise RuntimeError(f"OOS model does not beat baseline: model={m:.3f}, baseline={b:.3f}")
    print(f"Smoke OK: OOS model beats baseline at target+horizon grain ({m:.3f}% vs {b:.3f}%).")


def main() -> None:
    check_exists(PROD_OUTPUTS)
    here = ROOT / "prod_pipeline" / "repro_pipeline"
    for entry in ["01_data_pipe.py", "retrain_all.py", "live_infer.py"]:
        subprocess.run([sys.executable, str(here / entry), "--smoke"], cwd=ROOT, check=True)
    validate_oos()


if __name__ == "__main__":
    main()
