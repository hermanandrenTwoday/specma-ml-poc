from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
OOS = PROD / "predictions_all_horizons_oos_current_routed.csv"
EXP = ROOT / "prod_pipeline" / "output" / "experiments" / "non_core_selective_routing"
ORIGINAL_NON_CORE = (
    ROOT
    / "prod_pipeline"
    / "output"
    / "experiments"
    / "missing_core_disk_h1_h9_v2_core_features"
    / "missing_core_oos_current_routed_h1369.csv"
)
ROUTES = EXP / "route_segments_customer_group_horizon.csv"

KEYS = ["horizon_months", "ItemKey", "top_customer_key", "target_ds"]
ROUTE_KEYS = ["top_customer_group_code", "horizon_months"]
CHUNKSIZE = 200_000


def load_original_predictions() -> pd.DataFrame:
    usecols = KEYS + ["pred_lgbm"]
    parts = []
    for chunk in pd.read_csv(ORIGINAL_NON_CORE, usecols=usecols, chunksize=CHUNKSIZE, low_memory=False):
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").fillna(-1).astype(int)
        for col in ["ItemKey", "top_customer_key", "target_ds"]:
            chunk[col] = chunk[col].fillna("").astype(str)
        chunk["pred_lgbm"] = pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0).clip(lower=0.0)
        parts.append(chunk.rename(columns={"pred_lgbm": "pred_missing_core_ml"}))
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(KEYS, keep="last")
    return out


def load_routes() -> pd.DataFrame:
    routes = pd.read_csv(ROUTES, usecols=ROUTE_KEYS + ["use_ml"], dtype={"top_customer_group_code": str})
    routes["horizon_months"] = pd.to_numeric(routes["horizon_months"], errors="coerce").fillna(-1).astype(int)
    routes["use_ml"] = routes["use_ml"].astype(str).str.lower().isin(["true", "1", "yes"])
    # Short horizons were worse at total level; keep them on corrected LY baseline.
    routes["use_ml"] = routes["use_ml"] & routes["horizon_months"].isin([6, 9])
    return routes


def wmape(actual: pd.Series, pred: pd.Series) -> float:
    den = actual.abs().sum()
    if den <= 0:
        return np.nan
    return float((actual - pred).abs().sum() / den * 100.0)


def collect_metrics(path: Path) -> pd.DataFrame:
    rows = []
    usecols = [
        "strategy",
        "horizon_months",
        "top_customer_group_code",
        "target_ds",
        "y_target",
        "pred_baseline_t12",
        "pred_lgbm",
    ]
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE, low_memory=False):
        chunk = chunk[chunk["strategy"].eq("missing_core_v2")].copy()
        if chunk.empty:
            continue
        for col in ["y_target", "pred_baseline_t12", "pred_lgbm"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    for grain in [["target_ds", "horizon_months"], ["top_customer_group_code", "target_ds", "horizon_months"]]:
        g = df.groupby(grain, dropna=False, as_index=False).agg(
            actual=("y_target", "sum"),
            baseline=("pred_baseline_t12", "sum"),
            pred=("pred_lgbm", "sum"),
        )
        base_abs = (g["actual"] - g["baseline"]).abs().sum()
        pred_abs = (g["actual"] - g["pred"]).abs().sum()
        rows.append(
            {
                "scope": "missing_core_v2",
                "grain": "+".join(grain),
                "groups": int(len(g)),
                "actual_sum": float(g["actual"].sum()),
                "baseline_sum": float(g["baseline"].sum()),
                "pred_sum": float(g["pred"].sum()),
                "baseline_wmape_pct": wmape(g["actual"], g["baseline"]),
                "model_wmape_pct": wmape(g["actual"], g["pred"]),
                "rel_improve_vs_baseline_pct": float((base_abs - pred_abs) / base_abs * 100.0) if base_abs else np.nan,
            }
        )
    for h, hdf in df.groupby("horizon_months"):
        g = hdf.groupby(["target_ds"], dropna=False, as_index=False).agg(
            actual=("y_target", "sum"),
            baseline=("pred_baseline_t12", "sum"),
            pred=("pred_lgbm", "sum"),
        )
        base_abs = (g["actual"] - g["baseline"]).abs().sum()
        pred_abs = (g["actual"] - g["pred"]).abs().sum()
        rows.append(
            {
                "scope": "missing_core_v2",
                "grain": "target_ds",
                "horizon_months": int(h),
                "groups": int(len(g)),
                "actual_sum": float(g["actual"].sum()),
                "baseline_sum": float(g["baseline"].sum()),
                "pred_sum": float(g["pred"].sum()),
                "baseline_wmape_pct": wmape(g["actual"], g["baseline"]),
                "model_wmape_pct": wmape(g["actual"], g["pred"]),
                "rel_improve_vs_baseline_pct": float((base_abs - pred_abs) / base_abs * 100.0) if base_abs else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    if not OOS.exists():
        raise FileNotFoundError(OOS)
    if not ORIGINAL_NON_CORE.exists():
        raise FileNotFoundError(ORIGINAL_NON_CORE)
    if not ROUTES.exists():
        raise FileNotFoundError(ROUTES)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_non_core_selective_oos_routing_{stamp}"
    archive.mkdir(parents=True, exist_ok=False)
    shutil.copy2(OOS, archive / OOS.name)

    original = load_original_predictions()
    routes = load_routes()

    tmp = OOS.with_suffix(".non_core_selective.tmp.csv")
    if tmp.exists():
        tmp.unlink()

    changed_rows = 0
    ml_rows = 0
    ly_rows = 0
    total_rows = 0

    for chunk in pd.read_csv(OOS, chunksize=CHUNKSIZE, low_memory=False):
        total_rows += len(chunk)
        mask = chunk["strategy"].eq("missing_core_v2")
        if mask.any():
            left = chunk.loc[mask].copy()
            left["horizon_months"] = pd.to_numeric(left["horizon_months"], errors="coerce").fillna(-1).astype(int)
            for col in ["ItemKey", "top_customer_key", "target_ds"]:
                left[col] = left[col].fillna("").astype(str)
            left["pred_baseline_t12"] = pd.to_numeric(left["pred_baseline_t12"], errors="coerce").fillna(0.0).clip(lower=0.0)
            left["top_customer_group_code"] = left["top_customer_group_code"].fillna("UNK").astype(str)
            left = left.merge(original, on=KEYS, how="left")
            left = left.merge(routes, on=ROUTE_KEYS, how="left")
            left["use_ml"] = left["use_ml"].fillna(False).astype(bool)
            left["pred_missing_core_ml"] = left["pred_missing_core_ml"].fillna(left["pred_baseline_t12"]).clip(lower=0.0)
            new_pred = np.where(left["use_ml"], left["pred_missing_core_ml"], left["pred_baseline_t12"])
            changed_rows += int((pd.to_numeric(chunk.loc[mask, "pred_lgbm"], errors="coerce").fillna(-1).to_numpy() != new_pred).sum())
            ml_rows += int(left["use_ml"].sum())
            ly_rows += int((~left["use_ml"]).sum())
            row_idx = chunk.index[mask]
            ml_idx = row_idx[left["use_ml"].to_numpy()]
            ly_idx = row_idx[(~left["use_ml"]).to_numpy()]
            chunk.loc[row_idx, "pred_lgbm"] = new_pred
            chunk.loc[ml_idx, "selected_model"] = "missing_core_selective_ml"
            chunk.loc[ml_idx, "selected_pred_col"] = "pred_missing_core_ml"
            chunk.loc[ly_idx, "selected_model"] = "missing_core_ly_baseline"
            chunk.loc[ly_idx, "selected_pred_col"] = "pred_baseline_t12"
        chunk.to_csv(tmp, index=False, mode="a", header=not tmp.exists())

    shutil.move(str(tmp), str(OOS))
    metrics = collect_metrics(OOS)
    metrics_path = EXP / "deployed_non_core_selective_oos_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    manifest = {
        "script": "prod_pipeline/prodscripts/deploy_non_core_selective_oos_routing.py",
        "updated_file": str(OOS.relative_to(ROOT)),
        "backup_dir": str(archive.relative_to(ROOT)),
        "original_non_core_source": str(ORIGINAL_NON_CORE.relative_to(ROOT)),
        "route_source": str(ROUTES.relative_to(ROOT)),
        "total_rows": int(total_rows),
        "changed_missing_core_rows": int(changed_rows),
        "missing_core_ml_rows": int(ml_rows),
        "missing_core_ly_rows": int(ly_rows),
        "metrics": str(metrics_path.relative_to(ROOT)),
    }
    manifest_path = EXP / "deploy_non_core_selective_oos_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


