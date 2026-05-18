from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD_DIR = ROOT / "data" / "prod" / "global_panel_monthly"
PRED = PROD_DIR / "predictions_all_horizons.csv"
OOS = PROD_DIR / "predictions_all_horizons_oos_current_routed.csv"
KEY_COLS = ["horizon_months", "ItemKey", "top_customer_key", "target_ds"]


def latest_clean_core() -> Path:
    backups = sorted(
        (ROOT / "archive").glob("predictions_all_horizons_before_missing_core_append_*/predictions_all_horizons.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        raise RuntimeError("No clean core backup found.")
    return backups[0]


def key_series(df: pd.DataFrame) -> pd.Series:
    h = pd.to_numeric(df["horizon_months"], errors="coerce").astype("Int64").astype(str)
    item = df["ItemKey"].fillna("").astype(str).str.strip()
    cust = df["top_customer_key"].fillna("").astype(str).str.strip()
    target = pd.to_datetime(df["target_ds"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    return h + "|" + item + "|" + cust + "|" + target


def build_core_key_set(core_path: Path) -> set[str]:
    keys: set[str] = set()
    for chunk in pd.read_csv(core_path, usecols=KEY_COLS, dtype=str, chunksize=300_000, low_memory=False):
        keys.update(key_series(chunk).tolist())
    return keys


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def rewrite_predictions(core_keys: set[str]) -> dict[str, object]:
    tmp = PRED.with_suffix(".route_missing_core_baseline.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    stats = {"rows": 0, "missing_core_rows_routed": 0, "pred_qty_before": 0.0, "pred_qty_after": 0.0}
    for chunk in pd.read_csv(PRED, chunksize=150_000, low_memory=False):
        stats["rows"] += len(chunk)
        keys = key_series(chunk)
        missing_mask = ~keys.isin(core_keys)
        stats["missing_core_rows_routed"] += int(missing_mask.sum())
        pred_before = pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0)
        stats["pred_qty_before"] += float(pred_before.sum())
        if missing_mask.any():
            baseline_qty = pd.to_numeric(chunk.loc[missing_mask, "pred_baseline_t12"], errors="coerce").fillna(0.0)
            chunk.loc[missing_mask, "pred_lgbm"] = baseline_qty
            # For missing-core routed rows, make value forecast equal LY baseline too.
            for pred_col, base_col in [
                ("pred_sales_sek", "baseline_sales_sek"),
                ("pred_tb_sek", "baseline_tb_sek"),
            ]:
                if pred_col in chunk.columns and base_col in chunk.columns:
                    chunk.loc[missing_mask, pred_col] = pd.to_numeric(chunk.loc[missing_mask, base_col], errors="coerce").fillna(0.0)
            for col in ["qty_vs_baseline", "qty_vs_baseline_pct", "sales_vs_baseline_sek", "tb_vs_baseline_sek"]:
                if col in chunk.columns:
                    chunk.loc[missing_mask, col] = 0.0
        stats["pred_qty_after"] += float(pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0).sum())
        append_csv(chunk[cols], tmp)
    tmp.replace(PRED)
    return stats


def rewrite_oos() -> dict[str, object]:
    tmp = OOS.with_suffix(".route_missing_core_baseline.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    cols = pd.read_csv(OOS, nrows=0).columns.tolist()
    stats = {"rows": 0, "missing_core_rows_routed": 0, "pred_qty_before": 0.0, "pred_qty_after": 0.0}
    for chunk in pd.read_csv(OOS, chunksize=150_000, low_memory=False):
        stats["rows"] += len(chunk)
        missing_mask = chunk["strategy"].fillna("").astype(str).eq("missing_core_v2")
        stats["missing_core_rows_routed"] += int(missing_mask.sum())
        stats["pred_qty_before"] += float(pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0).sum())
        if missing_mask.any():
            chunk.loc[missing_mask, "pred_lgbm"] = pd.to_numeric(chunk.loc[missing_mask, "pred_baseline_t12"], errors="coerce").fillna(0.0)
            if "selected_model" in chunk.columns:
                chunk.loc[missing_mask, "selected_model"] = "missing_core_ly_baseline"
        stats["pred_qty_after"] += float(pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0).sum())
        append_csv(chunk[cols], tmp)
    tmp.replace(OOS)
    return stats


def dax_like_metrics() -> list[dict[str, object]]:
    parts = []
    for chunk in pd.read_csv(
        OOS,
        usecols=["strategy", "horizon_months", "target_ds", "top_customer_group_code", "y_target", "pred_baseline_t12", "pred_lgbm"],
        dtype={"top_customer_group_code": str},
        chunksize=250_000,
        low_memory=False,
    ):
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").astype("Int64")
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        for col in ["y_target", "pred_baseline_t12", "pred_lgbm"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)

    def wmape(g: pd.DataFrame, pred_col: str) -> float:
        agg = g.groupby("target_ds", as_index=False).agg(actual=("y_target", "sum"), pred=(pred_col, "sum"))
        denom = agg["actual"].abs().sum()
        return float((agg["actual"] - agg["pred"]).abs().sum() / denom * 100.0) if denom else float("nan")

    rows = []
    for scope, g0 in [
        ("all", df),
        ("group185", df[df["top_customer_group_code"].fillna("").astype(str).str.strip().eq("185")]),
        ("missing_core_v2", df[df["strategy"].eq("missing_core_v2")]),
        ("core", df[~df["strategy"].eq("missing_core_v2")]),
    ]:
        for h, g in g0.groupby("horizon_months"):
            rows.append(
                {
                    "scope": scope,
                    "horizon": int(h),
                    "baseline_wmape_pct": wmape(g, "pred_baseline_t12"),
                    "model_wmape_pct": wmape(g, "pred_lgbm"),
                }
            )
    return rows


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_route_missing_core_to_ly_baseline_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    pred_backup = archive / PRED.name
    oos_backup = archive / OOS.name
    shutil.copy2(PRED, pred_backup)
    shutil.copy2(OOS, oos_backup)
    core = latest_clean_core()
    core_keys = build_core_key_set(core)
    result = {
        "intent": "Route missing-core forecast rows to LY baseline. Core model rows are unchanged. No retraining.",
        "core_source": str(core.relative_to(ROOT)),
        "core_key_count": len(core_keys),
        "backup_pred": str(pred_backup.relative_to(ROOT)),
        "backup_oos": str(oos_backup.relative_to(ROOT)),
        "predictions_all_horizons": rewrite_predictions(core_keys),
        "oos_current_routed": rewrite_oos(),
        "dax_like_qty_metrics_after": dax_like_metrics(),
    }
    (archive / "manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


