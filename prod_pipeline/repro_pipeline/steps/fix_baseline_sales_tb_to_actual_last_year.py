from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD_DIR = ROOT / "data" / "prod" / "global_panel_monthly"
PRED = PROD_DIR / "predictions_all_horizons.csv"
OOS = PROD_DIR / "predictions_all_horizons_oos_current_routed.csv"
PAIR_KEYS = ["ItemKey", "top_customer_key"]


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def build_ly_lookup() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        ROOT / "data" / "InvoicedOrders.csv",
        usecols=["ItemKey", "CustomerKey", "CalendarKey", "QTY", "SalesAmount", "Cost"],
        dtype=str,
        chunksize=500_000,
        low_memory=False,
    ):
        chunk["ItemKey"] = clean(chunk["ItemKey"])
        chunk["top_customer_key"] = clean(chunk["CustomerKey"])
        chunk["CalendarKey"] = pd.to_datetime(chunk["CalendarKey"], errors="coerce")
        chunk["QTY"] = pd.to_numeric(chunk["QTY"], errors="coerce").fillna(0.0)
        chunk["SalesAmount"] = pd.to_numeric(chunk["SalesAmount"], errors="coerce").fillna(0.0)
        chunk["Cost"] = pd.to_numeric(chunk["Cost"], errors="coerce").fillna(0.0)
        chunk = chunk[(chunk["ItemKey"] != "") & (chunk["top_customer_key"] != "") & chunk["CalendarKey"].notna()]
        if chunk.empty:
            continue
        chunk["baseline_ds"] = chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp()
        chunk["actual_last_year_tb"] = chunk["SalesAmount"] - chunk["Cost"]
        parts.append(
            chunk.groupby(PAIR_KEYS + ["baseline_ds"], as_index=False).agg(
                actual_last_year_qty=("QTY", "sum"),
                actual_last_year_sales=("SalesAmount", "sum"),
                actual_last_year_tb=("actual_last_year_tb", "sum"),
            )
        )
    if not parts:
        raise RuntimeError("No invoice rows found.")
    return pd.concat(parts, ignore_index=True).groupby(PAIR_KEYS + ["baseline_ds"], as_index=False).sum(numeric_only=True)


def rewrite_predictions(ly: pd.DataFrame) -> dict[str, object]:
    tmp = PRED.with_suffix(".baseline_sales_fix.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    stats = {"rows": 0, "qty_changed": 0, "sales_changed": 0, "tb_changed": 0, "sales_before": 0.0, "sales_after": 0.0}
    for chunk in pd.read_csv(PRED, chunksize=150_000, low_memory=False):
        stats["rows"] += len(chunk)
        before_qty = pd.to_numeric(chunk["pred_baseline_t12"], errors="coerce").fillna(0.0)
        before_sales = pd.to_numeric(chunk["baseline_sales_sek"], errors="coerce").fillna(0.0)
        before_tb = pd.to_numeric(chunk["baseline_tb_sek"], errors="coerce").fillna(0.0)
        stats["sales_before"] += float(before_sales.sum())

        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk["baseline_ds"] = chunk["target_ds"] - pd.DateOffset(months=12)
        chunk = chunk.merge(ly, on=PAIR_KEYS + ["baseline_ds"], how="left")
        qty = pd.to_numeric(chunk["actual_last_year_qty"], errors="coerce").fillna(0.0)
        sales = pd.to_numeric(chunk["actual_last_year_sales"], errors="coerce").fillna(0.0)
        tb = pd.to_numeric(chunk["actual_last_year_tb"], errors="coerce").fillna(0.0)

        stats["qty_changed"] += int((before_qty.sub(qty).abs() > 1e-9).sum())
        stats["sales_changed"] += int((before_sales.sub(sales).abs() > 1e-9).sum())
        stats["tb_changed"] += int((before_tb.sub(tb).abs() > 1e-9).sum())
        stats["sales_after"] += float(sales.sum())

        chunk["pred_baseline_t12"] = qty
        chunk["baseline_sales_sek"] = sales
        chunk["baseline_tb_sek"] = tb
        pred_qty = pd.to_numeric(chunk["pred_lgbm"], errors="coerce")
        pred_sales = pd.to_numeric(chunk["pred_sales_sek"], errors="coerce")
        pred_tb = pd.to_numeric(chunk["pred_tb_sek"], errors="coerce")
        chunk["qty_vs_baseline"] = pred_qty - qty
        chunk["qty_vs_baseline_pct"] = np.where(qty != 0, chunk["qty_vs_baseline"] / qty, np.nan)
        chunk["sales_vs_baseline_sek"] = pred_sales - sales
        chunk["tb_vs_baseline_sek"] = pred_tb - tb
        chunk = chunk.drop(columns=["baseline_ds", "actual_last_year_qty", "actual_last_year_sales", "actual_last_year_tb"])
        append_csv(chunk[cols], tmp)
    tmp.replace(PRED)
    return stats


def rewrite_oos_qty(ly: pd.DataFrame) -> dict[str, object]:
    tmp = OOS.with_suffix(".baseline_qty_fix.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    cols = pd.read_csv(OOS, nrows=0).columns.tolist()
    stats = {"rows": 0, "qty_changed": 0}
    qty_lookup = ly[PAIR_KEYS + ["baseline_ds", "actual_last_year_qty"]]
    for chunk in pd.read_csv(OOS, chunksize=150_000, low_memory=False):
        stats["rows"] += len(chunk)
        before = pd.to_numeric(chunk["pred_baseline_t12"], errors="coerce").fillna(0.0)
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk["baseline_ds"] = chunk["target_ds"] - pd.DateOffset(months=12)
        chunk = chunk.merge(qty_lookup, on=PAIR_KEYS + ["baseline_ds"], how="left")
        qty = pd.to_numeric(chunk["actual_last_year_qty"], errors="coerce").fillna(0.0)
        stats["qty_changed"] += int((before.sub(qty).abs() > 1e-9).sum())
        chunk["pred_baseline_t12"] = qty
        chunk = chunk.drop(columns=["baseline_ds", "actual_last_year_qty"])
        append_csv(chunk[cols], tmp)
    tmp.replace(OOS)
    return stats


def validate_customer(customer_key: str = "8000331212") -> dict[str, object]:
    rows = []
    for chunk in pd.read_csv(
        PRED,
        usecols=[
            "target_ds",
            "horizon_months",
            "top_customer_key",
            "is_future_target",
            "pred_baseline_t12",
            "baseline_sales_sek",
            "baseline_tb_sek",
        ],
        dtype={"top_customer_key": str},
        chunksize=250_000,
        low_memory=False,
    ):
        chunk = chunk[clean(chunk["top_customer_key"]).eq(customer_key)].copy()
        if chunk.empty:
            continue
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk = chunk[(chunk["target_ds"] >= pd.Timestamp("2026-01-01")) & (chunk["target_ds"] < pd.Timestamp("2027-01-01"))]
        if chunk.empty:
            continue
        for col in ["pred_baseline_t12", "baseline_sales_sek", "baseline_tb_sek"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)
        rows.append(
            chunk.groupby(["target_ds", "horizon_months", "is_future_target"], as_index=False).agg(
                rows=("top_customer_key", "size"),
                baseline_qty=("pred_baseline_t12", "sum"),
                baseline_sales=("baseline_sales_sek", "sum"),
                baseline_tb=("baseline_tb_sek", "sum"),
            )
        )
    out = pd.concat(rows, ignore_index=True).groupby(["target_ds", "horizon_months", "is_future_target"], as_index=False).sum(numeric_only=True)
    return {"customer_key": customer_key, "rows": out.to_dict("records")}


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_baseline_sales_tb_actual_ly_fix_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    pred_backup = archive / PRED.name
    oos_backup = archive / OOS.name
    shutil.copy2(PRED, pred_backup)
    shutil.copy2(OOS, oos_backup)

    ly = build_ly_lookup()
    result = {
        "definition": "Baseline quantity, sales, and TB are overwritten from actual invoice rows for same item/customer at target_ds minus 12 months. Missing LY becomes 0.",
        "backup_pred": str(pred_backup.relative_to(ROOT)),
        "backup_oos": str(oos_backup.relative_to(ROOT)),
        "ly_lookup_rows": int(len(ly)),
        "predictions_all_horizons": rewrite_predictions(ly),
        "oos_current_routed": rewrite_oos_qty(ly),
        "volvo_parts_suffix_701_check": validate_customer(),
    }
    manifest = archive / "manifest.json"
    manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()


