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
HORIZONS = [1, 3, 6, 9]
PAIR_KEYS = ["ItemKey", "top_customer_key"]
KEY_COLS = ["horizon_months", "ItemKey", "top_customer_key", "target_ds"]


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def make_key(df: pd.DataFrame) -> pd.Series:
    h = pd.to_numeric(df["horizon_months"], errors="coerce").astype("Int64").astype(str)
    target = pd.to_datetime(df["target_ds"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    return h + "|" + clean(df["ItemKey"]) + "|" + clean(df["top_customer_key"]) + "|" + target


def actual_months() -> list[pd.Timestamp]:
    months: set[pd.Timestamp] = set()
    for chunk in pd.read_csv(PRED, usecols=["target_ds", "has_actual_target"], chunksize=250_000, low_memory=False):
        chunk = chunk[pd.to_numeric(chunk["has_actual_target"], errors="coerce").fillna(0).eq(1)].copy()
        if chunk.empty:
            continue
        months.update(pd.to_datetime(chunk["target_ds"], errors="coerce").dropna().dt.to_period("M").dt.to_timestamp().tolist())
    return sorted(months)


def existing_keys() -> set[str]:
    keys: set[str] = set()
    for chunk in pd.read_csv(PRED, usecols=KEY_COLS, dtype=str, chunksize=300_000, low_memory=False):
        keys.update(make_key(chunk).tolist())
    return keys


def invoice_monthly() -> pd.DataFrame:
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
        chunk = chunk[(chunk["ItemKey"] != "") & (chunk["top_customer_key"] != "") & chunk["CalendarKey"].notna()].copy()
        if chunk.empty:
            continue
        chunk["month"] = chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp()
        chunk["tb"] = chunk["SalesAmount"] - chunk["Cost"]
        parts.append(
            chunk.groupby(PAIR_KEYS + ["month"], as_index=False).agg(
                qty=("QTY", "sum"),
                sales=("SalesAmount", "sum"),
                tb=("tb", "sum"),
            )
        )
    if not parts:
        raise RuntimeError("No invoice rows found.")
    out = pd.concat(parts, ignore_index=True).groupby(PAIR_KEYS + ["month"], as_index=False).sum(numeric_only=True)
    return out[out["qty"].ne(0) | out["sales"].ne(0) | out["tb"].ne(0)].copy()


def dimension_maps() -> tuple[pd.DataFrame, pd.DataFrame]:
    dim_item = pd.read_csv(PROD_DIR / "dim_item_powerbi_slim.csv", usecols=["ItemKey", "ItemGroupCode"], dtype=str, low_memory=False)
    dim_item["ItemKey"] = clean(dim_item["ItemKey"])
    dim_item["ItemGroupCode"] = clean(dim_item["ItemGroupCode"]).replace("", "UNK")
    dim_item = dim_item.drop_duplicates("ItemKey")
    dim_customer = pd.read_csv(
        PROD_DIR / "Dim_Customer.csv",
        usecols=["CustomerKey", "CustomerGroupCode", "CustomerCountryCode"],
        dtype=str,
        low_memory=False,
    )
    dim_customer["top_customer_key"] = clean(dim_customer["CustomerKey"])
    dim_customer["top_customer_group_code"] = clean(dim_customer["CustomerGroupCode"])
    dim_customer["top_customer_country_code"] = clean(dim_customer["CustomerCountryCode"])
    dim_customer = dim_customer[["top_customer_key", "top_customer_group_code", "top_customer_country_code"]].drop_duplicates("top_customer_key")
    return dim_item, dim_customer


def build_append(prod_cols: list[str]) -> tuple[Path, dict[str, object]]:
    months = actual_months()
    inv = invoice_monthly()
    keys = existing_keys()
    dim_item, dim_customer = dimension_maps()
    out = ROOT / "prod_pipeline" / "output" / "experiments" / "historical_baseline_coverage_append.csv"
    if out.exists():
        out.unlink()

    by_month: dict[str, int] = {}
    rows_written = 0
    candidate_rows = 0
    for target_ds in months:
        ly_month = target_ds - pd.DateOffset(months=12)
        ly = inv[inv["month"].eq(ly_month)].copy()
        if ly.empty:
            continue
        ly = ly.merge(dim_item, on="ItemKey", how="left")
        ly = ly.merge(dim_customer, on="top_customer_key", how="left")
        ly["ItemGroupCode"] = ly["ItemGroupCode"].fillna("UNK")
        ly["top_customer_group_code"] = ly["top_customer_group_code"].fillna("Blank")
        ly["top_customer_country_code"] = ly["top_customer_country_code"].fillna("Blank")
        for h in HORIZONS:
            rows = ly.copy()
            rows["horizon_months"] = h
            rows["target_ds"] = target_ds
            rows["ds"] = target_ds - pd.DateOffset(months=h)
            candidate_rows += len(rows)
            keep = ~make_key(rows[KEY_COLS]).isin(keys)
            rows = rows.loc[keep].copy()
            if rows.empty:
                continue
            rows["y_target"] = 0.0
            rows["pred_lgbm"] = 0.0
            rows["pred_baseline_t12"] = rows["qty"]
            rows["has_actual_target"] = 1
            rows["is_future_target"] = 0
            rows["unit_tb_sek"] = np.where(rows["qty"] != 0, rows["tb"] / rows["qty"], np.nan)
            rows["unit_tb_margin_pct"] = np.where(rows["sales"] != 0, rows["tb"] / rows["sales"] * 100.0, np.nan)
            rows["unit_economics_source"] = "historical_baseline_invoice"
            rows["unit_economics_months"] = np.nan
            rows["pred_sales_sek"] = 0.0
            rows["pred_tb_sek"] = 0.0
            rows["baseline_sales_sek"] = rows["sales"]
            rows["baseline_tb_sek"] = rows["tb"]
            rows["qty_vs_baseline"] = -rows["qty"]
            rows["qty_vs_baseline_pct"] = -1.0
            rows["sales_vs_baseline_sek"] = -rows["sales"]
            rows["tb_vs_baseline_sek"] = -rows["tb"]
            base = pd.DataFrame(index=rows.index)
            for col in prod_cols:
                base[col] = rows[col] if col in rows.columns else np.nan
            append_csv(base[prod_cols], out)
            rows_written += len(base)
            by_month[target_ds.strftime("%Y-%m-%d")] = by_month.get(target_ds.strftime("%Y-%m-%d"), 0) + len(base)
    return out, {"actual_months": len(months), "candidate_rows": int(candidate_rows), "rows_written": int(rows_written), "rows_written_by_target_month": dict(sorted(by_month.items()))}


def deploy(append_path: Path) -> dict[str, object]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_historical_baseline_coverage_fix_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / PRED.name
    shutil.copy2(PRED, backup)
    tmp = PRED.with_suffix(".historical_baseline_coverage.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    prod_rows = 0
    append_rows = 0
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(PRED, chunksize=150_000, low_memory=False)):
            prod_rows += len(chunk)
            chunk.to_csv(f, index=False, header=(i == 0))
        if append_path.exists():
            for chunk in pd.read_csv(append_path, chunksize=150_000, low_memory=False):
                append_rows += len(chunk)
                chunk.to_csv(f, index=False, header=False)
    tmp.replace(PRED)
    return {"backup": str(backup.relative_to(ROOT)), "prod_rows_before": int(prod_rows), "append_rows": int(append_rows)}


def main() -> None:
    prod_cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    append_path, build = build_append(prod_cols)
    deploy_stats = deploy(append_path) if build["rows_written"] else {"backup": None, "prod_rows_before": None, "append_rows": 0}
    result = {
        "intent": "Add historical baseline-only rows so baseline for historical months equals full invoice actual from target_ds minus 12 months. y_target stays 0 for these rows.",
        "append_file": str(append_path.relative_to(ROOT)),
        "build": build,
        "deploy": deploy_stats,
    }
    manifest = append_path.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


