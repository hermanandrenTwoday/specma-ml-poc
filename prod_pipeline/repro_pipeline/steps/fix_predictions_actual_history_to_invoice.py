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


def month_key(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.strftime("%Y-%m-%d").fillna("")


def make_key(df: pd.DataFrame) -> pd.Series:
    h = pd.to_numeric(df["horizon_months"], errors="coerce").astype("Int64").astype(str)
    return h + "|" + clean(df["ItemKey"]) + "|" + clean(df["top_customer_key"]) + "|" + month_key(df["target_ds"])


def max_existing_actual_month() -> pd.Timestamp:
    max_month: pd.Timestamp | None = None
    for chunk in pd.read_csv(PRED, usecols=["target_ds", "has_actual_target"], chunksize=250_000, low_memory=False):
        chunk = chunk[pd.to_numeric(chunk["has_actual_target"], errors="coerce").fillna(0).eq(1)].copy()
        if chunk.empty:
            continue
        m = pd.to_datetime(chunk["target_ds"], errors="coerce").max()
        if pd.notna(m) and (max_month is None or m > max_month):
            max_month = pd.Timestamp(m)
    if max_month is None:
        raise RuntimeError("No existing actual history rows found.")
    return max_month


def build_invoice_monthly(max_month: pd.Timestamp) -> pd.DataFrame:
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
        chunk = chunk[
            (chunk["ItemKey"] != "")
            & (chunk["top_customer_key"] != "")
            & chunk["CalendarKey"].notna()
            & (chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp() <= max_month)
        ].copy()
        if chunk.empty:
            continue
        chunk["target_ds"] = chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp()
        chunk["actual_tb"] = chunk["SalesAmount"] - chunk["Cost"]
        parts.append(
            chunk.groupby(PAIR_KEYS + ["target_ds"], as_index=False).agg(
                actual_qty=("QTY", "sum"),
                actual_sales=("SalesAmount", "sum"),
                actual_tb=("actual_tb", "sum"),
            )
        )
    if not parts:
        raise RuntimeError("No invoice rows found for actual history period.")
    actual = pd.concat(parts, ignore_index=True).groupby(PAIR_KEYS + ["target_ds"], as_index=False).sum(numeric_only=True)
    return actual[actual["actual_qty"].ne(0) | actual["actual_sales"].ne(0) | actual["actual_tb"].ne(0)].copy()


def build_ly_lookup(actual: pd.DataFrame) -> pd.DataFrame:
    ly = actual.rename(
        columns={
            "target_ds": "baseline_ds",
            "actual_qty": "pred_baseline_t12",
            "actual_sales": "baseline_sales_sek",
            "actual_tb": "baseline_tb_sek",
        }
    )
    return ly[PAIR_KEYS + ["baseline_ds", "pred_baseline_t12", "baseline_sales_sek", "baseline_tb_sek"]].copy()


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


def rewrite_existing(actual: pd.DataFrame, ly: pd.DataFrame) -> tuple[Path, dict[str, object], set[str]]:
    tmp = PRED.with_suffix(".actual_history_fix.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    existing_keys: set[str] = set()
    stats = {"rows": 0, "actual_rows": 0, "y_target_changed": 0, "y_before_sum": 0.0, "y_after_sum": 0.0}
    for chunk in pd.read_csv(PRED, chunksize=150_000, low_memory=False):
        stats["rows"] += len(chunk)
        existing_keys.update(make_key(chunk[KEY_COLS]).tolist())
        is_actual = pd.to_numeric(chunk["has_actual_target"], errors="coerce").fillna(0).eq(1)
        if is_actual.any():
            fixed = chunk.loc[is_actual].copy()
            before = pd.to_numeric(fixed["y_target"], errors="coerce").fillna(0.0)
            fixed["target_ds"] = pd.to_datetime(fixed["target_ds"], errors="coerce")
            fixed = fixed.merge(actual[PAIR_KEYS + ["target_ds", "actual_qty"]], on=PAIR_KEYS + ["target_ds"], how="left")
            after = pd.to_numeric(fixed["actual_qty"], errors="coerce").fillna(0.0)
            stats["actual_rows"] += len(fixed)
            stats["y_target_changed"] += int((before.sub(after).abs() > 1e-9).sum())
            stats["y_before_sum"] += float(before.sum())
            stats["y_after_sum"] += float(after.sum())
            chunk.loc[is_actual, "y_target"] = after.to_numpy()
            # Keep baseline columns aligned with actual LY after y rewrite.
            base = chunk.loc[is_actual].copy()
            base["target_ds"] = pd.to_datetime(base["target_ds"], errors="coerce")
            base["baseline_ds"] = base["target_ds"] - pd.DateOffset(months=12)
            base = base.merge(ly, on=PAIR_KEYS + ["baseline_ds"], how="left", suffixes=("", "_ly"))
            for col in ["pred_baseline_t12", "baseline_sales_sek", "baseline_tb_sek"]:
                if col in chunk.columns:
                    chunk.loc[is_actual, col] = pd.to_numeric(base[f"{col}_ly"], errors="coerce").fillna(0.0).to_numpy()
        append_csv(chunk[cols], tmp)
    return tmp, stats, existing_keys


def build_missing_actual_rows(
    actual: pd.DataFrame,
    ly: pd.DataFrame,
    existing_keys: set[str],
    prod_cols: list[str],
) -> tuple[Path, dict[str, object]]:
    dim_item, dim_customer = dimension_maps()
    out = ROOT / "prod_pipeline" / "output" / "experiments" / "actual_history_missing_rows_append.csv"
    if out.exists():
        out.unlink()

    rows_written = 0
    candidate_rows = 0
    by_month: dict[str, int] = {}
    actual = actual.merge(dim_item, on="ItemKey", how="left")
    actual = actual.merge(dim_customer, on="top_customer_key", how="left")
    actual["ItemGroupCode"] = actual["ItemGroupCode"].fillna("UNK")
    actual["top_customer_group_code"] = actual["top_customer_group_code"].fillna("Blank")
    actual["top_customer_country_code"] = actual["top_customer_country_code"].fillna("Blank")

    for h in HORIZONS:
        rows = actual.copy()
        rows["horizon_months"] = h
        candidate_rows += len(rows)
        keys = make_key(rows[KEY_COLS])
        rows = rows.loc[~keys.isin(existing_keys)].copy()
        if rows.empty:
            continue
        rows["ds"] = rows["target_ds"] - pd.DateOffset(months=h)
        rows["baseline_ds"] = rows["target_ds"] - pd.DateOffset(months=12)
        rows = rows.merge(ly, on=PAIR_KEYS + ["baseline_ds"], how="left")
        for col in ["pred_baseline_t12", "baseline_sales_sek", "baseline_tb_sek"]:
            rows[col] = pd.to_numeric(rows[col], errors="coerce").fillna(0.0)
        rows["y_target"] = rows["actual_qty"]
        rows["pred_lgbm"] = 0.0
        rows["has_actual_target"] = 1
        rows["is_future_target"] = 0
        rows["unit_tb_sek"] = np.where(rows["actual_qty"] != 0, rows["actual_tb"] / rows["actual_qty"], np.nan)
        rows["unit_tb_margin_pct"] = np.where(rows["actual_sales"] != 0, rows["actual_tb"] / rows["actual_sales"] * 100.0, np.nan)
        rows["unit_economics_source"] = "actual_history_invoice"
        rows["unit_economics_months"] = np.nan
        rows["pred_sales_sek"] = 0.0
        rows["pred_tb_sek"] = 0.0
        rows["qty_vs_baseline"] = -rows["pred_baseline_t12"]
        rows["qty_vs_baseline_pct"] = np.where(rows["pred_baseline_t12"] != 0, -1.0, np.nan)
        rows["sales_vs_baseline_sek"] = -rows["baseline_sales_sek"]
        rows["tb_vs_baseline_sek"] = -rows["baseline_tb_sek"]

        base = pd.DataFrame(index=rows.index)
        for col in prod_cols:
            base[col] = rows[col] if col in rows.columns else np.nan
        append_csv(base[prod_cols], out)
        rows_written += len(base)
        for m, c in rows["target_ds"].dt.strftime("%Y-%m-%d").value_counts().items():
            by_month[str(m)] = by_month.get(str(m), 0) + int(c)
    return out, {"candidate_rows": int(candidate_rows), "rows_written": int(rows_written), "rows_written_by_month": dict(sorted(by_month.items()))}


def deploy(rewritten: Path, append_path: Path) -> dict[str, object]:
    tmp = PRED.with_suffix(".actual_history_fixed_deploy.tmp.csv")
    if tmp.exists():
        tmp.unlink()
    rewrite_rows = 0
    append_rows = 0
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(rewritten, chunksize=150_000, low_memory=False)):
            rewrite_rows += len(chunk)
            chunk.to_csv(f, index=False, header=(i == 0))
        if append_path.exists():
            for chunk in pd.read_csv(append_path, chunksize=150_000, low_memory=False):
                append_rows += len(chunk)
                chunk.to_csv(f, index=False, header=False)
    tmp.replace(PRED)
    return {"rewritten_rows": int(rewrite_rows), "appended_actual_rows": int(append_rows)}


def validate_customer(customer_key: str = "0519-005") -> dict[str, object]:
    parts = []
    for chunk in pd.read_csv(
        PRED,
        usecols=["horizon_months", "ItemKey", "top_customer_key", "target_ds", "y_target", "pred_baseline_t12", "has_actual_target"],
        dtype={"ItemKey": str, "top_customer_key": str},
        chunksize=250_000,
        low_memory=False,
    ):
        chunk = chunk[clean(chunk["top_customer_key"]).eq(customer_key)].copy()
        if chunk.empty:
            continue
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        for col in ["y_target", "pred_baseline_t12"]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)
        chunk["has_actual_target"] = pd.to_numeric(chunk["has_actual_target"], errors="coerce").fillna(0).astype(int)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    actual = (
        df[df["has_actual_target"].eq(1)]
        .groupby(["target_ds", "horizon_months"], as_index=False)
        .agg(rows=("ItemKey", "size"), actual_qty=("y_target", "sum"), baseline_qty=("pred_baseline_t12", "sum"))
        .sort_values(["target_ds", "horizon_months"])
    )
    return {"customer_key": customer_key, "actual_rows": actual.to_dict("records")}


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_actual_history_invoice_fix_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / PRED.name
    shutil.copy2(PRED, backup)

    max_month = max_existing_actual_month()
    actual = build_invoice_monthly(max_month)
    ly = build_ly_lookup(actual)
    prod_cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    rewritten, rewrite_stats, existing_keys = rewrite_existing(actual, ly)
    missing_path, missing_stats = build_missing_actual_rows(actual, ly, existing_keys, prod_cols)
    deploy_stats = deploy(rewritten, missing_path)
    result = {
        "intent": "Make predictions_all_horizons actual history match raw invoice actuals for historical months. Existing y_target is overwritten; missing invoice item/customer/month rows are appended for each horizon.",
        "backup": str(backup.relative_to(ROOT)),
        "max_existing_actual_month": str(max_month.date()),
        "invoice_actual_rows": int(len(actual)),
        "rewrite_existing": rewrite_stats,
        "missing_actual_rows": missing_stats,
        "deploy": deploy_stats,
        "customer_check": validate_customer(),
    }
    manifest = archive / "manifest.json"
    manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()


