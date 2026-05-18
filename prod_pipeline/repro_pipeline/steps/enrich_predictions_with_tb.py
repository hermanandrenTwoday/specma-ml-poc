from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
OUT = ROOT / "prod_pipeline" / "output" / "tb_enrichment"

PRED_FILE = PROD / "predictions_all_horizons.csv"
ORDERS_FILE = ROOT / "data" / "InvoicedOrders.csv"

ECON_COLS = [
    "unit_price_sek",
    "unit_cost_sek",
    "unit_tb_sek",
    "unit_tb_margin_pct",
    "unit_economics_source",
    "unit_economics_months",
    "pred_sales_sek",
    "pred_cost_sek",
    "pred_tb_sek",
    "baseline_sales_sek",
    "baseline_cost_sek",
    "baseline_tb_sek",
    "qty_vs_baseline",
    "qty_vs_baseline_pct",
    "sales_vs_baseline_sek",
    "tb_vs_baseline_sek",
]

FINAL_PREDICTION_COLUMNS = [
    "horizon_months",
    "ItemKey",
    "ItemGroupCode",
    "top_customer_key",
    "top_customer_group_code",
    "top_customer_country_code",
    "ds",
    "target_ds",
    "y_target",
    "pred_baseline_t12",
    "pred_lgbm",
    "has_actual_target",
    "is_future_target",
    "unit_tb_sek",
    "unit_tb_margin_pct",
    "unit_economics_source",
    "unit_economics_months",
    "pred_sales_sek",
    "pred_tb_sek",
    "baseline_sales_sek",
    "baseline_tb_sek",
    "qty_vs_baseline",
    "qty_vs_baseline_pct",
    "sales_vs_baseline_sek",
    "tb_vs_baseline_sek",
]


def robust_clip(s: pd.Series, low: float = 0.01, high: float = 0.99) -> pd.Series:
    valid = s.replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return s
    lo = valid.quantile(low)
    hi = valid.quantile(high)
    return s.clip(lower=lo, upper=hi)


def weighted_economics(df: pd.DataFrame, keys: list[str], source: str) -> pd.DataFrame:
    g = (
        df.groupby(keys, dropna=False, observed=True)
        .agg(
            econ_qty=("QTY", "sum"),
            econ_sales=("sales_sek", "sum"),
            econ_cost=("cost_sek", "sum"),
            unit_economics_months=("month", "nunique"),
        )
        .reset_index()
    )
    g = g[(g["econ_qty"] > 0) & (g["econ_sales"] > 0) & (g["econ_cost"] > 0)].copy()
    g["unit_price_sek"] = g["econ_sales"] / g["econ_qty"]
    g["unit_cost_sek"] = g["econ_cost"] / g["econ_qty"]
    g["unit_tb_sek"] = g["unit_price_sek"] - g["unit_cost_sek"]
    g["unit_tb_margin_pct"] = np.where(g["unit_price_sek"] > 0, g["unit_tb_sek"] / g["unit_price_sek"] * 100.0, np.nan)
    g["unit_economics_source"] = source

    for col in ["unit_price_sek", "unit_cost_sek", "unit_tb_sek"]:
        g[col] = robust_clip(g[col])
    g["unit_tb_margin_pct"] = g["unit_tb_margin_pct"].clip(lower=-100.0, upper=100.0)
    return g[keys + ["unit_price_sek", "unit_cost_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source", "unit_economics_months"]]


def build_unit_economics(max_ds: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, int]]:
    cols = [
        "ItemKey",
        "CustomerKey",
        "CalendarKey",
        "QTY",
        "SalesAmount",
        "SalesAmountTCY",
        "Cost",
        "CostTCY",
        "CurrencyRate",
    ]
    orders = pd.read_csv(ORDERS_FILE, usecols=cols, low_memory=False)
    for col in ["QTY", "SalesAmount", "SalesAmountTCY", "Cost", "CostTCY", "CurrencyRate"]:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")
    orders["date"] = pd.to_datetime(orders["CalendarKey"], errors="coerce")
    start = max_ds - pd.DateOffset(months=12) + pd.DateOffset(days=1)
    orders = orders[(orders["date"] >= start) & (orders["date"] <= max_ds)].copy()
    orders["month"] = orders["date"].dt.to_period("M").dt.to_timestamp()

    orders["sales_sek"] = np.where(
        orders["SalesAmountTCY"].notna() & orders["CurrencyRate"].notna() & orders["CurrencyRate"].ne(0),
        orders["SalesAmountTCY"] * orders["CurrencyRate"],
        orders["SalesAmount"],
    )
    orders["cost_sek"] = np.where(
        orders["CostTCY"].notna() & orders["CurrencyRate"].notna() & orders["CurrencyRate"].ne(0),
        orders["CostTCY"] * orders["CurrencyRate"],
        orders["Cost"],
    )
    valid = orders[
        (orders["QTY"] > 0)
        & (orders["sales_sek"] > 0)
        & (orders["cost_sek"] > 0)
        & orders["ItemKey"].notna()
        & orders["CustomerKey"].notna()
    ].copy()

    pair = weighted_economics(valid, ["ItemKey", "CustomerKey"], "item_customer_last12")
    item = weighted_economics(valid, ["ItemKey"], "item_last12")
    item_group_source = valid.merge(
        pd.read_csv(ROOT / "data" / "Dim_Item.csv", usecols=["ItemKey", "ItemGroupCode"], dtype=str, low_memory=False)
        .drop_duplicates("ItemKey"),
        on="ItemKey",
        how="left",
    )
    item_group_source["ItemGroupCode"] = item_group_source["ItemGroupCode"].fillna("UNK")
    item_group = weighted_economics(item_group_source, ["ItemGroupCode"], "item_group_last12")
    global_econ = weighted_economics(valid.assign(_global_key="global"), ["_global_key"], "global_last12").drop(
        columns=["_global_key"]
    )

    counts = {
        "valid_rows": int(len(valid)),
        "pair_rows": int(len(pair)),
        "item_rows": int(len(item)),
        "item_group_rows": int(len(item_group)),
        "global_rows": int(len(global_econ)),
    }
    return (pair, item, item_group, global_econ), counts


def enrich_predictions(pred: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    max_ds = pd.to_datetime(pred["ds"], errors="coerce").max()
    (pair, item, item_group, global_econ), counts = build_unit_economics(max_ds)

    for col in ECON_COLS:
        if col in pred.columns:
            pred = pred.drop(columns=[col])

    out = pred.merge(
        pair,
        left_on=["ItemKey", "top_customer_key"],
        right_on=["ItemKey", "CustomerKey"],
        how="left",
    ).drop(columns=["CustomerKey"], errors="ignore")

    missing = out["unit_price_sek"].isna()
    if missing.any():
        fill = out.loc[missing, ["ItemKey"]].merge(item, on="ItemKey", how="left")
        for col in ["unit_price_sek", "unit_cost_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source", "unit_economics_months"]:
            out.loc[missing, col] = fill[col].to_numpy()

    missing = out["unit_price_sek"].isna()
    if missing.any():
        fill = out.loc[missing, ["ItemGroupCode"]].merge(item_group, on="ItemGroupCode", how="left")
        for col in ["unit_price_sek", "unit_cost_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source", "unit_economics_months"]:
            out.loc[missing, col] = fill[col].to_numpy()

    missing = out["unit_price_sek"].isna()
    if missing.any() and len(global_econ):
        for col in ["unit_price_sek", "unit_cost_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source", "unit_economics_months"]:
            out.loc[missing, col] = global_econ.iloc[0][col]

    pred_qty = pd.to_numeric(out["pred_lgbm"], errors="coerce")
    base_qty = pd.to_numeric(out["pred_baseline_t12"], errors="coerce")
    out["pred_sales_sek"] = pred_qty * out["unit_price_sek"]
    out["pred_cost_sek"] = pred_qty * out["unit_cost_sek"]
    out["pred_tb_sek"] = pred_qty * out["unit_tb_sek"]
    out["baseline_sales_sek"] = base_qty * out["unit_price_sek"]
    out["baseline_cost_sek"] = base_qty * out["unit_cost_sek"]
    out["baseline_tb_sek"] = base_qty * out["unit_tb_sek"]
    out["qty_vs_baseline"] = pred_qty - base_qty
    out["qty_vs_baseline_pct"] = np.where(base_qty.abs() > 1e-9, out["qty_vs_baseline"] / base_qty.abs() * 100.0, np.nan)
    out["sales_vs_baseline_sek"] = out["qty_vs_baseline"] * out["unit_price_sek"]
    out["tb_vs_baseline_sek"] = out["qty_vs_baseline"] * out["unit_tb_sek"]

    source_counts = out["unit_economics_source"].value_counts(dropna=False).to_dict()
    counts.update({f"pred_rows_{k}": int(v) for k, v in source_counts.items()})
    counts["prediction_rows"] = int(len(out))
    counts["prediction_rows_with_economics"] = int(out["unit_price_sek"].notna().sum())
    for col in FINAL_PREDICTION_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[FINAL_PREDICTION_COLUMNS].copy(), counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PRED_FILE, low_memory=False)
    enriched, counts = enrich_predictions(pred)
    float_cols = enriched.select_dtypes(include=["float64", "float32"]).columns
    enriched[float_cols] = enriched[float_cols].round(6)

    backup = ROOT / "archive" / f"prod_global_panel_monthly_before_tb_enrichment_{datetime.now():%Y%m%d_%H%M%S}"
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(PRED_FILE, backup / PRED_FILE.name)

    enriched.to_csv(OUT / PRED_FILE.name, index=False, float_format="%.2f")
    enriched.to_csv(PRED_FILE, index=False, float_format="%.2f")

    manifest = {
        "script": "prod_pipeline/prodscripts/enrich_predictions_with_tb.py",
        "backup_dir": str(backup.relative_to(ROOT)),
        "written_file": str(PRED_FILE.relative_to(ROOT)),
        "added_columns": ECON_COLS,
        "final_columns": FINAL_PREDICTION_COLUMNS,
        "counts": counts,
        "definition": "unit economics from InvoicedOrders last 12 months, excluding nonpositive qty/sales/cost, fallback item-customer -> item -> item group -> global",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


