from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD_DIR = ROOT / "data" / "prod" / "global_panel_monthly"
PROD = PROD_DIR / "predictions_all_horizons.csv"
OOS = PROD_DIR / "predictions_all_horizons_oos_current_routed.csv"
EXP = ROOT / "prod_pipeline" / "output" / "experiments" / "missing_core_disk_h1_h9_v2_core_features"
FUTURE_APPEND = EXP / "missing_core_predictions_all_horizons_append.csv"
OOS_SCORED = EXP / "work" / "oos_predictions_scored.csv"
KEEP_HORIZONS = {1, 3, 6, 9}
PAIR_KEY_COLS = ["horizon_months", "ItemKey", "top_customer_key", "target_ds"]


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def latest_core_backup() -> Path:
    backups = sorted(
        (ROOT / "archive").glob("predictions_all_horizons_before_missing_core_append_*/predictions_all_horizons.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        raise RuntimeError("No clean core backup found.")
    return backups[0]


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def build_dimension_maps() -> tuple[pd.DataFrame, pd.DataFrame]:
    dim_item = pd.read_csv(PROD_DIR / "dim_item_powerbi_slim.csv", usecols=["ItemKey", "ItemGroupCode"], dtype=str, low_memory=False)
    dim_item["ItemKey"] = clean(dim_item["ItemKey"])
    dim_item["ItemGroupCode"] = clean(dim_item["ItemGroupCode"]).replace("", "UNK")
    dim_item = dim_item.drop_duplicates("ItemKey")

    dim_customer = pd.read_csv(
        ROOT / "data" / "Dim_Customer.csv",
        usecols=["CustomerKey", "CustomerCountryCode"],
        dtype=str,
        low_memory=False,
    )
    dim_customer["top_customer_key"] = clean(dim_customer["CustomerKey"])
    dim_customer["top_customer_country_code"] = clean(dim_customer["CustomerCountryCode"])
    dim_customer = dim_customer[["top_customer_key", "top_customer_country_code"]].drop_duplicates("top_customer_key")
    return dim_item, dim_customer


def finalize_econ(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    out = out[(out["qty_sum"] > 0) & (out["sales_sum"] > 0)]
    out["unit_sales_sek"] = out["sales_sum"] / out["qty_sum"]
    out["unit_tb_sek"] = out["tb_sum"] / out["qty_sum"]
    out["unit_tb_margin_pct"] = np.where(out["sales_sum"] != 0, out["tb_sum"] / out["sales_sum"] * 100.0, np.nan)
    out["unit_economics_source"] = source
    return out


def build_unit_economics(dim_item: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    item_parts: list[pd.DataFrame] = []
    group_parts: list[pd.DataFrame] = []
    global_sums = {"qty_sum": 0.0, "sales_sum": 0.0, "tb_sum": 0.0}

    usecols = ["ItemKey", "CalendarKey", "SalesAmount", "QTY", "Cost"]
    for chunk in pd.read_csv(ROOT / "data" / "InvoicedOrders.csv", usecols=usecols, dtype=str, chunksize=400_000, low_memory=False):
        chunk["ItemKey"] = clean(chunk["ItemKey"])
        chunk["CalendarKey"] = pd.to_datetime(chunk["CalendarKey"], errors="coerce")
        chunk["QTY"] = pd.to_numeric(chunk["QTY"], errors="coerce")
        chunk["SalesAmount"] = pd.to_numeric(chunk["SalesAmount"], errors="coerce")
        chunk["Cost"] = pd.to_numeric(chunk["Cost"], errors="coerce").fillna(0.0)
        chunk = chunk[
            (chunk["ItemKey"] != "")
            & chunk["CalendarKey"].notna()
            & (chunk["CalendarKey"] <= pd.Timestamp("2026-03-31"))
            & chunk["QTY"].notna()
            & (chunk["QTY"] > 0)
            & chunk["SalesAmount"].notna()
            & (chunk["SalesAmount"] > 0)
        ].copy()
        if chunk.empty:
            continue
        chunk["tb"] = chunk["SalesAmount"] - chunk["Cost"]
        global_sums["qty_sum"] += float(chunk["QTY"].sum())
        global_sums["sales_sum"] += float(chunk["SalesAmount"].sum())
        global_sums["tb_sum"] += float(chunk["tb"].sum())

        item_parts.append(
            chunk.groupby("ItemKey", as_index=False).agg(qty_sum=("QTY", "sum"), sales_sum=("SalesAmount", "sum"), tb_sum=("tb", "sum"))
        )
        chunk = chunk.merge(dim_item, on="ItemKey", how="left")
        chunk["ItemGroupCode"] = chunk["ItemGroupCode"].fillna("UNK")
        group_parts.append(
            chunk.groupby("ItemGroupCode", as_index=False).agg(qty_sum=("QTY", "sum"), sales_sum=("SalesAmount", "sum"), tb_sum=("tb", "sum"))
        )

    if not item_parts or not group_parts:
        raise RuntimeError("Could not build unit economics from invoices.")

    item = pd.concat(item_parts, ignore_index=True).groupby("ItemKey", as_index=False).sum(numeric_only=True)
    group = pd.concat(group_parts, ignore_index=True).groupby("ItemGroupCode", as_index=False).sum(numeric_only=True)
    item = finalize_econ(item, "missing_core_invoice_item")
    group = finalize_econ(group, "missing_core_invoice_item_group")
    global_econ = {
        "unit_sales_sek": global_sums["sales_sum"] / global_sums["qty_sum"],
        "unit_tb_sek": global_sums["tb_sum"] / global_sums["qty_sum"],
        "unit_tb_margin_pct": global_sums["tb_sum"] / global_sums["sales_sum"] * 100.0,
    }
    return item, group, global_econ


def add_economics(rows: pd.DataFrame, item_econ: pd.DataFrame, group_econ: pd.DataFrame, global_econ: dict[str, float]) -> pd.DataFrame:
    out = rows.copy()
    econ_cols = [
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
    out = out.drop(columns=[c for c in econ_cols if c in out.columns])
    out = out.merge(
        item_econ[["ItemKey", "unit_sales_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source"]],
        on="ItemKey",
        how="left",
    )
    out = out.merge(
        group_econ[["ItemGroupCode", "unit_sales_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source"]],
        on="ItemGroupCode",
        how="left",
        suffixes=("", "_group"),
    )
    for col in ["unit_sales_sek", "unit_tb_sek", "unit_tb_margin_pct", "unit_economics_source"]:
        out[col] = out[col].fillna(out[f"{col}_group"])
        out = out.drop(columns=[f"{col}_group"])

    out["unit_sales_sek"] = pd.to_numeric(out["unit_sales_sek"], errors="coerce").fillna(global_econ["unit_sales_sek"])
    out["unit_tb_sek"] = pd.to_numeric(out["unit_tb_sek"], errors="coerce").fillna(global_econ["unit_tb_sek"])
    out["unit_tb_margin_pct"] = pd.to_numeric(out["unit_tb_margin_pct"], errors="coerce").fillna(global_econ["unit_tb_margin_pct"])
    out["unit_economics_source"] = out["unit_economics_source"].fillna("missing_core_invoice_global")
    out["unit_economics_months"] = np.nan

    for col in ["pred_lgbm", "pred_baseline_t12"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["pred_sales_sek"] = out["pred_lgbm"].fillna(0.0) * out["unit_sales_sek"]
    out["pred_tb_sek"] = out["pred_lgbm"].fillna(0.0) * out["unit_tb_sek"]
    out["baseline_sales_sek"] = out["pred_baseline_t12"] * out["unit_sales_sek"]
    out["baseline_tb_sek"] = out["pred_baseline_t12"] * out["unit_tb_sek"]
    out["qty_vs_baseline"] = out["pred_lgbm"] - out["pred_baseline_t12"]
    out["qty_vs_baseline_pct"] = np.where(out["pred_baseline_t12"] != 0, out["qty_vs_baseline"] / out["pred_baseline_t12"], np.nan)
    out["sales_vs_baseline_sek"] = out["pred_sales_sek"] - out["baseline_sales_sek"]
    out["tb_vs_baseline_sek"] = out["pred_tb_sek"] - out["baseline_tb_sek"]
    out = out.drop(columns=["unit_sales_sek"])
    return out


def future_rows(prod_cols: list[str], item_econ: pd.DataFrame, group_econ: pd.DataFrame, global_econ: dict[str, float]) -> Path:
    out_path = EXP / "missing_core_future_append_h1369_enriched.csv"
    if out_path.exists():
        out_path.unlink()
    for chunk in pd.read_csv(FUTURE_APPEND, chunksize=120_000, low_memory=False):
        h = pd.to_numeric(chunk["horizon_months"], errors="coerce")
        chunk = chunk[h.isin(KEEP_HORIZONS)].copy()
        if chunk.empty:
            continue
        chunk = add_economics(chunk, item_econ, group_econ, global_econ)
        append_csv(chunk[prod_cols], out_path)
    return out_path


def historical_rows(prod_cols: list[str], dim_customer: pd.DataFrame, item_econ: pd.DataFrame, group_econ: pd.DataFrame, global_econ: dict[str, float]) -> Path:
    out_path = EXP / "missing_core_historical_predictions_h1369_enriched.csv"
    if out_path.exists():
        out_path.unlink()
    usecols = [
        "ItemKey",
        "top_customer_key",
        "ItemGroupCode",
        "top_customer_group_code",
        "origin_ds",
        "horizon_months",
        "target_ds",
        "y_target",
        "baseline_final",
        "pred_lgbm",
    ]
    for chunk in pd.read_csv(OOS_SCORED, usecols=usecols, chunksize=120_000, low_memory=False):
        h = pd.to_numeric(chunk["horizon_months"], errors="coerce")
        chunk = chunk[h.isin(KEEP_HORIZONS)].copy()
        if chunk.empty:
            continue
        chunk = chunk.rename(columns={"origin_ds": "ds", "baseline_final": "pred_baseline_t12"})
        chunk = chunk.merge(dim_customer, on="top_customer_key", how="left")
        chunk["has_actual_target"] = 1
        chunk["is_future_target"] = 0
        chunk = add_economics(chunk, item_econ, group_econ, global_econ)
        base = pd.DataFrame(index=chunk.index)
        for col in prod_cols:
            base[col] = chunk[col] if col in chunk.columns else np.nan
        append_csv(base[prod_cols], out_path)
    return out_path


def oos_rows(oos_cols: list[str]) -> Path:
    out_path = EXP / "missing_core_oos_current_routed_h1369.csv"
    if out_path.exists():
        out_path.unlink()
    usecols = [
        "ItemKey",
        "top_customer_key",
        "ItemGroupCode",
        "top_customer_group_code",
        "horizon_months",
        "target_ds",
        "y_target",
        "baseline_final",
        "pred_lgbm",
    ]
    for chunk in pd.read_csv(OOS_SCORED, usecols=usecols, chunksize=120_000, low_memory=False):
        h = pd.to_numeric(chunk["horizon_months"], errors="coerce")
        chunk = chunk[h.isin(KEEP_HORIZONS)].copy()
        if chunk.empty:
            continue
        chunk = chunk.rename(columns={"baseline_final": "pred_baseline_t12"})
        chunk["strategy"] = "missing_core_v2"
        chunk["selected_model"] = "missing_core_v2_core_features"
        chunk["selected_pred_col"] = "pred_lgbm"
        chunk["segment_item"] = "missing_core"
        chunk["segment_pair"] = "missing_core"
        chunk["segment_item_customer"] = "missing_core"
        base = pd.DataFrame(index=chunk.index)
        for col in oos_cols:
            base[col] = chunk[col] if col in chunk.columns else np.nan
        append_csv(base[oos_cols], out_path)
    return out_path


def deploy(core: Path, hist: Path, future: Path, oos_missing: Path) -> dict[str, object]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = ROOT / "archive" / f"before_missing_core_historical_enriched_{stamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    prod_backup = archive_dir / PROD.name
    oos_backup = archive_dir / OOS.name
    shutil.copy2(PROD, prod_backup)
    shutil.copy2(OOS, oos_backup)

    prod_tmp = PROD.with_name("predictions_all_horizons.enriched_missing_core.tmp.csv")
    oos_tmp = OOS.with_name("predictions_all_horizons_oos_current_routed.enriched_missing_core.tmp.csv")

    prod_rows = {"core": 0, "historical_missing": 0, "future_missing": 0}
    with prod_tmp.open("w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(core, chunksize=150_000, low_memory=False)):
            h = pd.to_numeric(chunk["horizon_months"], errors="coerce")
            chunk = chunk[h.isin(KEEP_HORIZONS)].copy()
            prod_rows["core"] += len(chunk)
            chunk.to_csv(f, index=False, header=(i == 0))
        for path, key in [(hist, "historical_missing"), (future, "future_missing")]:
            for chunk in pd.read_csv(path, chunksize=150_000, low_memory=False):
                prod_rows[key] += len(chunk)
                chunk.to_csv(f, index=False, header=False)
    prod_tmp.replace(PROD)

    oos_rows_count = {"core_oos": 0, "missing_oos": 0}
    with oos_tmp.open("w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(OOS, chunksize=150_000, low_memory=False)):
            h = pd.to_numeric(chunk["horizon_months"], errors="coerce")
            chunk = chunk[h.isin(KEEP_HORIZONS)].copy()
            oos_rows_count["core_oos"] += len(chunk)
            chunk.to_csv(f, index=False, header=(i == 0))
        for chunk in pd.read_csv(oos_missing, chunksize=150_000, low_memory=False):
            oos_rows_count["missing_oos"] += len(chunk)
            chunk.to_csv(f, index=False, header=False)
    oos_tmp.replace(OOS)

    return {
        "prod_backup": str(prod_backup.relative_to(ROOT)),
        "oos_backup": str(oos_backup.relative_to(ROOT)),
        "prod_rows_written": prod_rows,
        "oos_rows_written": oos_rows_count,
    }


def validate() -> dict[str, object]:
    out: dict[str, object] = {}
    for name, path in [("prod", PROD), ("oos", OOS)]:
        rows = 0
        h_counts: dict[int, int] = {}
        dup = 0
        seen: set[tuple[str, str, str, str]] = set()
        key_cols = PAIR_KEY_COLS
        usecols = ["horizon_months"] + ([c for c in key_cols if c != "horizon_months"] if name == "prod" else [])
        for chunk in pd.read_csv(path, usecols=list(dict.fromkeys(usecols)), dtype=str, chunksize=200_000, low_memory=False):
            rows += len(chunk)
            for h, c in chunk["horizon_months"].value_counts().items():
                h_counts[int(float(h))] = h_counts.get(int(float(h)), 0) + int(c)
            if name == "prod":
                key_chunk = chunk[key_cols].fillna("").astype(str)
                for key in map(tuple, key_chunk.to_numpy()):
                    if key in seen:
                        dup += 1
                    else:
                        seen.add(key)
        out[name] = {"rows": rows, "rows_by_horizon": dict(sorted(h_counts.items())), "duplicate_keys": dup if name == "prod" else None}
    return out


def main() -> None:
    core = latest_core_backup()
    prod_cols = pd.read_csv(core, nrows=0).columns.tolist()
    oos_cols = pd.read_csv(OOS, nrows=0).columns.tolist()
    dim_item, dim_customer = build_dimension_maps()
    item_econ, group_econ, global_econ = build_unit_economics(dim_item)

    future = future_rows(prod_cols, item_econ, group_econ, global_econ)
    hist = historical_rows(prod_cols, dim_customer, item_econ, group_econ, global_econ)
    missing_oos = oos_rows(oos_cols)
    result = {
        "core_source": str(core.relative_to(ROOT)),
        "future_enriched_file": str(future.relative_to(ROOT)),
        "historical_enriched_file": str(hist.relative_to(ROOT)),
        "oos_missing_file": str(missing_oos.relative_to(ROOT)),
        "global_unit_economics": global_econ,
        **deploy(core, hist, future, missing_oos),
        "validation": validate(),
    }
    out = EXP / "deploy_missing_core_historical_enriched_h1369_manifest.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


