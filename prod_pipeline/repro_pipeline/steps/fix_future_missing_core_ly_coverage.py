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
KEEP_HORIZONS = {1, 3, 6, 9}
PAIR_KEYS = ["ItemKey", "top_customer_key"]


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def append_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def latest_clean_core() -> Path:
    backups = sorted(
        (ROOT / "archive").glob("predictions_all_horizons_before_missing_core_append_*/predictions_all_horizons.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        raise RuntimeError("No clean core backup found.")
    return backups[0]


def core_future_combos(core: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(core, usecols=["horizon_months", "ds", "target_ds", "is_future_target"], chunksize=250_000, low_memory=False):
        chunk = chunk[pd.to_numeric(chunk["is_future_target"], errors="coerce").fillna(0).eq(1)].copy()
        if chunk.empty:
            continue
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").astype("Int64")
        chunk["ds"] = pd.to_datetime(chunk["ds"], errors="coerce")
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk = chunk[chunk["horizon_months"].isin(KEEP_HORIZONS) & chunk["ds"].notna() & chunk["target_ds"].notna()]
        parts.append(chunk[["horizon_months", "ds", "target_ds"]].drop_duplicates())
    return pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(["target_ds", "horizon_months"]).reset_index(drop=True)


def build_actual_ly_lookup() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        ROOT / "data" / "InvoicedOrders.csv",
        usecols=["ItemKey", "CustomerKey", "CalendarKey", "QTY"],
        dtype=str,
        chunksize=500_000,
        low_memory=False,
    ):
        chunk["ItemKey"] = clean(chunk["ItemKey"])
        chunk["top_customer_key"] = clean(chunk["CustomerKey"])
        chunk["CalendarKey"] = pd.to_datetime(chunk["CalendarKey"], errors="coerce")
        chunk["QTY"] = pd.to_numeric(chunk["QTY"], errors="coerce").fillna(0.0)
        chunk = chunk[(chunk["ItemKey"] != "") & (chunk["top_customer_key"] != "") & chunk["CalendarKey"].notna()]
        if chunk.empty:
            continue
        chunk["baseline_ds"] = chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp()
        parts.append(chunk.groupby(PAIR_KEYS + ["baseline_ds"], as_index=False).agg(pred_baseline_t12=("QTY", "sum")))
    return pd.concat(parts, ignore_index=True).groupby(PAIR_KEYS + ["baseline_ds"], as_index=False).sum(numeric_only=True)


def existing_future_keys() -> set[tuple[str, str, str, str]]:
    keys: set[tuple[str, str, str, str]] = set()
    usecols = ["horizon_months", "ItemKey", "top_customer_key", "target_ds", "is_future_target"]
    for chunk in pd.read_csv(PRED, usecols=usecols, dtype=str, chunksize=300_000, low_memory=False):
        chunk = chunk[pd.to_numeric(chunk["is_future_target"], errors="coerce").fillna(0).eq(1)].copy()
        if chunk.empty:
            continue
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").astype("Int64").astype(str)
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce").dt.strftime("%Y-%m-%d")
        keys.update(map(tuple, chunk[["horizon_months", "ItemKey", "top_customer_key", "target_ds"]].fillna("").to_numpy()))
    return keys


def pair_template() -> pd.DataFrame:
    # Use current prod rows because they already contain core + missing-core pair metadata and economics.
    usecols = [
        "ItemKey",
        "ItemGroupCode",
        "top_customer_key",
        "top_customer_group_code",
        "top_customer_country_code",
        "unit_tb_sek",
        "unit_tb_margin_pct",
        "unit_economics_source",
        "unit_economics_months",
        "pred_sales_sek",
        "pred_lgbm",
    ]
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(PRED, usecols=usecols, chunksize=250_000, low_memory=False):
        chunk["ItemKey"] = clean(chunk["ItemKey"])
        chunk["top_customer_key"] = clean(chunk["top_customer_key"])
        chunk = chunk[(chunk["ItemKey"] != "") & (chunk["top_customer_key"] != "")]
        if chunk.empty:
            continue
        parts.append(chunk.drop_duplicates(PAIR_KEYS))
    tmpl = pd.concat(parts, ignore_index=True).drop_duplicates(PAIR_KEYS, keep="last")
    pred = pd.to_numeric(tmpl["pred_lgbm"], errors="coerce")
    sales = pd.to_numeric(tmpl["pred_sales_sek"], errors="coerce")
    tmpl["unit_sales_sek"] = (sales / pred.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    # Fallback: derive sales from TB/margin if available.
    unit_tb = pd.to_numeric(tmpl["unit_tb_sek"], errors="coerce")
    margin = pd.to_numeric(tmpl["unit_tb_margin_pct"], errors="coerce")
    tmpl["unit_sales_sek"] = tmpl["unit_sales_sek"].fillna(unit_tb / (margin / 100.0).replace(0, np.nan))
    tmpl["unit_sales_sek"] = tmpl["unit_sales_sek"].fillna(0.0)
    return tmpl.drop(columns=["pred_sales_sek", "pred_lgbm"])


def build_missing_future_rows(prod_cols: list[str]) -> tuple[Path, dict[str, object]]:
    core = latest_clean_core()
    combos = core_future_combos(core)
    ly = build_actual_ly_lookup()
    tmpl = pair_template()
    existing = existing_future_keys()

    out = ROOT / "prod_pipeline" / "output" / "experiments" / "missing_core_ly_coverage_future_append.csv"
    if out.exists():
        out.unlink()

    total_candidates = 0
    total_new = 0
    by_combo: list[dict[str, object]] = []
    for combo in combos.itertuples(index=False):
        h = int(combo.horizon_months)
        target_ds = pd.Timestamp(combo.target_ds)
        ds = pd.Timestamp(combo.ds)
        baseline_ds = target_ds - pd.DateOffset(months=12)
        rows = tmpl.copy()
        rows["horizon_months"] = h
        rows["ds"] = ds
        rows["target_ds"] = target_ds
        rows["baseline_ds"] = baseline_ds
        rows = rows.merge(ly, on=PAIR_KEYS + ["baseline_ds"], how="left")
        rows["pred_baseline_t12"] = pd.to_numeric(rows["pred_baseline_t12"], errors="coerce").fillna(0.0)
        # Keep only pairs with real LY signal. Dead/no-LY rows add no baseline and would just bloat the model.
        rows = rows[rows["pred_baseline_t12"] > 0].copy()
        total_candidates += len(rows)
        if rows.empty:
            continue
        rows["key_h"] = str(h)
        rows["key_t"] = target_ds.strftime("%Y-%m-%d")
        key_arr = rows[["key_h", "ItemKey", "top_customer_key", "key_t"]].fillna("").to_numpy()
        keep = [tuple(k) not in existing for k in key_arr]
        rows = rows.loc[keep].copy()
        if rows.empty:
            by_combo.append({"horizon_months": h, "target_ds": target_ds.strftime("%Y-%m-%d"), "new_rows": 0})
            continue

        # Data fix: for added coverage rows, use LY as conservative forecast too. This keeps totals coherent without retraining.
        rows["y_target"] = np.nan
        rows["pred_lgbm"] = rows["pred_baseline_t12"]
        rows["has_actual_target"] = 0
        rows["is_future_target"] = 1
        rows["unit_tb_sek"] = pd.to_numeric(rows["unit_tb_sek"], errors="coerce").fillna(0.0)
        rows["unit_tb_margin_pct"] = pd.to_numeric(rows["unit_tb_margin_pct"], errors="coerce")
        rows["unit_economics_source"] = rows["unit_economics_source"].fillna("ly_coverage_template")
        rows["pred_sales_sek"] = rows["pred_lgbm"] * pd.to_numeric(rows["unit_sales_sek"], errors="coerce").fillna(0.0)
        rows["pred_tb_sek"] = rows["pred_lgbm"] * rows["unit_tb_sek"]
        rows["baseline_sales_sek"] = rows["pred_sales_sek"]
        rows["baseline_tb_sek"] = rows["pred_tb_sek"]
        rows["qty_vs_baseline"] = 0.0
        rows["qty_vs_baseline_pct"] = 0.0
        rows["sales_vs_baseline_sek"] = 0.0
        rows["tb_vs_baseline_sek"] = 0.0

        base = pd.DataFrame(index=rows.index)
        for col in prod_cols:
            base[col] = rows[col] if col in rows.columns else np.nan
        append_csv(base[prod_cols], out)
        total_new += len(base)
        by_combo.append({"horizon_months": h, "target_ds": target_ds.strftime("%Y-%m-%d"), "new_rows": int(len(base))})

    return out, {
        "core_source": str(core.relative_to(ROOT)),
        "future_combos": int(len(combos)),
        "template_pairs": int(len(tmpl)),
        "ly_lookup_rows": int(len(ly)),
        "candidate_rows_with_ly": int(total_candidates),
        "new_rows": int(total_new),
        "new_rows_by_combo": by_combo,
    }


def deploy_append(append_path: Path) -> dict[str, object]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = ROOT / "archive" / f"before_future_ly_coverage_append_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / PRED.name
    shutil.copy2(PRED, backup)
    tmp = PRED.with_suffix(".future_ly_coverage.tmp.csv")
    prod_rows = 0
    append_rows = 0
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for i, chunk in enumerate(pd.read_csv(PRED, chunksize=150_000, low_memory=False)):
            prod_rows += len(chunk)
            chunk.to_csv(f, index=False, header=(i == 0))
        for chunk in pd.read_csv(append_path, chunksize=150_000, low_memory=False):
            append_rows += len(chunk)
            chunk.to_csv(f, index=False, header=False)
    tmp.replace(PRED)
    return {"backup": str(backup.relative_to(ROOT)), "prod_rows_before": prod_rows, "append_rows": append_rows}


def validate() -> dict[str, object]:
    rows = 0
    future = 0
    by_target: dict[str, int] = {}
    by_h: dict[int, int] = {}
    dup = 0
    seen: set[tuple[str, str, str, str]] = set()
    usecols = ["horizon_months", "ItemKey", "top_customer_key", "target_ds", "is_future_target"]
    for chunk in pd.read_csv(PRED, usecols=usecols, dtype=str, chunksize=250_000, low_memory=False):
        rows += len(chunk)
        is_f = pd.to_numeric(chunk["is_future_target"], errors="coerce").fillna(0).eq(1)
        f = chunk[is_f].copy()
        future += len(f)
        if f.empty:
            continue
        f["horizon_months"] = pd.to_numeric(f["horizon_months"], errors="coerce").astype("Int64").astype(str)
        f["target_key"] = pd.to_datetime(f["target_ds"], errors="coerce").dt.strftime("%Y-%m-%d")
        for t, c in f["target_key"].value_counts().items():
            by_target[str(t)] = by_target.get(str(t), 0) + int(c)
        for h, c in f["horizon_months"].value_counts().items():
            by_h[int(h)] = by_h.get(int(h), 0) + int(c)
        keys = f[["horizon_months", "ItemKey", "top_customer_key", "target_key"]].fillna("").to_numpy()
        for key in map(tuple, keys):
            if key in seen:
                dup += 1
            else:
                seen.add(key)
    return {"rows": rows, "future_rows": future, "future_rows_by_target": dict(sorted(by_target.items())), "future_rows_by_horizon": dict(sorted(by_h.items())), "future_duplicate_keys": dup}


def main() -> None:
    prod_cols = pd.read_csv(PRED, nrows=0).columns.tolist()
    append_path, build = build_missing_future_rows(prod_cols)
    deploy = deploy_append(append_path) if build["new_rows"] else {"backup": None, "prod_rows_before": None, "append_rows": 0}
    result = {
        "intent": "Add missing future rows so LY baseline exists for relevant item/customer pairs across every core future target/horizon combo. No model retraining.",
        "append_file": str(append_path.relative_to(ROOT)),
        "build": build,
        "deploy": deploy,
        "validation": validate(),
    }
    manifest = append_path.with_suffix(".manifest.json")
    manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


