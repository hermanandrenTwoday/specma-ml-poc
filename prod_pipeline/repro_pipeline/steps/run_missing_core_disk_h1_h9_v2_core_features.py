from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import run_missing_core_disk_h1_h9 as v1


ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
OUT = ROOT / "prod_pipeline" / "output" / "experiments" / "missing_core_disk_h1_h9_v2_core_features_full_future"
WORK = OUT / "work"

PAIR_KEYS = v1.PAIR_KEYS
HORIZONS = v1.HORIZONS
RANDOM_STATE = v1.RANDOM_STATE


def latest_core_backup() -> Path:
    backups = sorted(
        (ROOT / "archive").glob("predictions_all_horizons_before_missing_core_append_*/predictions_all_horizons.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not backups:
        raise RuntimeError("No pre-missing-core predictions backup found.")
    return backups[0]


def read_core_schema_path() -> Path:
    # Use the pre-v1 backup as true core. Current prod already contains fallback rows.
    return latest_core_backup()


def load_core_pairs(core_path: Path) -> set[tuple[str, str]]:
    core = pd.read_csv(core_path, usecols=PAIR_KEYS, dtype=str, low_memory=False)
    core["ItemKey"] = v1.clean(core["ItemKey"])
    core["top_customer_key"] = v1.clean(core["top_customer_key"])
    core = core[(core["ItemKey"] != "") & (core["top_customer_key"] != "")].drop_duplicates()
    return set(map(tuple, core[PAIR_KEYS].to_numpy()))


def build_core_group_features(core_path: Path, out_path: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    usecols = ["horizon_months", "ItemGroupCode", "top_customer_key", "ds", "target_ds", "pred_lgbm"]
    for chunk in pd.read_csv(core_path, usecols=usecols, chunksize=250_000, low_memory=False):
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").astype("Int64")
        chunk["top_customer_key"] = v1.clean(chunk["top_customer_key"])
        chunk["ItemGroupCode"] = v1.clean(chunk["ItemGroupCode"]).replace("", "UNK")
        chunk["ds"] = pd.to_datetime(chunk["ds"], errors="coerce")
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk["pred_lgbm"] = pd.to_numeric(chunk["pred_lgbm"], errors="coerce").fillna(0.0).clip(lower=0.0)
        chunk = chunk[chunk["horizon_months"].notna() & chunk["ds"].notna() & chunk["target_ds"].notna()]
        if chunk.empty:
            continue

        cig = (
            chunk.groupby(["horizon_months", "ds", "target_ds", "top_customer_key", "ItemGroupCode"], as_index=False)
            .agg(
                core_cig_pred_sum=("pred_lgbm", "sum"),
                core_cig_pred_mean=("pred_lgbm", "mean"),
                core_cig_pair_count=("pred_lgbm", "size"),
            )
        )
        cust = (
            chunk.groupby(["horizon_months", "ds", "target_ds", "top_customer_key"], as_index=False)
            .agg(
                core_customer_pred_sum=("pred_lgbm", "sum"),
                core_customer_pred_mean=("pred_lgbm", "mean"),
                core_customer_pair_count=("pred_lgbm", "size"),
            )
        )
        ig = (
            chunk.groupby(["horizon_months", "ds", "target_ds", "ItemGroupCode"], as_index=False)
            .agg(
                core_item_group_pred_sum=("pred_lgbm", "sum"),
                core_item_group_pred_mean=("pred_lgbm", "mean"),
                core_item_group_pair_count=("pred_lgbm", "size"),
            )
        )
        merged = cig.merge(cust, on=["horizon_months", "ds", "target_ds", "top_customer_key"], how="left")
        merged = merged.merge(ig, on=["horizon_months", "ds", "target_ds", "ItemGroupCode"], how="left")
        parts.append(merged)

    if not parts:
        raise RuntimeError("No core forecast rows available for group features.")
    agg = pd.concat(parts, ignore_index=True)
    keys = ["horizon_months", "ds", "target_ds", "top_customer_key", "ItemGroupCode"]
    agg = agg.groupby(keys, as_index=False).sum(numeric_only=True)

    # Per-pair allocation proxies. These are safer than raw totals for sparse items.
    agg["core_cig_alloc_mean"] = agg["core_cig_pred_sum"] / agg["core_cig_pair_count"].replace(0, np.nan)
    agg["core_customer_alloc_mean"] = agg["core_customer_pred_sum"] / agg["core_customer_pair_count"].replace(0, np.nan)
    agg["core_item_group_alloc_mean"] = agg["core_item_group_pred_sum"] / agg["core_item_group_pair_count"].replace(0, np.nan)
    for col in agg.columns:
        if col.startswith("core_"):
            agg[col] = pd.to_numeric(agg[col], errors="coerce").fillna(0.0)
    agg.to_csv(out_path, index=False)
    return agg


def add_core_features(rows: pd.DataFrame, core_features: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return rows
    out = rows.merge(
        core_features,
        left_on=["horizon_months", "origin_ds", "target_ds", "top_customer_key", "ItemGroupCode"],
        right_on=["horizon_months", "ds", "target_ds", "top_customer_key", "ItemGroupCode"],
        how="left",
    )
    if "ds" in out.columns:
        out = out.drop(columns=["ds"])
    core_cols = [c for c in out.columns if c.startswith("core_")]
    out[core_cols] = out[core_cols].fillna(0.0)
    return out


def prod_schema_append(rows: pd.DataFrame, prod_cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=rows.index)
    for col in prod_cols:
        out[col] = rows[col] if col in rows.columns else np.nan
    out["horizon_months"] = rows["horizon_months"]
    out["ItemKey"] = rows["ItemKey"]
    out["ItemGroupCode"] = rows["ItemGroupCode"]
    out["top_customer_key"] = rows["top_customer_key"]
    out["top_customer_group_code"] = rows["top_customer_group_code"]
    out["ds"] = rows["origin_ds"]
    out["target_ds"] = rows["target_ds"]
    out["y_target"] = np.nan
    out["pred_baseline_t12"] = rows["baseline_final"]
    out["pred_lgbm"] = rows["pred_lgbm"]
    out["has_actual_target"] = 0
    out["is_future_target"] = 1
    return out[prod_cols]


def core_future_combos(core_path: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    usecols = ["horizon_months", "ds", "target_ds", "is_future_target"]
    for chunk in pd.read_csv(core_path, usecols=usecols, chunksize=250_000, low_memory=False):
        chunk = chunk[pd.to_numeric(chunk["is_future_target"], errors="coerce").fillna(0).eq(1)].copy()
        if chunk.empty:
            continue
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").astype("Int64")
        chunk["ds"] = pd.to_datetime(chunk["ds"], errors="coerce")
        chunk["target_ds"] = pd.to_datetime(chunk["target_ds"], errors="coerce")
        chunk = chunk[chunk["horizon_months"].isin(HORIZONS) & chunk["ds"].notna() & chunk["target_ds"].notna()]
        parts.append(chunk[["horizon_months", "ds", "target_ds"]].drop_duplicates())
    if not parts:
        raise RuntimeError("No core future horizon/origin/target combinations found.")
    return pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(["target_ds", "horizon_months"]).reset_index(drop=True)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    WORK.mkdir(parents=True, exist_ok=True)

    core_path = read_core_schema_path()
    core_features = build_core_group_features(core_path, WORK / "core_group_features.csv")

    monthly = v1.add_dimensions(v1.load_monthly())
    core_pairs = load_core_pairs(core_path)
    all_pairs = set(map(tuple, monthly[PAIR_KEYS].drop_duplicates().to_numpy()))
    missing_pairs = all_pairs - core_pairs
    idx = pd.MultiIndex.from_frame(monthly[PAIR_KEYS])
    monthly_missing = monthly[idx.isin(pd.MultiIndex.from_tuples(missing_pairs, names=PAIR_KEYS))].copy()
    monthly_lookup = monthly_missing[PAIR_KEYS + ["ds", "y"]].copy()
    pair_info = v1.build_pair_info(monthly_missing)

    max_actual = pd.Timestamp(monthly["ds"].max())
    test_targets = pd.date_range(max_actual - pd.DateOffset(months=v1.TEST_MONTHS - 1), max_actual, freq="MS")
    train_targets = pd.date_range(
        max_actual - pd.DateOffset(months=v1.TEST_MONTHS + v1.TRAIN_MONTHS - 1),
        max_actual - pd.DateOffset(months=v1.TEST_MONTHS),
        freq="MS",
    )
    latest_origin = max_actual
    future_combos = core_future_combos(core_path)

    train_path = WORK / "train_rows.csv"
    test_path = WORK / "test_rows.csv"
    future_detail_path = WORK / "future_detail_rows.csv"
    append_path = OUT / "missing_core_predictions_all_horizons_append.csv"

    feature_cols: list[str] | None = None
    for split, targets, path in [("train", train_targets, train_path), ("test", test_targets, test_path)]:
        for target_ds in targets:
            for h in HORIZONS:
                origin = target_ds - pd.DateOffset(months=h)
                rows = v1.attach_target(v1.window_features(monthly_missing, pair_info, origin), monthly_lookup, h)
                rows = add_core_features(rows, core_features)
                if rows.empty:
                    continue
                v1.append_csv(rows, path)
                if feature_cols is None:
                    numeric_cols = [c for c in rows.columns if pd.api.types.is_numeric_dtype(rows[c])]
                    feature_cols = v1.feature_columns(numeric_cols)
        print(json.dumps({f"{split}_rows_written": int(sum(1 for _ in open(path, encoding="utf-8")) - 1)}, indent=2))
    if feature_cols is None:
        raise RuntimeError("No feature rows were built.")

    x_train, y_train, med, train_rows_seen = v1.sample_train(train_path, feature_cols)
    model = v1.fit_model(x_train, y_train)
    metrics_by_h = v1.predict_file(test_path, WORK / "oos_predictions_scored.csv", feature_cols, med, model)
    totals = metrics_by_h[["rows", "target_sum"]].sum(numeric_only=True)
    model_abs = ((metrics_by_h["pooled_tweedie_wmape_pct"] / 100.0) * metrics_by_h["target_sum"]).sum()
    base_abs = ((metrics_by_h["baseline_wmape_pct"] / 100.0) * metrics_by_h["target_sum"]).sum()
    overall = pd.DataFrame(
        [
            {
                "rows": int(totals["rows"]),
                "target_sum": float(totals["target_sum"]),
                "baseline_wmape_pct": float(base_abs / totals["target_sum"] * 100.0),
                "pooled_tweedie_wmape_pct": float(model_abs / totals["target_sum"] * 100.0),
                "wmape_improvement_pct": float((base_abs - model_abs) / base_abs * 100.0) if base_abs else np.nan,
            }
        ]
    )
    metrics_by_h.to_csv(OUT / "metrics_by_horizon.csv", index=False)
    overall.to_csv(OUT / "metrics_overall.csv", index=False)

    prod_cols = pd.read_csv(core_path, nrows=0).columns.tolist()
    pair_idx = pd.MultiIndex.from_frame(pair_info[PAIR_KEYS])
    for combo in future_combos.itertuples(index=False):
        h = int(combo.horizon_months)
        origin = pd.Timestamp(combo.ds)
        target_ds = pd.Timestamp(combo.target_ds)
        active_rows = v1.attach_target(v1.window_features(monthly_missing, pair_info, origin), monthly_lookup, h)
        active_rows = add_core_features(active_rows, core_features)
        if not active_rows.empty:
            x = active_rows[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(med)
            active_rows["pred_lgbm"] = np.clip(model.predict(x), 0, None)
            active_rows["model_mode"] = "missing_core_disk_v2_core_features"
            v1.append_csv(active_rows, future_detail_path)
            v1.append_csv(prod_schema_append(active_rows, prod_cols), append_path)

        active_pairs_origin = v1.active_pairs(monthly_missing, origin, 12)
        active_idx = pd.MultiIndex.from_frame(active_pairs_origin)
        dead_pair_info = pair_info[~pair_idx.isin(active_idx)].copy()
        dead_rows = dead_pair_info.copy()
        dead_rows["origin_ds"] = origin
        dead_rows["horizon_months"] = h
        dead_rows["target_ds"] = target_ds
        dead_rows["y_target"] = np.nan
        dead_rows["pred_baseline_t12"] = np.nan
        dead_rows["baseline_final"] = 0.0
        dead_rows["pred_lgbm"] = 0.0
        dead_rows["model_mode"] = "missing_core_dead_last12_zero"
        v1.append_csv(dead_rows, future_detail_path)
        v1.append_csv(prod_schema_append(dead_rows, prod_cols), append_path)

    append_rows = sum(1 for _ in open(append_path, encoding="utf-8")) - 1
    manifest = {
        "script": "prod_pipeline/prodscripts/run_missing_core_disk_h1_h9_v2_core_features.py",
        "core_source_file": str(core_path.relative_to(ROOT)),
        "missing_pairs": int(len(missing_pairs)),
        "missing_items": int(monthly_missing["ItemKey"].nunique()),
        "max_actual": str(max_actual.date()),
        "train_rows_seen": int(train_rows_seen),
        "train_rows_sampled_for_model": int(len(x_train)),
        "feature_count": int(len(feature_cols)),
        "core_feature_rows": int(len(core_features)),
        "future_combo_rows": int(len(future_combos)),
        "future_rows": int(append_rows),
        "future_file_ready_for_concat": str(append_path.relative_to(ROOT)),
        "metrics_file": str((OUT / "metrics_overall.csv").relative_to(ROOT)),
        "metrics_by_horizon_file": str((OUT / "metrics_by_horizon.csv").relative_to(ROOT)),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(overall.to_string(index=False))
    print(metrics_by_h.to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


