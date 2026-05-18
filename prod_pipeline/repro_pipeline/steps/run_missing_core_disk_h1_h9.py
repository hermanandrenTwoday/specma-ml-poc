from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
OUT = ROOT / "prod_pipeline" / "output" / "experiments" / "missing_core_disk_h1_h9"
WORK = OUT / "work"

PAIR_KEYS = ["ItemKey", "top_customer_key"]
HORIZONS = list(range(1, 10))
CUTOFF_DATE = pd.Timestamp("2026-03-31")
RANDOM_STATE = 42
MAX_TRAIN_ROWS = 450_000
TRAIN_CHUNK_ROWS = 200_000
SCORE_CHUNK_ROWS = 120_000
TRAIN_MONTHS = 18
TEST_MONTHS = 12


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def wmape_parts(y: pd.Series, pred: pd.Series) -> tuple[float, float]:
    yv = pd.to_numeric(y, errors="coerce").fillna(0.0).astype(float)
    pv = pd.to_numeric(pred, errors="coerce").fillna(0.0).astype(float)
    return float(np.abs(yv - pv).sum()), float(np.abs(yv).sum())


def append_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, mode="a", header=not path.exists())


def load_monthly() -> pd.DataFrame:
    src = ROOT / "data" / "InvoicedOrders.csv"
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        src,
        usecols=["ItemKey", "CustomerKey", "CalendarKey", "QTY"],
        dtype=str,
        chunksize=500_000,
        low_memory=False,
    ):
        chunk["ItemKey"] = clean(chunk["ItemKey"])
        chunk["top_customer_key"] = clean(chunk["CustomerKey"])
        chunk["CalendarKey"] = pd.to_datetime(chunk["CalendarKey"], errors="coerce")
        chunk["QTY"] = pd.to_numeric(chunk["QTY"], errors="coerce").fillna(0.0)
        chunk = chunk[
            (chunk["ItemKey"] != "")
            & (chunk["top_customer_key"] != "")
            & chunk["CalendarKey"].notna()
            & (chunk["CalendarKey"] <= CUTOFF_DATE)
        ]
        if chunk.empty:
            continue
        chunk["ds"] = chunk["CalendarKey"].dt.to_period("M").dt.to_timestamp()
        parts.append(chunk.groupby(PAIR_KEYS + ["ds"], as_index=False).agg(y=("QTY", "sum")))
    if not parts:
        raise RuntimeError("No invoice rows found after filters.")
    monthly = pd.concat(parts, ignore_index=True).groupby(PAIR_KEYS + ["ds"], as_index=False).agg(y=("y", "sum"))
    return monthly.sort_values(PAIR_KEYS + ["ds"]).reset_index(drop=True)


def load_core_pairs() -> set[tuple[str, str]]:
    core = pd.read_csv(PROD / "predictions_all_horizons.csv", usecols=PAIR_KEYS, dtype=str, low_memory=False)
    core["ItemKey"] = clean(core["ItemKey"])
    core["top_customer_key"] = clean(core["top_customer_key"])
    core = core[(core["ItemKey"] != "") & (core["top_customer_key"] != "")].drop_duplicates()
    return set(map(tuple, core[PAIR_KEYS].to_numpy()))


def add_dimensions(monthly: pd.DataFrame) -> pd.DataFrame:
    dim_item = pd.read_csv(PROD / "dim_item_powerbi_slim.csv", usecols=["ItemKey", "ItemGroupCode"], dtype=str, low_memory=False)
    dim_item["ItemKey"] = clean(dim_item["ItemKey"])
    dim_item = dim_item.drop_duplicates("ItemKey")
    dim_customer = pd.read_csv(
        ROOT / "data" / "Dim_Customer.csv",
        usecols=["CustomerKey", "CustomerGroupCode"],
        dtype=str,
        low_memory=False,
    )
    dim_customer["top_customer_key"] = clean(dim_customer["CustomerKey"])
    dim_customer = dim_customer.rename(columns={"CustomerGroupCode": "top_customer_group_code"}).drop_duplicates(
        "top_customer_key"
    )
    monthly = monthly.merge(dim_item, on="ItemKey", how="left")
    monthly = monthly.merge(dim_customer[["top_customer_key", "top_customer_group_code"]], on="top_customer_key", how="left")
    monthly["ItemGroupCode"] = monthly["ItemGroupCode"].fillna("UNK").astype(str)
    monthly["top_customer_group_code"] = monthly["top_customer_group_code"].fillna("UNK").astype(str)
    return monthly


def build_pair_info(monthly_missing: pd.DataFrame) -> pd.DataFrame:
    info = monthly_missing[PAIR_KEYS + ["ItemGroupCode", "top_customer_group_code"]].drop_duplicates(PAIR_KEYS).copy()
    info["ItemGroupCode_code"], _ = pd.factorize(info["ItemGroupCode"], sort=True)
    info["top_customer_group_code_code"], _ = pd.factorize(info["top_customer_group_code"], sort=True)
    return info.reset_index(drop=True)


def active_pairs(monthly_missing: pd.DataFrame, origin: pd.Timestamp, months: int = 12) -> pd.DataFrame:
    start = origin - pd.DateOffset(months=months)
    hist = monthly_missing[(monthly_missing["ds"] >= start) & (monthly_missing["ds"] < origin) & (monthly_missing["y"] > 0)]
    return hist[PAIR_KEYS].drop_duplicates()


def window_features(monthly_missing: pd.DataFrame, pair_info: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    base = active_pairs(monthly_missing, origin, 12)
    if base.empty:
        return pd.DataFrame()
    feats = base.merge(pair_info, on=PAIR_KEYS, how="left")
    for months in [3, 6, 12]:
        start = origin - pd.DateOffset(months=months)
        w = monthly_missing[(monthly_missing["ds"] >= start) & (monthly_missing["ds"] < origin)]
        agg = (
            w.groupby(PAIR_KEYS, as_index=False)
            .agg(
                **{
                    f"qty_sum_{months}": ("y", "sum"),
                    f"nz_months_{months}": ("y", lambda s: int((s > 0).sum())),
                    f"max_qty_{months}": ("y", "max"),
                }
            )
        )
        feats = feats.merge(agg, on=PAIR_KEYS, how="left")
        for col in [f"qty_sum_{months}", f"nz_months_{months}", f"max_qty_{months}"]:
            feats[col] = pd.to_numeric(feats[col], errors="coerce").fillna(0.0)
        feats[f"qty_mean_{months}"] = feats[f"qty_sum_{months}"] / float(months)
        feats[f"nz_rate_{months}"] = feats[f"nz_months_{months}"] / float(months)

        item_group = w.groupby("ItemGroupCode", as_index=False)["y"].sum().rename(columns={"y": f"item_group_qty_sum_{months}"})
        cust_group = (
            w.groupby("top_customer_group_code", as_index=False)["y"]
            .sum()
            .rename(columns={"y": f"customer_group_qty_sum_{months}"})
        )
        feats = feats.merge(item_group, on="ItemGroupCode", how="left")
        feats = feats.merge(cust_group, on="top_customer_group_code", how="left")
        feats[f"item_group_qty_sum_{months}"] = pd.to_numeric(feats[f"item_group_qty_sum_{months}"], errors="coerce").fillna(0.0)
        feats[f"customer_group_qty_sum_{months}"] = pd.to_numeric(
            feats[f"customer_group_qty_sum_{months}"], errors="coerce"
        ).fillna(0.0)

    hist = monthly_missing[(monthly_missing["ds"] < origin) & (monthly_missing["y"] > 0)]
    last_sale = hist.groupby(PAIR_KEYS, as_index=False)["ds"].max().rename(columns={"ds": "last_sale_ds"})
    feats = feats.merge(last_sale, on=PAIR_KEYS, how="left")
    feats["months_since_last_sale"] = (
        (origin.year - feats["last_sale_ds"].dt.year) * 12 + (origin.month - feats["last_sale_ds"].dt.month)
    ).fillna(999)
    feats = feats.drop(columns=["last_sale_ds"])
    feats["origin_ds"] = origin
    return feats


def attach_target(rows: pd.DataFrame, monthly_lookup: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if rows.empty:
        return rows
    out = rows.copy()
    out["horizon_months"] = horizon
    out["target_ds"] = out["origin_ds"] + pd.DateOffset(months=horizon)
    target = monthly_lookup.rename(columns={"ds": "target_ds", "y": "y_target"})
    out = out.merge(target[PAIR_KEYS + ["target_ds", "y_target"]], on=PAIR_KEYS + ["target_ds"], how="left")
    out["y_target"] = pd.to_numeric(out["y_target"], errors="coerce").fillna(0.0)
    out["baseline_ds"] = out["target_ds"] - pd.DateOffset(months=12)
    base = monthly_lookup.rename(columns={"ds": "baseline_ds", "y": "pred_baseline_t12"})
    out = out.merge(base[PAIR_KEYS + ["baseline_ds", "pred_baseline_t12"]], on=PAIR_KEYS + ["baseline_ds"], how="left")
    out["baseline_final"] = pd.to_numeric(out["pred_baseline_t12"], errors="coerce")
    for col in ["qty_mean_6", "qty_mean_12", "qty_mean_3"]:
        out["baseline_final"] = out["baseline_final"].fillna(out[col])
    out["baseline_final"] = out["baseline_final"].fillna(0.0).clip(lower=0.0)
    return out.drop(columns=["baseline_ds"])


def feature_columns(cols: list[str]) -> list[str]:
    excluded = set(PAIR_KEYS + ["ItemGroupCode", "top_customer_group_code", "origin_ds", "target_ds", "y_target", "pred_baseline_t12", "baseline_final"])
    return [c for c in cols if c not in excluded]


def sample_train(path: Path, features: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series, int]:
    usecols = features + ["y_target"]
    sampled: pd.DataFrame | None = None
    seen = 0
    rng = np.random.default_rng(RANDOM_STATE)

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=TRAIN_CHUNK_ROWS, low_memory=False):
        chunk = chunk.reset_index(drop=True)
        chunk_len = len(chunk)
        seen += chunk_len

        if sampled is None:
            take = min(MAX_TRAIN_ROWS, chunk_len)
            sampled = chunk.sample(take, random_state=RANDOM_STATE) if chunk_len > take else chunk.copy()
            continue

        if len(sampled) < MAX_TRAIN_ROWS:
            need = MAX_TRAIN_ROWS - len(sampled)
            add = chunk.sample(min(need, chunk_len), random_state=RANDOM_STATE)
            sampled = pd.concat([sampled, add], ignore_index=True)
            continue

        replace_prob = chunk_len / float(seen)
        n_replace = min(MAX_TRAIN_ROWS, chunk_len, int(round(MAX_TRAIN_ROWS * replace_prob)))
        if n_replace <= 0:
            continue
        target_idx = rng.choice(MAX_TRAIN_ROWS, size=n_replace, replace=False)
        source_idx = rng.choice(chunk_len, size=n_replace, replace=False)
        sampled.iloc[target_idx] = chunk.iloc[source_idx].to_numpy()

    if sampled is None or sampled.empty:
        raise RuntimeError("No training rows available.")
    train = sampled.reset_index(drop=True)
    x = train[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = x.median(numeric_only=True).fillna(0.0)
    x = x.fillna(med)
    y = pd.to_numeric(train["y_target"], errors="coerce").fillna(0.0)
    return x, y, med, seen


def fit_model(x_train: pd.DataFrame, y_train: pd.Series) -> LGBMRegressor:
    model = LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.25,
        n_estimators=420,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=120,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        n_jobs=2,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )
    model.fit(x_train, y_train)
    return model


def predict_file(input_path: Path, output_path: Path, features: list[str], med: pd.Series, model: LGBMRegressor) -> pd.DataFrame:
    stats: dict[str, dict[str, float]] = {}
    if output_path.exists():
        output_path.unlink()
    for chunk in pd.read_csv(input_path, chunksize=SCORE_CHUNK_ROWS, low_memory=False):
        x = chunk[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(med)
        chunk["pred_lgbm"] = np.clip(model.predict(x), 0, None)
        append_csv(chunk, output_path)
        for h, g in chunk.groupby("horizon_months"):
            key = str(int(h))
            stats.setdefault(key, {"rows": 0, "target_sum": 0.0, "model_abs": 0.0, "baseline_abs": 0.0})
            m_abs, denom = wmape_parts(g["y_target"], g["pred_lgbm"])
            b_abs, _ = wmape_parts(g["y_target"], g["baseline_final"])
            stats[key]["rows"] += int(len(g))
            stats[key]["target_sum"] += denom
            stats[key]["model_abs"] += m_abs
            stats[key]["baseline_abs"] += b_abs
    rows = []
    for h, s in sorted(stats.items(), key=lambda kv: int(kv[0])):
        base = s["baseline_abs"] / s["target_sum"] * 100.0 if s["target_sum"] else np.nan
        mod = s["model_abs"] / s["target_sum"] * 100.0 if s["target_sum"] else np.nan
        rows.append(
            {
                "horizon_months": int(h),
                "rows": int(s["rows"]),
                "target_sum": float(s["target_sum"]),
                "baseline_wmape_pct": base,
                "pooled_tweedie_wmape_pct": mod,
                "wmape_improvement_pct": (base - mod) / base * 100.0 if base and not np.isnan(base) else np.nan,
            }
        )
    return pd.DataFrame(rows)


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
    out["model_mode"] = rows["model_mode"]
    out["has_actual_target"] = 0
    out["is_future_target"] = 1
    return out[prod_cols]


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    WORK.mkdir(parents=True, exist_ok=True)

    monthly = add_dimensions(load_monthly())
    core_pairs = load_core_pairs()
    all_pairs = set(map(tuple, monthly[PAIR_KEYS].drop_duplicates().to_numpy()))
    missing_pairs = all_pairs - core_pairs
    idx = pd.MultiIndex.from_frame(monthly[PAIR_KEYS])
    monthly_missing = monthly[idx.isin(pd.MultiIndex.from_tuples(missing_pairs, names=PAIR_KEYS))].copy()
    monthly_lookup = monthly_missing[PAIR_KEYS + ["ds", "y"]].copy()
    pair_info = build_pair_info(monthly_missing)

    max_actual = pd.Timestamp(monthly["ds"].max())
    test_targets = pd.date_range(max_actual - pd.DateOffset(months=TEST_MONTHS - 1), max_actual, freq="MS")
    train_targets = pd.date_range(
        max_actual - pd.DateOffset(months=TEST_MONTHS + TRAIN_MONTHS - 1),
        max_actual - pd.DateOffset(months=TEST_MONTHS),
        freq="MS",
    )
    latest_origin = max_actual
    future_targets = pd.date_range(latest_origin + pd.DateOffset(months=1), latest_origin + pd.DateOffset(months=9), freq="MS")

    train_path = WORK / "train_rows.csv"
    test_path = WORK / "test_rows.csv"
    future_detail_path = WORK / "future_detail_rows.csv"
    append_path = OUT / "missing_core_predictions_all_horizons_append.csv"

    feasibility = {
        "missing_pairs": int(len(missing_pairs)),
        "missing_items": int(monthly_missing["ItemKey"].nunique()),
        "max_actual": str(max_actual.date()),
        "train_target_months": int(len(train_targets)),
        "test_target_months": int(len(test_targets)),
        "future_origin": str(latest_origin.date()),
        "future_horizons": HORIZONS,
        "estimated_future_rows": int(len(pair_info) * len(HORIZONS)),
        "max_train_rows_in_memory": int(MAX_TRAIN_ROWS),
        "train_chunk_rows": int(TRAIN_CHUNK_ROWS),
        "score_chunk_rows": int(SCORE_CHUNK_ROWS),
        "lightgbm_n_jobs": 2,
    }
    print(json.dumps({"feasibility": feasibility}, indent=2))

    feature_cols: list[str] | None = None
    for split, targets, path in [("train", train_targets, train_path), ("test", test_targets, test_path)]:
        for target_ds in targets:
            for h in HORIZONS:
                origin = target_ds - pd.DateOffset(months=h)
                rows = attach_target(window_features(monthly_missing, pair_info, origin), monthly_lookup, h)
                if rows.empty:
                    continue
                append_csv(rows, path)
                if feature_cols is None:
                    numeric_cols = [c for c in rows.columns if pd.api.types.is_numeric_dtype(rows[c])]
                    feature_cols = feature_columns(numeric_cols)
        print(json.dumps({f"{split}_rows_written": int(sum(1 for _ in open(path, encoding="utf-8")) - 1)}, indent=2))
    if feature_cols is None:
        raise RuntimeError("No feature rows were built.")

    x_train, y_train, med, train_rows_seen = sample_train(train_path, feature_cols)
    model = fit_model(x_train, y_train)
    metrics_by_h = predict_file(test_path, WORK / "oos_predictions_scored.csv", feature_cols, med, model)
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

    prod_cols = pd.read_csv(PROD / "predictions_all_horizons.csv", nrows=0).columns.tolist()
    if append_path.exists():
        append_path.unlink()
    active_pairs_latest = active_pairs(monthly_missing, latest_origin, 12)
    active_idx = pd.MultiIndex.from_frame(active_pairs_latest)
    pair_idx = pd.MultiIndex.from_frame(pair_info[PAIR_KEYS])
    dead_pair_info = pair_info[~pair_idx.isin(active_idx)].copy()

    for h, target_ds in zip(HORIZONS, future_targets):
        active_rows = attach_target(window_features(monthly_missing, pair_info, latest_origin), monthly_lookup, h)
        if not active_rows.empty:
            x = active_rows[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(med)
            active_rows["pred_lgbm"] = np.clip(model.predict(x), 0, None)
            active_rows["model_mode"] = "missing_core_disk_tweedie"
            append_csv(active_rows, future_detail_path)
            append_csv(prod_schema_append(active_rows, prod_cols), append_path)

        dead_rows = dead_pair_info.copy()
        dead_rows["origin_ds"] = latest_origin
        dead_rows["horizon_months"] = h
        dead_rows["target_ds"] = target_ds
        dead_rows["y_target"] = np.nan
        dead_rows["pred_baseline_t12"] = np.nan
        dead_rows["baseline_final"] = 0.0
        dead_rows["pred_lgbm"] = 0.0
        dead_rows["model_mode"] = "missing_core_dead_last12_zero"
        append_csv(dead_rows, future_detail_path)
        append_csv(prod_schema_append(dead_rows, prod_cols), append_path)

    append_rows = sum(1 for _ in open(append_path, encoding="utf-8")) - 1
    manifest = {
        "script": "prod_pipeline/prodscripts/run_missing_core_disk_h1_h9.py",
        **feasibility,
        "train_rows_seen": int(train_rows_seen),
        "train_rows_sampled_for_model": int(len(x_train)),
        "feature_count": int(len(feature_cols)),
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


