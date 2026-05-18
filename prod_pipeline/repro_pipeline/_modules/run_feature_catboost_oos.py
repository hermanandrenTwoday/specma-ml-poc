from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool


ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODULES = Path(__file__).resolve().parent
ML_DIR = LOCAL_MODULES
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
if str(LOCAL_MODULES) not in sys.path:
    sys.path.insert(0, str(LOCAL_MODULES))

from macro_feature_utils import add_macro_features_to_panel, parse_lag_list, parse_lead_list  # noqa: E402
from model_global_panel_all_m3 import (  # noqa: E402
    RANDOM_STATE,
    fit_predict_mode,
    make_group_metrics,
    mape_pct,
    normalize_code_value,
    predict_mode,
    train_mode_full,
    wmape,
)
from monthly_customer_grain import (  # noqa: E402
    PAIR_KEYS,
    add_time_features_pair,
    build_item_stats_from_pair_observed,
    build_monthly_pair_observed,
    make_full_grid_for_pairs,
)


CAT_COLS = [
    "ItemKey",
    "ItemGroupCode",
    "ItemClassificationCode",
    "ItemClassificationName",
    "ItemABC",
    "ItemPrimaryVendorCode",
    "ItemCountryOfOriginCode",
    "ItemGIMCode",
    "ItemSiteContractNumber",
    "top_customer_key",
    "top_customer_group_code",
    "top_customer_main_group_code",
    "top_customer_country_code",
    "top_responsible_person_code",
]


EXCLUDE = {
    "ds",
    "target_ds",
    "y_target",
    "y",
    "pair_age_months",
    "item_age_months",
    "ItemKey",
    "ItemGroupCode",
    "ItemClassificationCode",
    "ItemClassificationName",
    "ItemABC",
    "ItemPrimaryVendorCode",
    "ItemCountryOfOriginCode",
    "ItemGIMCode",
    "ItemSiteContractNumber",
    "top_customer_key",
    "top_customer_group_code",
    "top_customer_main_group_code",
    "top_customer_country_code",
    "top_responsible_person_code",
}


PRED_COLS = [
    "horizon_months",
    "model_mode",
    "ItemKey",
    "ItemGroupCode",
    "top_customer_key",
    "top_customer_group_code",
    "top_customer_main_group_code",
    "top_customer_country_code",
    "ds",
    "target_ds",
    "y_target",
    "pred_baseline_t12",
    "pred_lgbm",
    "has_actual_target",
    "is_future_target",
]


def add_price_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.sort_values(PAIR_KEYS + ["ds"]).copy()
    sid = out["ItemKey"].astype(str) + "||" + out["top_customer_key"].astype(str)
    out["__series_id"] = sid
    g = out.groupby("__series_id", group_keys=False)
    out["price_pct_change_current"] = (
        g["avg_unit_price_sek"].pct_change().replace([np.inf, -np.inf], np.nan).clip(-3.0, 3.0)
    )
    for lag in [1, 2, 3, 6, 9, 12]:
        out[f"price_pct_change_lag_{lag}"] = g["price_pct_change_current"].shift(lag)
    for w in [3, 6, 12]:
        out[f"price_pct_change_roll_mean_{w}"] = g["price_pct_change_current"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
        out[f"price_pct_change_roll_std_{w}"] = g["price_pct_change_current"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).std()
        )
    out["price_yoy_pct_change_lag_1"] = g["avg_unit_price_sek"].pct_change(12).shift(1)
    return out.drop(columns=["__series_id", "price_pct_change_current"])


def add_extra_intermittency_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.sort_values(PAIR_KEYS + ["ds"]).copy()
    sid = out["ItemKey"].astype(str) + "||" + out["top_customer_key"].astype(str)
    out["__series_id"] = sid
    g = out.groupby("__series_id", group_keys=False)
    y_pos = out["y"].where(out["y"] > 0)
    out["__y_pos"] = y_pos
    for w in [6, 12, 24]:
        out[f"nz_count_{w}"] = g["y"].transform(lambda s: (s.shift(1) > 0).rolling(w, min_periods=1).sum())
        out[f"zero_count_{w}"] = g["y"].transform(lambda s: (s.shift(1) <= 0).rolling(w, min_periods=1).sum())
        out[f"positive_qty_mean_{w}"] = g["__y_pos"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        out[f"positive_qty_std_{w}"] = g["__y_pos"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).std())
        out[f"demand_cv_{w}"] = out[f"positive_qty_std_{w}"] / out[f"positive_qty_mean_{w}"].replace(0, np.nan)
    out["months_since_prev_purchase"] = out["days_since_prev_purchase"] / 30.4375
    return out.drop(columns=["__series_id", "__y_pos"])


def _merge_group_rollups(panel: pd.DataFrame, group_cols: list[str], prefix: str) -> pd.DataFrame:
    out = panel.copy()
    group_month = (
        out.groupby(group_cols + ["ds"], dropna=False, as_index=False)["y"].sum().sort_values(group_cols + ["ds"])
    )
    g = group_month.groupby(group_cols, dropna=False, group_keys=False)
    for w in [3, 6, 12]:
        group_month[f"{prefix}_roll_mean_{w}"] = g["y"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
    for w in [6, 12]:
        group_month[f"{prefix}_roll_sum_{w}"] = g["y"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).sum()
        )
    keep = group_cols + ["ds"] + [c for c in group_month.columns if c.startswith(prefix + "_")]
    return out.merge(group_month[keep], on=group_cols + ["ds"], how="left")


def add_hierarchical_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    if "ItemGroupCode" in out.columns:
        out = _merge_group_rollups(out, ["ItemGroupCode"], "item_group")
    if "top_customer_group_code" in out.columns:
        out = _merge_group_rollups(out, ["top_customer_group_code"], "customer_group")
    if {"ItemGroupCode", "top_customer_group_code"}.issubset(out.columns):
        out = _merge_group_rollups(out, ["ItemGroupCode", "top_customer_group_code"], "item_customer_group")
    return out


def build_orderstock_monthly(root: Path) -> pd.DataFrame:
    os_path = root / "data" / "OrderStock.csv"
    item_path = root / "data" / "Dim_Item.csv"
    if not os_path.exists() or not item_path.exists():
        return pd.DataFrame()
    os = pd.read_csv(os_path, low_memory=False)
    di = pd.read_csv(item_path, low_memory=False, usecols=lambda c: c in {"ItemID", "ItemKey"})
    os["ItemID"] = pd.to_numeric(os["ItemID"], errors="coerce").astype("Int64")
    di["ItemID"] = pd.to_numeric(di["ItemID"], errors="coerce").astype("Int64")
    df = os.merge(di.dropna(subset=["ItemID"]).drop_duplicates("ItemID"), on="ItemID", how="left")
    cal = df["CalendarID"].astype(str).str.replace(".0", "", regex=False).str.zfill(8)
    df["ds"] = pd.to_datetime(cal, format="%Y%m%d", errors="coerce").dt.to_period("M").dt.to_timestamp()
    df = df.dropna(subset=["ItemKey", "ds"]).copy()
    for c in ["QTY", "SalesAmount", "Cost"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    out = (
        df.groupby(["ItemKey", "ds"], as_index=False)
        .agg(
            orderstock_qty=("QTY", "sum"),
            orderstock_sales_sek=("SalesAmount", "sum"),
            orderstock_cost_sek=("Cost", "sum"),
            orderstock_rows=("ItemID", "size"),
        )
        .sort_values(["ItemKey", "ds"])
    )
    out["orderstock_margin_sek"] = out["orderstock_sales_sek"] - out["orderstock_cost_sek"]
    return out


def add_orderstock_features(panel: pd.DataFrame, root: Path) -> pd.DataFrame:
    out = panel.merge(build_orderstock_monthly(root), on=["ItemKey", "ds"], how="left")
    stock_cols = [c for c in out.columns if c.startswith("orderstock_")]
    for c in stock_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    g = out.sort_values(["ItemKey", "ds"]).groupby("ItemKey", group_keys=False)
    for base in ["orderstock_qty", "orderstock_sales_sek", "orderstock_rows"]:
        if base in out.columns:
            for lag in [1, 3, 6]:
                out[f"{base}_lag_{lag}"] = g[base].shift(lag)
            for w in [3, 6, 12]:
                out[f"{base}_roll_mean_{w}"] = g[base].transform(
                    lambda s: s.shift(1).rolling(w, min_periods=1).mean()
                )
    return out


def build_panel(root: Path, args: argparse.Namespace, extras: bool) -> pd.DataFrame:
    observed = build_monthly_pair_observed(root=root, cutoff_date=args.cutoff_date)
    item_stats = build_item_stats_from_pair_observed(observed)
    eligible = item_stats[(item_stats["n_obs_months"] >= 18) & (item_stats["span_months"] >= 24)].copy()
    observed = observed[observed["ItemKey"].astype(str).isin(set(eligible["ItemKey"].astype(str)))].copy()
    panel = make_full_grid_for_pairs(observed)
    panel = add_time_features_pair(panel)

    macro_path = root / Path(args.macro_csv)
    lag_steps = parse_lag_list(args.macro_lags)
    lead_steps = parse_lead_list(args.macro_leads)
    panel, _ = add_macro_features_to_panel(panel, macro_path, cadence="monthly", lag_steps=lag_steps, lead_steps=lead_steps)

    if extras:
        panel = add_price_features(panel)
        panel = add_extra_intermittency_features(panel)
        panel = add_hierarchical_features(panel)
        panel = add_orderstock_features(panel, root=root)

    present_cat = [c for c in CAT_COLS if c in panel.columns]
    for c in present_cat:
        panel[c] = panel[c].apply(normalize_code_value)
        panel[f"{c}_code"], _ = pd.factorize(panel[c], sort=True)
    return panel


def compute_overall_metrics(scored: pd.DataFrame, horizon_months: int, mode: str) -> pd.DataFrame:
    eval_model = scored.dropna(subset=["y_target"]).copy()
    eval_compare = scored.dropna(subset=["y_target", "pred_baseline_t12"]).copy()
    mae_den_all = float(np.abs(eval_model["y_target"]).mean()) if len(eval_model) else np.nan
    mae_model_all = float(np.abs(eval_model["y_target"] - eval_model["pred_lgbm"]).mean()) if len(eval_model) else np.nan
    mae_den_compare = float(np.abs(eval_compare["y_target"]).mean()) if len(eval_compare) else np.nan
    mae_model_compare = float(np.abs(eval_compare["y_target"] - eval_compare["pred_lgbm"]).mean()) if len(eval_compare) else np.nan
    mae_base_compare = (
        float(np.abs(eval_compare["y_target"] - eval_compare["pred_baseline_t12"]).mean()) if len(eval_compare) else np.nan
    )
    w_base = float(wmape(eval_compare["y_target"], eval_compare["pred_baseline_t12"]) * 100.0) if len(eval_compare) else np.nan
    w_model = float(wmape(eval_compare["y_target"], eval_compare["pred_lgbm"]) * 100.0) if len(eval_compare) else np.nan
    return pd.DataFrame(
        [
            {
                "horizon_months": horizon_months,
                "mode": mode,
                "rows_scored_total": int(len(scored)),
                "rows_with_actual_target": int(len(eval_model)),
                "rows_with_actual_and_baseline": int(len(eval_compare)),
                "wmape_model_all_actual_pct": float(wmape(eval_model["y_target"], eval_model["pred_lgbm"]) * 100.0)
                if len(eval_model)
                else np.nan,
                "mae_model_all_actual": mae_model_all,
                "mae_model_all_actual_pct": (100.0 * mae_model_all / mae_den_all)
                if len(eval_model) and mae_den_all > 0
                else np.nan,
                "rmse_model_all_actual": float(
                    np.sqrt(((eval_model["y_target"] - eval_model["pred_lgbm"]) ** 2).mean())
                )
                if len(eval_model)
                else np.nan,
                "mape_model_all_actual_pct": float(mape_pct(eval_model["y_target"], eval_model["pred_lgbm"]))
                if len(eval_model)
                else np.nan,
                "wmape_baseline_compare_pct": w_base,
                "wmape_model_compare_pct": w_model,
                "mae_baseline_compare": mae_base_compare,
                "mae_model_compare": mae_model_compare,
                "mae_baseline_compare_pct": (100.0 * mae_base_compare / mae_den_compare)
                if len(eval_compare) and mae_den_compare > 0
                else np.nan,
                "mae_model_compare_pct": (100.0 * mae_model_compare / mae_den_compare)
                if len(eval_compare) and mae_den_compare > 0
                else np.nan,
                "model_vs_baseline_improvement_rel_pct": (100.0 * (w_base - w_model) / w_base)
                if pd.notna(w_base) and w_base > 0
                else np.nan,
                "model_vs_baseline_mae_improvement_rel_pct": (100.0 * (mae_base_compare - mae_model_compare) / mae_base_compare)
                if len(eval_compare) and mae_base_compare > 0
                else np.nan,
            }
        ]
    )


def feature_cols(model_df: pd.DataFrame) -> list[str]:
    return [c for c in model_df.columns if c not in EXCLUDE and pd.api.types.is_numeric_dtype(model_df[c])]


def split_train_val_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.arange(n)
    rng.shuffle(idx)
    split = int(len(idx) * 0.8)
    return idx[:split], idx[split:]


def fit_lgbm(train: pd.DataFrame, test: pd.DataFrame, features: list[str], mode_arg: str) -> tuple[np.ndarray, str, pd.DataFrame]:
    cat_feature_cols = [c for c in features if c.endswith("_code")]
    x_train_raw = train[features].copy()
    y_train = train["y_target"].copy()
    x_test_raw = test[features].copy()
    med = x_train_raw.median(numeric_only=True)
    x_train = x_train_raw.fillna(med)
    x_test = x_test_raw.fillna(med)

    tr_idx, va_idx = split_train_val_indices(len(x_train))
    x_tr, y_tr = x_train.iloc[tr_idx], y_train.iloc[tr_idx]
    x_va, y_va = x_train.iloc[va_idx], y_train.iloc[va_idx]
    base_va = train.iloc[va_idx]["pred_baseline_t12"].reset_index(drop=True)
    y_va_r = y_va.reset_index(drop=True)

    candidate_modes = [mode_arg] if mode_arg != "auto" else ["direct_l2", "tweedie", "hurdle_log"]
    mode_rows: list[dict[str, Any]] = []
    mode_iters: dict[str, dict[str, int]] = {}
    for mode in candidate_modes:
        pred_va, iter_info = fit_predict_mode(mode, x_tr, y_tr, x_va, y_va, RANDOM_STATE, cat_feature_cols)
        mode_iters[mode] = iter_info
        pred_va_s = pd.Series(pred_va).reset_index(drop=True)
        mode_rows.append(
            {
                "mode": mode,
                "val_wmape_pct": wmape(y_va_r, pred_va_s) * 100.0,
                "val_wmape_baseline_pct": wmape(y_va_r, base_va) * 100.0,
                "val_mae": float(np.abs(y_va - pred_va).mean()),
                "val_rmse": float(np.sqrt(((y_va - pred_va) ** 2).mean())),
                "val_mape_pct": mape_pct(y_va, pred_va_s),
                **iter_info,
            }
        )
    mode_df = pd.DataFrame(mode_rows).sort_values("val_wmape_pct", ascending=True, na_position="last")
    best_mode = str(mode_df.iloc[0]["mode"])
    trained = train_mode_full(best_mode, x_train, y_train, mode_iters[best_mode], RANDOM_STATE, cat_feature_cols)
    pred = predict_mode(trained, x_test)
    return pred, best_mode, mode_df


def fit_catboost(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, str, pd.DataFrame]:
    cat_cols = [c for c in CAT_COLS if c in train.columns]
    cat_features = [c for c in cat_cols if c not in features]
    cb_features = features + cat_features
    x_train = train[cb_features].copy()
    x_test = test[cb_features].copy()
    for c in cat_features:
        x_train[c] = x_train[c].fillna("UNK").astype(str)
        x_test[c] = x_test[c].fillna("UNK").astype(str)
    y_train = train["y_target"].copy()
    tr_idx, va_idx = split_train_val_indices(len(x_train))
    train_pool = Pool(x_train.iloc[tr_idx], y_train.iloc[tr_idx], cat_features=cat_features)
    val_pool = Pool(x_train.iloc[va_idx], y_train.iloc[va_idx], cat_features=cat_features)
    full_pool = Pool(x_train, y_train, cat_features=cat_features)
    test_pool = Pool(x_test, cat_features=cat_features)

    model_val = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.05,
        depth=8,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=RANDOM_STATE,
        od_type="Iter",
        od_wait=75,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model_val.fit(train_pool, eval_set=val_pool, use_best_model=True)
    best_iter = int(model_val.get_best_iteration() or 300)

    model_full = CatBoostRegressor(
        iterations=max(100, best_iter),
        learning_rate=0.05,
        depth=8,
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model_full.fit(full_pool)
    pred = np.clip(model_full.predict(test_pool), 0, None)
    val_pred = np.clip(model_val.predict(val_pool), 0, None)
    y_va = y_train.iloc[va_idx].reset_index(drop=True)
    base_va = train.iloc[va_idx]["pred_baseline_t12"].reset_index(drop=True)
    mode_df = pd.DataFrame(
        [
            {
                "mode": "catboost_rmse",
                "val_wmape_pct": wmape(y_va, pd.Series(val_pred)) * 100.0,
                "val_wmape_baseline_pct": wmape(y_va, base_va) * 100.0,
                "val_mae": float(np.abs(y_va - val_pred).mean()),
                "val_rmse": float(np.sqrt(((y_va - val_pred) ** 2).mean())),
                "val_mape_pct": mape_pct(y_va, pd.Series(val_pred)),
                "catboost_best_iter": best_iter,
            }
        ]
    )
    return pred, "catboost_rmse", mode_df


def improved_share(scored: pd.DataFrame, group_col: str) -> dict[str, Any]:
    rows = []
    for key, g in scored.groupby(group_col, dropna=False):
        mae_m = float(np.abs(g["y_target"] - g["pred_lgbm"]).mean())
        mae_b = float(np.abs(g["y_target"] - g["pred_baseline_t12"]).mean())
        w_m = float(wmape(g["y_target"], g["pred_lgbm"]) * 100.0)
        w_b = float(wmape(g["y_target"], g["pred_baseline_t12"]) * 100.0)
        rows.append({"key": key, "target_sum": float(g["y_target"].sum()), "mae_m": mae_m, "mae_b": mae_b, "w_m": w_m, "w_b": w_b})
    d = pd.DataFrame(rows)
    return {
        f"{group_col}_groups": int(len(d)),
        f"{group_col}_share_mae_improved_pct": float((d["mae_m"] < d["mae_b"]).mean() * 100.0) if len(d) else np.nan,
        f"{group_col}_share_wmape_improved_pct": float((d["w_m"] < d["w_b"]).mean() * 100.0) if len(d) else np.nan,
        f"{group_col}_target_weighted_share_mae_improved_pct": float(
            100.0 * d.loc[d["mae_m"] < d["mae_b"], "target_sum"].sum() / d["target_sum"].sum()
        )
        if len(d) and d["target_sum"].sum() > 0
        else np.nan,
    }


def write_variant_outputs(out_dir: Path, frames: dict[str, list[pd.DataFrame]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, parts in frames.items():
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out_dir / name, index=False)


def run_variant(name: str, panel: pd.DataFrame, args: argparse.Namespace, model_kind: str, out_base: Path) -> pd.DataFrame:
    variant_dir = out_base / name
    frames: dict[str, list[pd.DataFrame]] = {
        "predictions_all_horizons_oos.csv": [],
        "metrics_overall_oos.csv": [],
        "metrics_item_oos.csv": [],
        "metrics_item_group_oos.csv": [],
        "metrics_customer_oos.csv": [],
        "metrics_customer_group_oos.csv": [],
        "mode_selection_by_horizon_oos.csv": [],
    }
    summary_rows: list[dict[str, Any]] = []
    registry_rows: list[dict[str, Any]] = []
    horizons = sorted({int(x.strip()) for x in args.horizons.split(",") if x.strip()})

    for horizon in horizons:
        t0 = time.perf_counter()
        ph = panel.copy()
        ph["y_target"] = ph.groupby(PAIR_KEYS)["y"].shift(-horizon)
        ph["pred_baseline_t12"] = ph.groupby(PAIR_KEYS)["y"].shift(12 - horizon)
        ph["target_ds"] = ph["ds"] + pd.DateOffset(months=horizon)
        model_df = ph.dropna(subset=["y_target", "pred_baseline_t12"]).copy()
        model_df = model_df[model_df["pair_age_months"] >= int(args.min_history_months)].copy()
        target_months = sorted(pd.to_datetime(model_df["target_ds"]).dropna().unique())
        test_targets = set(pd.to_datetime(target_months[-int(args.test_months) :]))
        min_test_target = min(test_targets)
        train = model_df[model_df["target_ds"] < min_test_target].copy()
        test = model_df[model_df["target_ds"].isin(test_targets)].copy()
        features = feature_cols(model_df)

        if model_kind == "catboost":
            pred, best_mode, mode_df = fit_catboost(train, test, features)
        else:
            pred, best_mode, mode_df = fit_lgbm(train, test, features, args.mode)

        mode_df.insert(0, "horizon_months", horizon)
        frames["mode_selection_by_horizon_oos.csv"].append(mode_df)
        scored = test[PRED_COLS[2:10] + ["y_target", "pred_baseline_t12"]].copy()
        scored.insert(0, "model_mode", best_mode)
        scored.insert(0, "horizon_months", horizon)
        scored["pred_lgbm"] = pred
        scored["has_actual_target"] = scored["y_target"].notna().astype(int)
        scored["is_future_target"] = 0
        scored = scored[PRED_COLS].copy()
        frames["predictions_all_horizons_oos.csv"].append(scored)

        om = compute_overall_metrics(scored, horizon, best_mode)
        om["evaluation_scope"] = "oos_test_set"
        om["test_months"] = int(args.test_months)
        om["min_history_months"] = int(args.min_history_months)
        om["train_max_target_ds"] = min_test_target - pd.DateOffset(months=1)
        om["test_min_target_ds"] = min_test_target
        om["test_max_target_ds"] = max(test_targets)
        frames["metrics_overall_oos.csv"].append(om)

        for file_name, group_col in [
            ("metrics_item_oos.csv", "ItemKey"),
            ("metrics_item_group_oos.csv", "ItemGroupCode"),
            ("metrics_customer_oos.csv", "top_customer_key"),
            ("metrics_customer_group_oos.csv", "top_customer_group_code"),
        ]:
            gm = make_group_metrics(scored, group_col)
            gm["horizon_months"] = horizon
            gm["model_mode"] = best_mode
            gm["evaluation_scope"] = "oos_test_set"
            gm["test_months"] = int(args.test_months)
            frames[file_name].append(gm)

        item_share = improved_share(scored, "ItemKey")
        cust_share = improved_share(scored, "top_customer_key")
        elapsed = time.perf_counter() - t0
        r = om.iloc[0].to_dict()
        r.update(item_share)
        r.update(cust_share)
        r.update({"variant": name, "runtime_sec": elapsed, "feature_count": len(features)})
        summary_rows.append(r)
        registry_rows.append(
            {
                "horizon_months": horizon,
                "selected_mode": best_mode,
                "candidate_modes": args.mode if model_kind == "catboost" else ("direct_l2,tweedie,hurdle_log" if args.mode == "auto" else args.mode),
                "train_rows": int(len(train)),
                "scored_rows_total": int(len(scored)),
                "items": int(scored["ItemKey"].nunique()),
                "pairs": int(scored.groupby(PAIR_KEYS).ngroups),
                "feature_count": int(len(features)),
                "macro_enabled": 1,
                "macro_csv": args.macro_csv,
                "macro_lags": args.macro_lags,
                "macro_leads": args.macro_leads,
                "test_months": int(args.test_months),
                "min_history_months": int(args.min_history_months),
                "includes_raw_y_feature": int("y" in features),
                "grain": "item_customer_month",
            }
        )
        print(
            f"[{name} h{horizon}] mode={best_mode} rows={len(scored):,} features={len(features)} "
            f"wmape={r['wmape_model_compare_pct']:.3f} baseline={r['wmape_baseline_compare_pct']:.3f} "
            f"items_impr={r['ItemKey_share_mae_improved_pct']:.1f}% customers_impr={r['top_customer_key_share_mae_improved_pct']:.1f}% "
            f"runtime={elapsed:.1f}s"
        )

    write_variant_outputs(variant_dir, frames)
    pd.DataFrame(registry_rows).to_csv(variant_dir / "model_registry.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(variant_dir / "experiment_summary_by_horizon.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", default="1,3,6,9")
    parser.add_argument("--mode", default="auto", choices=["auto", "direct_l2", "tweedie", "hurdle_log"])
    parser.add_argument("--test-months", type=int, default=12)
    parser.add_argument("--min-history-months", type=int, default=12)
    parser.add_argument("--macro-csv", default="crawler_tradingeconomics/output_oneoff_sweden_ea.csv")
    parser.add_argument("--macro-lags", default="1,2,3,6")
    parser.add_argument("--macro-leads", default="1,2,3,6,9")
    parser.add_argument("--cutoff-date", default="2026-03-31")
    parser.add_argument("--output-dir", default="data/tmp/feature_catboost_oos_test/output")
    args = parser.parse_args()

    out_base = ROOT / Path(args.output_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    print(f"Writing outputs to {out_base}")
    print("Building control panel...")
    panel_control = build_panel(ROOT, args, extras=False)
    print("Building feature 1-4 panel...")
    panel_extra = build_panel(ROOT, args, extras=True)

    summaries = [
        run_variant("lgbm_prod_control", panel_control, args, "lgbm", out_base),
        run_variant("lgbm_features_1_2_3_4", panel_extra, args, "lgbm", out_base),
        run_variant("catboost_features_1_2_3_4", panel_extra, args, "catboost", out_base),
    ]
    all_summary = pd.concat(summaries, ignore_index=True)
    all_summary.to_csv(out_base / "all_variants_summary_by_horizon.csv", index=False)
    total = (
        all_summary.groupby("variant", as_index=False)
        .agg(
            wmape_model_compare_pct_mean=("wmape_model_compare_pct", "mean"),
            wmape_baseline_compare_pct_mean=("wmape_baseline_compare_pct", "mean"),
            mae_model_compare_pct_mean=("mae_model_compare_pct", "mean"),
            mae_baseline_compare_pct_mean=("mae_baseline_compare_pct", "mean"),
            model_vs_baseline_improvement_rel_pct_mean=("model_vs_baseline_improvement_rel_pct", "mean"),
            item_share_mae_improved_pct_mean=("ItemKey_share_mae_improved_pct", "mean"),
            customer_share_mae_improved_pct_mean=("top_customer_key_share_mae_improved_pct", "mean"),
            feature_count_mean=("feature_count", "mean"),
            runtime_sec_total=("runtime_sec", "sum"),
        )
        .sort_values("wmape_model_compare_pct_mean")
    )
    total.to_csv(out_base / "all_variants_summary_total.csv", index=False)
    print("\nTOTAL SUMMARY")
    print(total.to_string(index=False))


if __name__ == "__main__":
    main()
