from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODULES = Path(__file__).resolve().parent
NO_STOCK = LOCAL_MODULES
CATBOOST_TEST = LOCAL_MODULES
THIS_DIR = LOCAL_MODULES
for p in [NO_STOCK, CATBOOST_TEST, THIS_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(LOCAL_MODULES) not in sys.path:
    sys.path.insert(0, str(LOCAL_MODULES))

from run_feature_catboost_oos import (  # noqa: E402
    PRED_COLS,
    RANDOM_STATE,
    fit_predict_mode,
    predict_mode,
    train_mode_full,
    wmape,
)
from run_no_orderstock_fs_oos import (  # noqa: E402
    Args,
    add_features_1_2_3,
    build_base_panel,
    feature_cols,
    light_feature_selection,
)
from run_segmented_routing import (  # noqa: E402
    MIN_SEGMENT_ABS_ACTUAL,
    MIN_SEGMENT_ROWS,
    bucket_by_quantile,
    profile,
    improvement_shares,
    metrics_for_pred,
)


OUT = ROOT / "prod_pipeline" / "output" / "routing_cv" / "more_candidates_random_cv_output"
PAIR_KEYS = ["ItemKey", "top_customer_key"]
MODES = ["direct_l2", "tweedie", "hurdle_log"]
VARIANTS = ["prod", "features123", "features123_fs"]


def build_segments_from_panel(panel: pd.DataFrame) -> pd.DataFrame:
    actuals = panel[
        [
            "ItemKey",
            "top_customer_key",
            "ds",
            "y",
        ]
    ].copy()
    actuals["ds"] = pd.to_datetime(actuals["ds"], errors="coerce")
    actuals["y"] = pd.to_numeric(actuals["y"], errors="coerce").fillna(0.0)
    actuals = actuals[actuals["ds"] <= pd.Timestamp("2025-03-01")].copy()

    item = profile(actuals, ["ItemKey"], "item")
    cust = profile(actuals, ["top_customer_key"], "customer")
    pair = profile(actuals, ["ItemKey", "top_customer_key"], "pair")
    seg = pair.merge(item, on="ItemKey", how="left").merge(cust, on="top_customer_key", how="left")
    for c in [
        "item_volume_bucket",
        "item_demand_type",
        "item_history_bucket",
        "customer_volume_bucket",
        "pair_volume_bucket",
        "pair_demand_type",
        "pair_history_bucket",
    ]:
        seg[c] = seg[c].fillna("unknown").astype(str)

    seg["segment_item"] = seg["item_volume_bucket"] + "|" + seg["item_demand_type"]
    seg["segment_pair"] = seg["pair_volume_bucket"] + "|" + seg["pair_demand_type"] + "|" + seg["pair_history_bucket"]
    seg["segment_item_customer"] = (
        seg["item_volume_bucket"]
        + "|"
        + seg["item_demand_type"]
        + "|cust_"
        + seg["customer_volume_bucket"]
        + "|pair_"
        + seg["pair_demand_type"]
    )
    keep = [
        "ItemKey",
        "top_customer_key",
        "segment_item",
        "segment_pair",
        "segment_item_customer",
        "item_volume_bucket",
        "item_demand_type",
        "customer_volume_bucket",
        "pair_volume_bucket",
        "pair_demand_type",
    ]
    return seg[keep].copy()


def split_train_val_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.arange(n)
    rng.shuffle(idx)
    split = int(len(idx) * 0.8)
    return idx[:split], idx[split:]


def safe_candidate_name(variant: str, mode: str) -> str:
    return f"{variant}_{mode}".replace("-", "_")


def prepare_horizon(panel: pd.DataFrame, horizon: int, args: Args) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    return train, test


def fit_variant_modes(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    variant: str,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

    val_scored = train.iloc[va_idx][PRED_COLS[2:10] + ["y_target", "pred_baseline_t12"]].copy()
    test_scored = test[PRED_COLS[2:10] + ["y_target", "pred_baseline_t12"]].copy()
    mode_rows: list[dict[str, Any]] = []

    for mode in MODES:
        candidate = safe_candidate_name(variant, mode)
        pred_va, iter_info = fit_predict_mode(mode, x_tr, y_tr, x_va, y_va, RANDOM_STATE, cat_feature_cols)
        trained = train_mode_full(mode, x_train, y_train, iter_info, RANDOM_STATE, cat_feature_cols)
        pred_test = predict_mode(trained, x_test)
        val_scored[f"pred_{candidate}"] = pred_va
        test_scored[f"pred_{candidate}"] = pred_test
        mode_rows.append(
            {
                "horizon_months": horizon,
                "variant": variant,
                "mode": mode,
                "candidate": candidate,
                "val_wmape_pct": wmape(y_va_r, pd.Series(pred_va).reset_index(drop=True)) * 100.0,
                "val_wmape_baseline_pct": wmape(y_va_r, base_va) * 100.0,
                "val_mae": float(np.abs(y_va - pred_va).mean()),
                "val_rmse": float(np.sqrt(((y_va - pred_va) ** 2).mean())),
                "feature_count": len(features),
                **iter_info,
            }
        )
    return val_scored, test_scored, pd.DataFrame(mode_rows)


def combine_parts(parts: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    keys = [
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
    ]
    out: pd.DataFrame | None = None
    for df in parts.values():
        pred_cols = [c for c in df.columns if c.startswith("pred_") and c != "pred_baseline_t12"]
        d = df[keys + pred_cols].copy()
        if out is None:
            out = d
        else:
            out = out.merge(d, on=keys, how="inner")
    assert out is not None
    out.insert(0, "horizon_months", horizon)
    out["abs_actual"] = out["y_target"].abs()
    out["abs_err_baseline"] = (out["y_target"] - out["pred_baseline_t12"]).abs()
    return out


def candidate_score(df: pd.DataFrame, pred_col: str, objective: str, global_best_wmape: float) -> float:
    m = metrics_for_pred(df, pred_col)
    if objective == "wmape":
        return m["wmape_model_pct"]

    row_win = float(((df["y_target"] - df[pred_col]).abs() < df["abs_err_baseline"]).mean() * 100.0)
    pair_rows = []
    for _, g in df.groupby(PAIR_KEYS, dropna=False):
        model_mae = float((g["y_target"] - g[pred_col]).abs().mean())
        base_mae = float(g["abs_err_baseline"].mean())
        pair_rows.append(model_mae < base_mae)
    pair_win = float(np.mean(pair_rows) * 100.0) if pair_rows else 0.0

    if objective == "balanced_v1":
        return m["wmape_model_pct"] - 0.05 * row_win + 0.01 * max(0.0, m["wmape_model_pct"] - global_best_wmape)
    if objective == "balanced_pair_win":
        return m["wmape_model_pct"] - 0.03 * row_win - 0.04 * pair_win + 0.02 * max(
            0.0, m["wmape_model_pct"] - global_best_wmape
        )
    if objective == "pair_win_soft":
        return m["wmape_model_pct"] - 0.08 * pair_win + 0.04 * max(0.0, m["wmape_model_pct"] - global_best_wmape)
    raise ValueError(f"Unsupported objective: {objective}")


def select_map(valid: pd.DataFrame, segment_col: str, candidate_cols: list[str], objective: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for h, gh in valid.groupby("horizon_months", dropna=False):
        global_wmape_scores = {c: metrics_for_pred(gh, c)["wmape_model_pct"] for c in candidate_cols}
        global_best_wmape = min(global_wmape_scores.values())
        global_scores = {c: candidate_score(gh, c, objective, global_best_wmape) for c in candidate_cols}
        global_best = min(global_scores, key=global_scores.get)
        rows.append(
            {
                "horizon_months": h,
                segment_col: "__GLOBAL__",
                "selected_pred_col": global_best,
                "selection_scope": "global_fallback",
            }
        )
        for seg, g in gh.groupby(segment_col, dropna=False):
            if len(g) < MIN_SEGMENT_ROWS or float(g["abs_actual"].sum()) < MIN_SEGMENT_ABS_ACTUAL:
                best = global_best
                scope = "fallback_low_support"
            else:
                scores = {c: candidate_score(g, c, objective, global_best_wmape) for c in candidate_cols}
                best = min(scores, key=scores.get)
                scope = "segment"
            vm = metrics_for_pred(g, best)
            rows.append(
                {
                    "horizon_months": h,
                    segment_col: seg,
                    "selected_pred_col": best,
                    "selection_scope": scope,
                    "validation_rows": len(g),
                    "validation_abs_actual_sum": float(g["abs_actual"].sum()),
                    "validation_wmape_model_pct": vm["wmape_model_pct"],
                    "validation_wmape_baseline_pct": vm["wmape_baseline_pct"],
                }
            )
    return pd.DataFrame(rows)


def apply_strategy(
    test: pd.DataFrame,
    mapping: pd.DataFrame,
    segment_col: str,
    strategy_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    local = mapping[mapping[segment_col] != "__GLOBAL__"].copy()
    global_map = mapping[mapping[segment_col] == "__GLOBAL__"][["horizon_months", "selected_pred_col"]].rename(
        columns={"selected_pred_col": "global_selected_pred_col"}
    )
    out = test.merge(
        local[["horizon_months", segment_col, "selected_pred_col", "selection_scope"]],
        on=["horizon_months", segment_col],
        how="left",
    )
    out = out.merge(global_map, on="horizon_months", how="left")
    out["selected_pred_col"] = out["selected_pred_col"].fillna(out["global_selected_pred_col"])
    out["selection_scope"] = out["selection_scope"].fillna("global_fallback_missing_segment")
    pred_cols = [c for c in test.columns if c.startswith("pred_") and c != "pred_baseline_t12"]
    pred_matrix = out[pred_cols]
    row_idx = np.arange(len(out))
    col_idx = pred_matrix.columns.get_indexer(out["selected_pred_col"])
    out["pred_segmented"] = pred_matrix.to_numpy()[row_idx, col_idx]
    out["selected_model"] = out["selected_pred_col"].str.replace("pred_", "", regex=False)
    m = metrics_for_pred(out, "pred_segmented")
    m.update(improvement_shares(out, "pred_segmented"))
    m["strategy"] = strategy_name
    m["segment_col"] = segment_col
    m["n_selected_models"] = int(out["selected_model"].nunique())
    return out, m


def evaluate_candidates(valid: pd.DataFrame, test: pd.DataFrame, candidate_cols: list[str]) -> pd.DataFrame:
    rows = []
    for split_name, data in [("validation", valid), ("test", test)]:
        for pred_col in candidate_cols:
            m = metrics_for_pred(data, pred_col)
            m.update(improvement_shares(data, pred_col))
            m.update({"split": split_name, "strategy": pred_col.replace("pred_", ""), "segment_col": "none"})
            rows.append(m)
    return pd.DataFrame(rows)


def per_horizon_metrics(df: pd.DataFrame, pred_col: str, strategy: str) -> pd.DataFrame:
    rows = []
    for h, g in df.groupby("horizon_months", dropna=False):
        m = metrics_for_pred(g, pred_col)
        m.update(improvement_shares(g, pred_col))
        m["strategy"] = strategy
        m["horizon_months"] = h
        rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    args = Args()
    print("Building panels...")
    panel_prod = build_base_panel(ROOT, args)
    panel_123 = add_features_1_2_3(panel_prod)
    panels = {"prod": panel_prod, "features123": panel_123, "features123_fs": panel_123}
    segments = build_segments_from_panel(panel_prod)

    all_val: list[pd.DataFrame] = []
    all_test: list[pd.DataFrame] = []
    mode_rows: list[pd.DataFrame] = []
    for horizon in [1, 3, 6, 9]:
        val_parts: dict[str, pd.DataFrame] = {}
        test_parts: dict[str, pd.DataFrame] = {}
        for variant, panel in panels.items():
            train, test = prepare_horizon(panel, horizon, args)
            features_all = feature_cols(train)
            if variant == "features123_fs":
                features, fs_meta = light_feature_selection(train, features_all)
            else:
                features, fs_meta = features_all, {}
            val_scored, test_scored, mode_df = fit_variant_modes(train, test, features, variant, horizon)
            for k, v in fs_meta.items():
                mode_df[k] = v
            val_parts[variant] = val_scored
            test_parts[variant] = test_scored
            mode_rows.append(mode_df)
            best_row = mode_df.sort_values("val_wmape_pct").iloc[0]
            print(
                f"[h{horizon} {variant}] best_val={best_row['mode']} "
                f"wmape={best_row['val_wmape_pct']:.3f} features={len(features)}"
            )
        all_val.append(combine_parts(val_parts, horizon))
        all_test.append(combine_parts(test_parts, horizon))

    valid = pd.concat(all_val, ignore_index=True)
    test = pd.concat(all_test, ignore_index=True)
    valid = valid.merge(segments, on=PAIR_KEYS, how="left")
    test = test.merge(segments, on=PAIR_KEYS, how="left")
    for c in ["segment_item", "segment_pair", "segment_item_customer"]:
        valid[c] = valid[c].fillna("unknown").astype(str)
        test[c] = test[c].fillna("unknown").astype(str)

    candidate_cols = [c for c in test.columns if c.startswith("pred_") and c != "pred_baseline_t12"]
    pd.concat(mode_rows, ignore_index=True).to_csv(OUT / "mode_candidate_validation_random_cv.csv", index=False)
    evaluate_candidates(valid, test, candidate_cols).to_csv(OUT / "raw_candidate_metrics_validation_and_oos.csv", index=False)

    strategies = [
        ("mode_wmape_item", "segment_item", "wmape"),
        ("mode_wmape_pair", "segment_pair", "wmape"),
        ("mode_balanced_v1_pair", "segment_pair", "balanced_v1"),
        ("mode_balanced_pair_win_pair", "segment_pair", "balanced_pair_win"),
        ("mode_pair_win_soft_pair", "segment_pair", "pair_win_soft"),
        ("mode_balanced_v1_item_customer", "segment_item_customer", "balanced_v1"),
    ]

    summary_rows: list[dict[str, Any]] = []
    maps: list[pd.DataFrame] = []
    pred_exports: list[pd.DataFrame] = []
    horizon_rows: list[pd.DataFrame] = []
    for strategy_name, segment_col, objective in strategies:
        mapping = select_map(valid, segment_col, candidate_cols, objective)
        mapping["strategy"] = strategy_name
        mapping["objective"] = objective
        routed, metrics = apply_strategy(test, mapping, segment_col, strategy_name)
        routed["strategy"] = strategy_name
        summary_rows.append(metrics)
        maps.append(mapping)
        horizon_rows.append(per_horizon_metrics(routed, "pred_segmented", strategy_name))
        pred_exports.append(
            routed[
                [
                    "strategy",
                    "horizon_months",
                    "ItemKey",
                    "ItemGroupCode",
                    "top_customer_key",
                    "top_customer_group_code",
                    "target_ds",
                    "y_target",
                    "pred_baseline_t12",
                    "pred_segmented",
                    "selected_model",
                    "selected_pred_col",
                    "segment_item",
                    "segment_pair",
                    "segment_item_customer",
                ]
            ].copy()
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["wmape_model_pct", "customer_share_mae_improved_pct"], ascending=[True, False]
    )
    summary.to_csv(OUT / "segmented_strategy_metrics_oos_more_candidates.csv", index=False)
    pd.concat(horizon_rows, ignore_index=True).to_csv(OUT / "segmented_strategy_metrics_by_horizon_oos.csv", index=False)
    pd.concat(maps, ignore_index=True).to_csv(OUT / "segment_selection_map_more_candidates.csv", index=False)
    pd.concat(pred_exports, ignore_index=True).to_csv(OUT / "segmented_predictions_oos_more_candidates.csv", index=False)

    print("\nTOP RAW CANDIDATES OOS")
    raw = pd.read_csv(OUT / "raw_candidate_metrics_validation_and_oos.csv")
    print(
        raw[raw["split"] == "test"]
        .sort_values(["wmape_model_pct", "customer_share_mae_improved_pct"], ascending=[True, False])
        .head(15)
        .to_string(index=False)
    )
    print("\nSEGMENTED STRATEGIES OOS")
    print(summary.to_string(index=False))
    print(f"\nWrote outputs to: {OUT}")


if __name__ == "__main__":
    main()
