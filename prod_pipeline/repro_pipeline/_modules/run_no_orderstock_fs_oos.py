from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODULES = Path(__file__).resolve().parent
PREV = LOCAL_MODULES
if str(PREV) not in sys.path:
    sys.path.insert(0, str(PREV))
if str(LOCAL_MODULES) not in sys.path:
    sys.path.insert(0, str(LOCAL_MODULES))

from run_feature_catboost_oos import (  # noqa: E402
    CAT_COLS,
    EXCLUDE,
    RANDOM_STATE,
    add_extra_intermittency_features,
    add_hierarchical_features,
    add_macro_features_to_panel,
    add_price_features,
    add_time_features_pair,
    build_item_stats_from_pair_observed,
    build_monthly_pair_observed,
    compute_overall_metrics,
    feature_cols,
    fit_lgbm,
    improved_share,
    make_full_grid_for_pairs,
    make_group_metrics,
    normalize_code_value,
    parse_lag_list,
    parse_lead_list,
    pd,
    time,
    write_variant_outputs,
)


PAIR_KEYS = ["ItemKey", "top_customer_key"]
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


class Args:
    horizons = "1,3,6,9"
    mode = "auto"
    test_months = 12
    min_history_months = 12
    macro_csv = "crawler_tradingeconomics/output_oneoff_sweden_ea.csv"
    macro_lags = "1,2,3,6"
    macro_leads = "1,2,3,6,9"
    cutoff_date = "2026-03-31"


def build_base_panel(root: Path, args: Args) -> pd.DataFrame:
    observed = build_monthly_pair_observed(root=root, cutoff_date=args.cutoff_date)
    item_stats = build_item_stats_from_pair_observed(observed)
    eligible = item_stats[(item_stats["n_obs_months"] >= 18) & (item_stats["span_months"] >= 24)].copy()
    observed = observed[observed["ItemKey"].astype(str).isin(set(eligible["ItemKey"].astype(str)))].copy()
    panel = make_full_grid_for_pairs(observed)
    panel = add_time_features_pair(panel)

    macro_path = root / Path(args.macro_csv)
    panel, _ = add_macro_features_to_panel(
        panel,
        macro_path,
        cadence="monthly",
        lag_steps=parse_lag_list(args.macro_lags),
        lead_steps=parse_lead_list(args.macro_leads),
    )
    return encode_categories(panel)


def encode_categories(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    present_cat = [c for c in CAT_COLS if c in out.columns]
    for c in present_cat:
        out[c] = out[c].apply(normalize_code_value)
        out[f"{c}_code"], _ = pd.factorize(out[c], sort=True)
    return out


def add_features_1_2_3(panel: pd.DataFrame) -> pd.DataFrame:
    # Remove existing factorized helper columns before adding more numeric columns, then re-encode once.
    # Keep source dimension columns such as ItemGroupCode/top_customer_group_code.
    encoded_helpers = [c for c in panel.columns if c.endswith("_code") and c not in CAT_COLS]
    raw = panel.drop(columns=encoded_helpers, errors="ignore")
    raw = add_price_features(raw)
    raw = add_extra_intermittency_features(raw)
    raw = add_hierarchical_features(raw)
    return encode_categories(raw)


def light_feature_selection(
    train_df: pd.DataFrame,
    all_features: list[str],
    y_col: str = "y_target",
    max_numeric_keep: int = 90,
    corr_sample_rows: int = 140000,
) -> tuple[list[str], dict[str, Any]]:
    cat_features = [c for c in all_features if c.endswith("_code")]
    numeric_features = [c for c in all_features if c not in cat_features]
    filtered: list[str] = []
    for col in numeric_features:
        s = train_df[col]
        if int(s.notna().sum()) < max(200, int(0.01 * len(train_df))):
            continue
        if int(s.nunique(dropna=True)) <= 1:
            continue
        filtered.append(col)

    if len(train_df) > corr_sample_rows:
        sample = train_df.sample(corr_sample_rows, random_state=RANDOM_STATE)
    else:
        sample = train_df
    y = sample[y_col]
    scores: dict[str, float] = {}
    for col in filtered:
        x = sample[col]
        mask = x.notna() & y.notna()
        if int(mask.sum()) < 200:
            scores[col] = 0.0
            continue
        corr = x[mask].corr(y[mask], method="spearman")
        scores[col] = 0.0 if pd.isna(corr) else abs(float(corr))

    protected = {
        "pred_baseline_t12",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_6",
        "lag_9",
        "lag_12",
        "roll_mean_3",
        "roll_mean_6",
        "roll_mean_12",
        "roll_std_3",
        "roll_std_6",
        "roll_std_12",
        "roll_nz_rate_3",
        "roll_nz_rate_6",
        "roll_nz_rate_12",
        "price_pct_change_lag_1",
        "price_pct_change_lag_2",
        "price_pct_change_lag_3",
        "price_pct_change_lag_6",
        "price_pct_change_lag_9",
        "price_pct_change_lag_12",
        "price_pct_change_roll_mean_3",
        "price_pct_change_roll_mean_6",
        "price_pct_change_roll_mean_12",
        "price_yoy_pct_change_lag_1",
        "months_since_prev_purchase",
        "nz_count_12",
        "demand_cv_12",
        "item_group_roll_mean_6",
        "customer_group_roll_mean_6",
        "item_customer_group_roll_mean_6",
    }
    ranked = sorted(filtered, key=lambda c: scores.get(c, 0.0), reverse=True)
    keep_set = set(cat_features + [c for c in filtered if c in protected] + ranked[:max_numeric_keep])
    selected = [c for c in all_features if c in keep_set]
    return selected, {
        "feature_count_before_fs": len(all_features),
        "feature_count_after_fs": len(selected),
        "numeric_features_after_fs": len([c for c in selected if not c.endswith("_code")]),
    }


def run_variant(
    name: str,
    panel: pd.DataFrame,
    args: Args,
    out_base: Path,
    use_fs: bool,
) -> pd.DataFrame:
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

    for horizon in [int(x) for x in args.horizons.split(",")]:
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

        features_all = feature_cols(model_df)
        fs_meta: dict[str, Any] = {}
        if use_fs:
            features, fs_meta = light_feature_selection(train, features_all)
        else:
            features = features_all

        pred, best_mode, mode_df = fit_lgbm(train, test, features, args.mode)
        mode_df.insert(0, "horizon_months", horizon)
        for k, v in fs_meta.items():
            mode_df[k] = v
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

        r = om.iloc[0].to_dict()
        r.update(improved_share(scored, "ItemKey"))
        r.update(improved_share(scored, "top_customer_key"))
        r.update(
            {
                "variant": name,
                "runtime_sec": time.perf_counter() - t0,
                "feature_count": len(features),
                **fs_meta,
            }
        )
        summary_rows.append(r)
        registry_rows.append(
            {
                "horizon_months": horizon,
                "selected_mode": best_mode,
                "candidate_modes": "direct_l2,tweedie,hurdle_log" if args.mode == "auto" else args.mode,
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
                **fs_meta,
            }
        )
        print(
            f"[{name} h{horizon}] mode={best_mode} rows={len(scored):,} features={len(features)} "
            f"wmape={r['wmape_model_compare_pct']:.3f} baseline={r['wmape_baseline_compare_pct']:.3f} "
            f"items={r['ItemKey_share_mae_improved_pct']:.1f}% customers={r['top_customer_key_share_mae_improved_pct']:.1f}% "
            f"runtime={r['runtime_sec']:.1f}s"
        )

    write_variant_outputs(variant_dir, frames)
    pd.DataFrame(registry_rows).to_csv(variant_dir / "model_registry.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(variant_dir / "experiment_summary_by_horizon.csv", index=False)
    return summary


def postprocess_variant(vdir: Path) -> None:
    preds = pd.read_csv(vdir / "predictions_all_horizons_oos.csv", low_memory=False)
    for c in ["y_target", "pred_baseline_t12", "pred_lgbm"]:
        preds[c] = pd.to_numeric(preds[c], errors="coerce")
    preds["abs_err_model"] = (preds["y_target"] - preds["pred_lgbm"]).abs()
    preds["abs_err_baseline"] = (preds["y_target"] - preds["pred_baseline_t12"]).abs()
    preds["abs_actual"] = preds["y_target"].abs()
    pair = (
        preds.groupby(["horizon_months", "ItemKey", "top_customer_key"], as_index=False)
        .agg(
            y_target=("y_target", "sum"),
            pred_baseline_t12=("pred_baseline_t12", "sum"),
            pred_lgbm=("pred_lgbm", "sum"),
            rows_aggregated=("y_target", "size"),
            n_target_months=("target_ds", "nunique"),
            abs_err_model=("abs_err_model", "sum"),
            abs_err_baseline=("abs_err_baseline", "sum"),
            abs_actual=("abs_actual", "sum"),
        )
    )
    pair["wmape_model_pct_pair"] = np.where(pair["abs_actual"] > 0, pair["abs_err_model"] / pair["abs_actual"] * 100, np.nan)
    pair["wmape_baseline_pct_pair"] = np.where(
        pair["abs_actual"] > 0, pair["abs_err_baseline"] / pair["abs_actual"] * 100, np.nan
    )
    pair.to_csv(vdir / "metrics_item_customer_month_oos.csv", index=False)


def main() -> None:
    args = Args()
    out_base = ROOT / "data" / "tmp" / "feature_no_orderstock_fs_oos_test" / "output"
    out_base.mkdir(parents=True, exist_ok=True)
    print(f"Writing outputs to {out_base}")
    print("Building base panel...")
    panel_control = build_base_panel(ROOT, args)
    print("Building price + intermittency + hierarchy panel...")
    panel_123 = add_features_1_2_3(panel_control)

    control_summary_path = out_base / "lgbm_prod_control" / "experiment_summary_by_horizon.csv"
    if control_summary_path.exists():
        print("Reusing existing lgbm_prod_control output.")
        control_summary = pd.read_csv(control_summary_path, low_memory=False)
    else:
        control_summary = run_variant("lgbm_prod_control", panel_control, args, out_base, use_fs=False)

    summaries = [
        control_summary,
        run_variant("lgbm_features_1_2_3_no_orderstock", panel_123, args, out_base, use_fs=False),
        run_variant("lgbm_features_1_2_3_feature_selection", panel_123, args, out_base, use_fs=True),
    ]
    for d in [p for p in out_base.iterdir() if p.is_dir()]:
        postprocess_variant(d)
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
