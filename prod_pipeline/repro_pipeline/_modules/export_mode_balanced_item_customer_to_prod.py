from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODULES = Path(__file__).resolve().parent
ML_TEST = LOCAL_MODULES
NO_STOCK = LOCAL_MODULES
CATBOOST_TEST = LOCAL_MODULES
THIS_DIR = LOCAL_MODULES

for p in [ML_TEST, NO_STOCK, CATBOOST_TEST, THIS_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if str(LOCAL_MODULES) not in sys.path:
    sys.path.insert(0, str(LOCAL_MODULES))

from monthly_customer_grain import PAIR_KEYS, add_alias_columns, export_scored_predictions  # noqa: E402
from run_feature_catboost_oos import RANDOM_STATE, predict_mode, train_mode_full  # noqa: E402
from run_no_orderstock_fs_oos import (  # noqa: E402
    Args,
    add_features_1_2_3,
    build_base_panel,
    feature_cols,
    light_feature_selection,
)
from run_segmented_routing import profile  # noqa: E402


PROD_DIR = ROOT / "data" / "prod" / "global_panel_monthly"
RANDOM_CV_OUT = ROOT / "prod_pipeline" / "output" / "routing_cv" / "more_candidates_random_cv_output"
EXPORT_OUT = ROOT / "prod_pipeline" / "output" / "base_forecast" / "module_export"
STRATEGY = "mode_balanced_v1_item_customer"
SEGMENT_COL = "segment_item_customer"
VARIANTS = ["prod", "features123", "features123_fs"]
MODES = ["direct_l2", "tweedie", "hurdle_log"]
PREDICTIONS_FILE = "predictions_all_horizons.csv"
OOS_FILE = "predictions_all_horizons_oos_current_routed.csv"
METRICS_FILE = "metrics_item_customer_month_oos.csv"
ACTUALS_FILE = "actuals_monthly.csv"


def candidate_name(variant: str, mode: str) -> str:
    return f"{variant}_{mode}".replace("-", "_")


def build_segments_from_panel(panel: pd.DataFrame) -> pd.DataFrame:
    actuals = panel[["ItemKey", "top_customer_key", "ds", "y"]].copy()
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


def _iter_info(row: pd.Series) -> dict[str, int]:
    out: dict[str, int] = {}
    for col in ["direct_best_iter", "tweedie_best_iter", "hurdle_occ_best_iter", "hurdle_size_best_iter"]:
        value = row.get(col)
        if pd.notna(value):
            out[col] = int(value)
    return out


def _load_candidate_plan() -> dict[tuple[int, str, str], dict[str, int]]:
    path = RANDOM_CV_OUT / "mode_candidate_validation_random_cv.csv"
    modes = pd.read_csv(path)
    plan: dict[tuple[int, str, str], dict[str, int]] = {}
    for _, row in modes.iterrows():
        plan[(int(row["horizon_months"]), str(row["variant"]), str(row["mode"]))] = _iter_info(row)
    return plan


def _prepare_horizon(panel: pd.DataFrame, horizon: int, args: Args) -> tuple[pd.DataFrame, pd.DataFrame]:
    ph = panel.copy()
    ph["y_target"] = ph.groupby(PAIR_KEYS)["y"].shift(-horizon)
    ph["pred_baseline_t12"] = ph.groupby(PAIR_KEYS)["y"].shift(12 - horizon)
    ph["target_ds"] = ph["ds"] + pd.DateOffset(months=horizon)
    ph["is_warmup_row"] = (ph["pair_age_months"] < int(args.min_history_months)).astype(int)

    model_df = ph.dropna(subset=["y_target", "pred_baseline_t12"]).copy()
    model_df = model_df[model_df["pair_age_months"] >= int(args.min_history_months)].copy()
    if model_df.empty:
        raise RuntimeError(f"No model rows for horizon {horizon}.")
    return ph, model_df


def _features_for_variant(model_df: pd.DataFrame, variant: str) -> list[str]:
    features_all = feature_cols(model_df)
    if variant == "features123_fs":
        features, _ = light_feature_selection(model_df, features_all)
        return features
    return features_all


def _fit_predict_candidate(
    panel: pd.DataFrame,
    horizon: int,
    args: Args,
    variant: str,
    mode: str,
    iter_info: dict[str, int],
) -> pd.DataFrame:
    ph, model_df = _prepare_horizon(panel, horizon, args)
    features = _features_for_variant(model_df, variant)
    cat_feature_cols = [c for c in features if c.endswith("_code")]

    x_train_raw = model_df[features].copy()
    y_train = model_df["y_target"].copy()
    med = x_train_raw.median(numeric_only=True)
    x_train = x_train_raw.fillna(med)

    trained = train_mode_full(
        mode=mode,
        X_train=x_train,
        y_train=y_train,
        iter_info=iter_info,
        seed=RANDOM_STATE,
        cat_feature_cols=cat_feature_cols,
    )
    pred_col = f"pred_{candidate_name(variant, mode)}"
    ph[pred_col] = predict_mode(trained, ph[features].fillna(med))
    return ph


def _load_strategy_map() -> pd.DataFrame:
    path = RANDOM_CV_OUT / "segment_selection_map_more_candidates.csv"
    mapping = pd.read_csv(path)
    mapping = mapping[mapping["strategy"].astype(str) == STRATEGY].copy()
    if mapping.empty:
        raise RuntimeError(f"No rows for strategy {STRATEGY} in {path}.")
    mapping["horizon_months"] = pd.to_numeric(mapping["horizon_months"], errors="coerce").astype("Int64")
    mapping[SEGMENT_COL] = mapping[SEGMENT_COL].fillna("").astype(str)
    return mapping


def _apply_route(df: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    local = mapping[mapping[SEGMENT_COL] != "__GLOBAL__"].copy()
    global_map = mapping[mapping[SEGMENT_COL] == "__GLOBAL__"][["horizon_months", "selected_pred_col"]].rename(
        columns={"selected_pred_col": "global_selected_pred_col"}
    )
    meta_cols = [
        "horizon_months",
        SEGMENT_COL,
        "selected_pred_col",
        "selection_scope",
        "validation_rows",
        "validation_abs_actual_sum",
        "validation_wmape_model_pct",
        "validation_wmape_baseline_pct",
    ]
    routed = df.merge(local[[c for c in meta_cols if c in local.columns]], on=["horizon_months", SEGMENT_COL], how="left")
    routed = routed.merge(global_map, on="horizon_months", how="left")
    routed["selected_pred_col"] = routed["selected_pred_col"].fillna(routed["global_selected_pred_col"])
    routed["selection_scope"] = routed["selection_scope"].fillna("global_fallback_missing_segment")
    routed["selected_model"] = routed["selected_pred_col"].str.replace("pred_", "", regex=False)

    pred_cols = [f"pred_{candidate_name(v, m)}" for v in VARIANTS for m in MODES]
    pred_matrix = routed[pred_cols]
    row_idx = np.arange(len(routed))
    col_idx = pred_matrix.columns.get_indexer(routed["selected_pred_col"])
    if (col_idx < 0).any():
        bad = routed.loc[col_idx < 0, "selected_pred_col"].dropna().unique().tolist()
        raise RuntimeError(f"Unknown selected prediction columns: {bad}")
    routed["pred_lgbm"] = pred_matrix.to_numpy()[row_idx, col_idx]
    return routed


def _build_actuals(panel: pd.DataFrame) -> pd.DataFrame:
    wanted = pd.read_csv(PROD_DIR / ACTUALS_FILE, nrows=0).columns.tolist()
    actuals = add_alias_columns(panel.copy())
    for col in wanted:
        if col not in actuals.columns:
            actuals[col] = np.nan
    return actuals[wanted].copy().sort_values(["ItemKey", "top_customer_key", "ds"])


def _build_full_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    args = Args()
    candidate_plan = _load_candidate_plan()
    mapping = _load_strategy_map()

    panel_prod = build_base_panel(ROOT, args)
    actuals = _build_actuals(panel_prod)
    panel_123 = add_features_1_2_3(panel_prod)
    panels = {"prod": panel_prod, "features123": panel_123, "features123_fs": panel_123}
    segments = build_segments_from_panel(panel_prod)[["ItemKey", "top_customer_key", SEGMENT_COL]].copy()

    all_scored: list[pd.DataFrame] = []
    for horizon in [int(x) for x in str(args.horizons).split(",") if x.strip()]:
        base: pd.DataFrame | None = None
        join_keys = [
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
            "is_warmup_row",
        ]
        for variant in VARIANTS:
            for mode in MODES:
                pred_col = f"pred_{candidate_name(variant, mode)}"
                scored_candidate = _fit_predict_candidate(
                    panels[variant],
                    horizon,
                    args,
                    variant,
                    mode,
                    candidate_plan[(horizon, variant, mode)],
                )
                if base is None:
                    base = scored_candidate[join_keys + [pred_col]].copy()
                else:
                    base = base.merge(scored_candidate[join_keys + [pred_col]], on=join_keys, how="inner")
                print(f"[h{horizon}] trained/scored {candidate_name(variant, mode)}, rows={len(scored_candidate):,}")

        if base is None:
            raise RuntimeError(f"No scored candidates for horizon {horizon}.")
        base.insert(0, "horizon_months", horizon)
        base = base.merge(segments, on=["ItemKey", "top_customer_key"], how="left")
        base[SEGMENT_COL] = base[SEGMENT_COL].fillna("unknown").astype(str)
        routed = _apply_route(base, mapping)
        routed["model_mode"] = STRATEGY
        routed["has_actual_target"] = routed["y_target"].notna().astype(int)
        routed["is_future_target"] = (routed["target_ds"] > routed["ds"].max()).astype(int)

        internal_cols = [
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
        exported = export_scored_predictions(routed[internal_cols].sort_values(["ItemKey", "top_customer_key", "ds"]))
        all_scored.append(exported)
        print(f"[h{horizon}] full predictions routed, rows={len(exported):,}")

    return pd.concat(all_scored, ignore_index=True), actuals


def _build_oos_metrics() -> pd.DataFrame:
    pred_path = RANDOM_CV_OUT / "segmented_predictions_oos_more_candidates.csv"
    preds = pd.read_csv(pred_path, low_memory=False)
    preds = preds[preds["strategy"].astype(str) == STRATEGY].copy()
    if preds.empty:
        raise RuntimeError(f"No OOS predictions for {STRATEGY} in {pred_path}.")
    preds["target_ds"] = pd.to_datetime(preds["target_ds"], errors="coerce")
    for col in ["horizon_months", "y_target", "pred_baseline_t12", "pred_segmented"]:
        preds[col] = pd.to_numeric(preds[col], errors="coerce")
    preds["abs_err_model_row"] = (preds["y_target"] - preds["pred_segmented"]).abs()
    preds["abs_err_baseline_row"] = (preds["y_target"] - preds["pred_baseline_t12"]).abs()
    preds["abs_actual_row"] = preds["y_target"].abs()

    group_cols = ["horizon_months", "ItemKey", "top_customer_key"]
    out = (
        preds.groupby(group_cols, as_index=False, dropna=False)
        .agg(
            y_target=("y_target", "sum"),
            pred_baseline_t12=("pred_baseline_t12", "sum"),
            pred_lgbm=("pred_segmented", "sum"),
            rows_aggregated=("pred_segmented", "size"),
            n_target_months=("target_ds", "nunique"),
            abs_err_model=("abs_err_model_row", "sum"),
            abs_err_baseline=("abs_err_baseline_row", "sum"),
            abs_actual=("abs_actual_row", "sum"),
            selected_strategy=("strategy", "first"),
            segment_col=(SEGMENT_COL, "first"),
            selected_model=("selected_model", "first"),
            selected_pred_col=("selected_pred_col", "first"),
        )
        .sort_values(group_cols)
    )
    out["wmape_model_pct_pair"] = np.where(
        out["abs_actual"] > 0, out["abs_err_model"] / out["abs_actual"] * 100.0, np.nan
    )
    out["wmape_baseline_pct_pair"] = np.where(
        out["abs_actual"] > 0, out["abs_err_baseline"] / out["abs_actual"] * 100.0, np.nan
    )

    base_cols = [
        "horizon_months",
        "ItemKey",
        "top_customer_key",
        "y_target",
        "pred_baseline_t12",
        "pred_lgbm",
        "rows_aggregated",
        "n_target_months",
        "abs_err_model",
        "abs_err_baseline",
        "abs_actual",
        "wmape_model_pct_pair",
        "wmape_baseline_pct_pair",
    ]
    extra_cols = ["selected_strategy", "segment_col", "selected_model", "selected_pred_col"]
    return out[base_cols + extra_cols].copy()


def _build_oos_predictions() -> pd.DataFrame:
    pred_path = RANDOM_CV_OUT / "segmented_predictions_oos_more_candidates.csv"
    preds = pd.read_csv(pred_path, low_memory=False)
    preds = preds[preds["strategy"].astype(str) == STRATEGY].copy()
    if preds.empty:
        raise RuntimeError(f"No OOS predictions for {STRATEGY} in {pred_path}.")
    preds = preds.rename(columns={"pred_segmented": "pred_lgbm"})
    wanted = pd.read_csv(PROD_DIR / OOS_FILE, nrows=0).columns.tolist()
    for col in wanted:
        if col not in preds.columns:
            preds[col] = np.nan
    return preds[wanted].copy()


def _summary_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for horizon, g in metrics.groupby("horizon_months", dropna=False):
        abs_actual = float(g["abs_actual"].sum())
        abs_model = float(g["abs_err_model"].sum())
        abs_base = float(g["abs_err_baseline"].sum())
        rows.append(
            {
                "horizon_months": int(horizon),
                "rows": int(g["rows_aggregated"].sum()),
                "pairs": int(len(g)),
                "target_sum": float(g["y_target"].sum()),
                "wmape_baseline_pct": abs_base / abs_actual * 100.0 if abs_actual > 0 else np.nan,
                "wmape_model_pct": abs_model / abs_actual * 100.0 if abs_actual > 0 else np.nan,
                "mae_baseline": abs_base / float(g["rows_aggregated"].sum()),
                "mae_model": abs_model / float(g["rows_aggregated"].sum()),
            }
        )
    total = {
        "horizon_months": "ALL",
        "rows": int(metrics["rows_aggregated"].sum()),
        "pairs": int(len(metrics)),
        "target_sum": float(metrics["y_target"].sum()),
        "wmape_baseline_pct": float(metrics["abs_err_baseline"].sum() / metrics["abs_actual"].sum() * 100.0),
        "wmape_model_pct": float(metrics["abs_err_model"].sum() / metrics["abs_actual"].sum() * 100.0),
        "mae_baseline": float(metrics["abs_err_baseline"].sum() / metrics["rows_aggregated"].sum()),
        "mae_model": float(metrics["abs_err_model"].sum() / metrics["rows_aggregated"].sum()),
    }
    rows.append(total)
    out = pd.DataFrame(rows)
    out["wmape_improvement_rel_pct"] = (
        (out["wmape_baseline_pct"] - out["wmape_model_pct"]) / out["wmape_baseline_pct"] * 100.0
    )
    return out


def _backup_prod() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = PROD_DIR / f"backup_before_more_candidates_routing_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for name in [PREDICTIONS_FILE, OOS_FILE, METRICS_FILE, ACTUALS_FILE]:
        shutil.copy2(PROD_DIR / name, backup_dir / name)
    return backup_dir


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main() -> None:
    EXPORT_OUT.mkdir(parents=True, exist_ok=True)
    old_pred_cols = pd.read_csv(PROD_DIR / PREDICTIONS_FILE, nrows=0).columns.tolist()
    old_oos_cols = pd.read_csv(PROD_DIR / OOS_FILE, nrows=0).columns.tolist()
    old_actual_cols = pd.read_csv(PROD_DIR / ACTUALS_FILE, nrows=0).columns.tolist()
    old_metric_cols = pd.read_csv(PROD_DIR / METRICS_FILE, nrows=0).columns.tolist()[:13]

    predictions, actuals = _build_full_predictions()
    oos_predictions = _build_oos_predictions()
    metrics = _build_oos_metrics()

    if predictions.columns.tolist() != old_pred_cols:
        raise RuntimeError("Predictions columns do not match existing prod format.")
    if oos_predictions.columns.tolist() != old_oos_cols:
        raise RuntimeError("OOS predictions columns do not match existing prod format.")
    if actuals.columns.tolist() != old_actual_cols:
        raise RuntimeError("Actuals columns do not match existing prod format.")
    if metrics.columns.tolist()[: len(old_metric_cols)] != old_metric_cols:
        raise RuntimeError("Metrics base columns do not match existing prod format.")

    summary = _summary_metrics(metrics)
    predictions.to_csv(EXPORT_OUT / PREDICTIONS_FILE, index=False, float_format="%.2f")
    oos_predictions.to_csv(EXPORT_OUT / OOS_FILE, index=False, float_format="%.2f")
    metrics.to_csv(EXPORT_OUT / METRICS_FILE, index=False)
    actuals.to_csv(EXPORT_OUT / ACTUALS_FILE, index=False)
    summary.to_csv(EXPORT_OUT / "metrics_summary_mode_balanced_v1_item_customer_oos.csv", index=False)

    backup_dir = _backup_prod()
    _write_atomic(predictions, PROD_DIR / PREDICTIONS_FILE)
    _write_atomic(oos_predictions, PROD_DIR / OOS_FILE)
    _write_atomic(metrics, PROD_DIR / METRICS_FILE)
    _write_atomic(actuals, PROD_DIR / ACTUALS_FILE)

    manifest = {
        "strategy": STRATEGY,
        "segment_col": SEGMENT_COL,
        "random_cv_output": str(RANDOM_CV_OUT.relative_to(ROOT)),
        "export_output": str(EXPORT_OUT.relative_to(ROOT)),
        "backup_dir": str(backup_dir.relative_to(ROOT)),
        "prod_files_written": [PREDICTIONS_FILE, OOS_FILE, METRICS_FILE, ACTUALS_FILE],
        "prediction_rows": int(len(predictions)),
        "oos_prediction_rows": int(len(oos_predictions)),
        "metric_rows": int(len(metrics)),
        "actual_rows": int(len(actuals)),
        "prediction_columns": predictions.columns.tolist(),
        "metric_columns": metrics.columns.tolist(),
        "summary": json.loads(summary.to_json(orient="records")),
    }
    (EXPORT_OUT / "prod_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (backup_dir / "prod_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote tmp export to: {EXPORT_OUT}")
    print(f"Backed up previous prod files to: {backup_dir}")
    print(f"Wrote prod files to: {PROD_DIR}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
