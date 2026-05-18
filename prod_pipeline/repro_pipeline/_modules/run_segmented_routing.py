from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
VARIANT_ROOT = ROOT / "data" / "tmp" / "feature_no_orderstock_fs_oos_test" / "output"
OUT = ROOT / "data" / "tmp" / "segmented_routing_oos_test" / "output"
ACTUALS = ROOT / "data" / "prod" / "global_panel_monthly" / "actuals_monthly.csv"

VARIANTS = {
    "prod": "lgbm_prod_control",
    "features123": "lgbm_features_1_2_3_no_orderstock",
    "features123_fs": "lgbm_features_1_2_3_feature_selection",
}

VALIDATION_MONTHS = 6
MIN_SEGMENT_ROWS = 500
MIN_SEGMENT_ABS_ACTUAL = 50_000.0


def load_variant_predictions() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    base_keys = [
        "horizon_months",
        "ItemKey",
        "ItemGroupCode",
        "top_customer_key",
        "top_customer_group_code",
        "top_customer_main_group_code",
        "top_customer_country_code",
        "ds",
        "target_ds",
    ]
    for short, folder in VARIANTS.items():
        path = VARIANT_ROOT / folder / "predictions_all_horizons_oos.csv"
        df = pd.read_csv(path, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        for c in ["ds", "target_ds"]:
            df[c] = pd.to_datetime(df[c], errors="coerce")
        for c in ["horizon_months", "y_target", "pred_baseline_t12", "pred_lgbm"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        keep = base_keys + ["y_target", "pred_baseline_t12", "pred_lgbm"]
        df = df[keep].copy()
        df = df.rename(columns={"pred_lgbm": f"pred_{short}"})
        if not frames:
            frames.append(df)
        else:
            frames.append(df[base_keys + [f"pred_{short}"]])

    out = frames[0]
    for df in frames[1:]:
        out = out.merge(df, on=base_keys, how="inner")
    out["abs_actual"] = out["y_target"].abs()
    out["abs_err_baseline"] = (out["y_target"] - out["pred_baseline_t12"]).abs()
    return out


def demand_type(adi: float, cv2: float) -> str:
    if pd.isna(adi) or pd.isna(cv2):
        return "unknown"
    if adi < 1.32 and cv2 < 0.49:
        return "smooth"
    if adi < 1.32 and cv2 >= 0.49:
        return "erratic"
    if adi >= 1.32 and cv2 < 0.49:
        return "intermittent"
    return "lumpy"


def bucket_by_quantile(s: pd.Series, labels: list[str]) -> pd.Series:
    ranked = s.rank(method="first")
    try:
        return pd.qcut(ranked, q=len(labels), labels=labels).astype(str)
    except ValueError:
        return pd.Series([labels[0]] * len(s), index=s.index, dtype="string")


def profile(df: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    d = df.groupby(keys + ["ds"], as_index=False)["y"].sum().sort_values(keys + ["ds"])
    rows: list[dict[str, Any]] = []
    for key, g in d.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        y = pd.to_numeric(g["y"], errors="coerce").fillna(0.0)
        pos = y[y > 0]
        span = int(g["ds"].nunique())
        nonzero = int((y > 0).sum())
        mean_pos = float(pos.mean()) if len(pos) else np.nan
        cv2 = float((pos.std(ddof=0) / mean_pos) ** 2) if len(pos) and mean_pos > 0 else np.nan
        adi = float(span / nonzero) if nonzero > 0 else np.inf
        rec = {k: v for k, v in zip(keys, key)}
        rec.update(
            {
                f"{prefix}_hist_months": span,
                f"{prefix}_nonzero_months": nonzero,
                f"{prefix}_hist_qty": float(y.sum()),
                f"{prefix}_adi": adi,
                f"{prefix}_cv2": cv2,
                f"{prefix}_demand_type": demand_type(adi, cv2),
            }
        )
        rows.append(rec)
    out = pd.DataFrame(rows)
    out[f"{prefix}_volume_bucket"] = bucket_by_quantile(out[f"{prefix}_hist_qty"].fillna(0), ["low", "mid", "high"])
    out[f"{prefix}_history_bucket"] = pd.cut(
        out[f"{prefix}_hist_months"].fillna(0),
        bins=[-1, 12, 24, 10_000],
        labels=["short", "medium", "long"],
    ).astype(str)
    return out


def build_segments() -> pd.DataFrame:
    actuals = pd.read_csv(ACTUALS, low_memory=False)
    actuals.columns = [str(c).strip() for c in actuals.columns]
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


def add_candidate_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = df.copy()
    hard_candidates = ["pred_prod", "pred_features123", "pred_features123_fs"]
    blend_candidates = list(hard_candidates)
    for a in [0.25, 0.50, 0.75]:
        name = f"pred_blend_prod_{int(a*100)}_features123_{int((1-a)*100)}"
        out[name] = a * out["pred_prod"] + (1 - a) * out["pred_features123"]
        blend_candidates.append(name)
    for a in [0.25, 0.50, 0.75]:
        name = f"pred_blend_prod_{int(a*100)}_fs_{int((1-a)*100)}"
        out[name] = a * out["pred_prod"] + (1 - a) * out["pred_features123_fs"]
        blend_candidates.append(name)
    return out, hard_candidates, blend_candidates


def metrics_for_pred(df: pd.DataFrame, pred_col: str) -> dict[str, float]:
    abs_err = (df["y_target"] - df[pred_col]).abs()
    abs_actual = df["abs_actual"]
    abs_base = df["abs_err_baseline"]
    rows = len(df)
    wmape_model = float(abs_err.sum() / abs_actual.sum() * 100.0) if abs_actual.sum() > 0 else np.nan
    wmape_base = float(abs_base.sum() / abs_actual.sum() * 100.0) if abs_actual.sum() > 0 else np.nan
    mae_model = float(abs_err.mean())
    mae_base = float(abs_base.mean())
    return {
        "rows": int(rows),
        "target_sum": float(df["y_target"].sum()),
        "abs_actual_sum": float(abs_actual.sum()),
        "wmape_baseline_pct": wmape_base,
        "wmape_model_pct": wmape_model,
        "wmape_improvement_rel_pct": float((wmape_base - wmape_model) / wmape_base * 100.0)
        if wmape_base > 0
        else np.nan,
        "mae_baseline": mae_base,
        "mae_model": mae_model,
        "rmse_model": float(np.sqrt(((df["y_target"] - df[pred_col]) ** 2).mean())),
        "bias_model": float((df[pred_col] - df["y_target"]).mean()),
    }


def improvement_shares(df: pd.DataFrame, pred_col: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for level, key_col in [("item", "ItemKey"), ("customer", "top_customer_key")]:
        rows = []
        for _, g in df.groupby(key_col, dropna=False):
            model_mae = float((g["y_target"] - g[pred_col]).abs().mean())
            base_mae = float(g["abs_err_baseline"].mean())
            rows.append({"target_sum": float(g["y_target"].sum()), "improved": model_mae < base_mae})
        d = pd.DataFrame(rows)
        out[f"{level}_share_mae_improved_pct"] = float(d["improved"].mean() * 100.0) if len(d) else np.nan
        out[f"{level}_target_weighted_share_mae_improved_pct"] = (
            float(d.loc[d["improved"], "target_sum"].sum() / d["target_sum"].sum() * 100.0)
            if len(d) and d["target_sum"].sum() > 0
            else np.nan
        )
    return out


def candidate_score(
    df: pd.DataFrame,
    pred_col: str,
    objective: str,
    global_wmape_baseline: float,
) -> float:
    m = metrics_for_pred(df, pred_col)
    if objective == "wmape":
        return m["wmape_model_pct"]
    row_win = float(((df["y_target"] - df[pred_col]).abs() < df["abs_err_baseline"]).mean() * 100.0)
    # One extra point of row win-rate is worth 0.05 WMAPE points. This keeps WMAPE primary.
    return m["wmape_model_pct"] - 0.05 * row_win + 0.01 * max(0.0, m["wmape_model_pct"] - global_wmape_baseline)


def select_map(
    valid: pd.DataFrame,
    segment_col: str,
    candidate_cols: list[str],
    objective: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for h, gh in valid.groupby("horizon_months"):
        global_scores = {
            c: candidate_score(gh, c, objective=objective, global_wmape_baseline=0.0) for c in candidate_cols
        }
        global_best = min(global_scores, key=global_scores.get)
        rows.append(
            {
                "horizon_months": h,
                segment_col: "__GLOBAL__",
                "selected_pred_col": global_best,
                "selection_scope": "global_fallback",
            }
        )
        global_best_wmape = metrics_for_pred(gh, global_best)["wmape_model_pct"]
        for seg, g in gh.groupby(segment_col, dropna=False):
            if len(g) < MIN_SEGMENT_ROWS or float(g["abs_actual"].sum()) < MIN_SEGMENT_ABS_ACTUAL:
                best = global_best
                scope = "fallback_low_support"
            else:
                scores = {
                    c: candidate_score(g, c, objective=objective, global_wmape_baseline=global_best_wmape)
                    for c in candidate_cols
                }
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
    key = ["horizon_months", segment_col]
    local = mapping[mapping[segment_col] != "__GLOBAL__"].copy()
    global_map = mapping[mapping[segment_col] == "__GLOBAL__"][["horizon_months", "selected_pred_col"]].rename(
        columns={"selected_pred_col": "global_selected_pred_col"}
    )
    out = test.merge(local[key + ["selected_pred_col", "selection_scope"]], on=key, how="left")
    out = out.merge(global_map, on="horizon_months", how="left")
    out["selected_pred_col"] = out["selected_pred_col"].fillna(out["global_selected_pred_col"])
    out["selected_model"] = out["selected_pred_col"].str.replace("pred_", "", regex=False)
    pred_matrix = out[[c for c in out.columns if c.startswith("pred_")]]
    row_idx = np.arange(len(out))
    col_idx = pred_matrix.columns.get_indexer(out["selected_pred_col"])
    out["pred_segmented"] = pred_matrix.to_numpy()[row_idx, col_idx]
    m = metrics_for_pred(out, "pred_segmented")
    m.update(improvement_shares(out, "pred_segmented"))
    m["strategy"] = strategy_name
    m["segment_col"] = segment_col
    m["n_selected_models"] = int(out["selected_model"].nunique())
    return out, m


def evaluate_raw_candidates(valid: pd.DataFrame, test: pd.DataFrame, candidate_cols: list[str]) -> pd.DataFrame:
    rows = []
    for split_name, data in [("validation", valid), ("test", test)]:
        for pred_col in candidate_cols:
            m = metrics_for_pred(data, pred_col)
            m.update(improvement_shares(data, pred_col))
            m.update({"split": split_name, "strategy": pred_col.replace("pred_", ""), "segment_col": "none"})
            rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    preds = load_variant_predictions()
    segments = build_segments()
    df = preds.merge(segments, on=["ItemKey", "top_customer_key"], how="left")
    for c in ["segment_item", "segment_pair", "segment_item_customer"]:
        df[c] = df[c].fillna("unknown").astype(str)
    df, hard_candidates, blend_candidates = add_candidate_columns(df)

    months = sorted(pd.to_datetime(df["target_ds"]).dropna().unique())
    validation_targets = set(months[:VALIDATION_MONTHS])
    test_targets = set(months[VALIDATION_MONTHS:])
    valid = df[df["target_ds"].isin(validation_targets)].copy()
    test = df[df["target_ds"].isin(test_targets)].copy()

    raw = evaluate_raw_candidates(valid, test, hard_candidates)
    raw.to_csv(OUT / "candidate_metrics_validation_test.csv", index=False)

    strategy_rows = []
    pred_outputs = []
    map_outputs = []
    strategies = [
        ("hard_wmape_item", "segment_item", hard_candidates, "wmape"),
        ("hard_wmape_pair", "segment_pair", hard_candidates, "wmape"),
        ("hard_wmape_item_customer", "segment_item_customer", hard_candidates, "wmape"),
        ("hard_balanced_pair", "segment_pair", hard_candidates, "balanced"),
        ("model_blend_wmape_pair", "segment_pair", blend_candidates, "wmape"),
        ("model_blend_balanced_pair", "segment_pair", blend_candidates, "balanced"),
    ]
    for strategy_name, segment_col, candidates, objective in strategies:
        mapping = select_map(valid, segment_col, candidates, objective=objective)
        mapping["strategy"] = strategy_name
        mapping["objective"] = objective
        map_outputs.append(mapping)
        routed, metrics = apply_strategy(test, mapping, segment_col, strategy_name)
        strategy_rows.append(metrics)
        pred_outputs.append(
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
                    segment_col,
                ]
            ].copy()
        )

    strategy_summary = pd.DataFrame(strategy_rows).sort_values(
        ["wmape_model_pct", "item_share_mae_improved_pct"], ascending=[True, False]
    )
    strategy_summary.to_csv(OUT / "segmented_strategy_metrics_test.csv", index=False)
    pd.concat(map_outputs, ignore_index=True).to_csv(OUT / "segment_selection_map_validation.csv", index=False)
    pd.concat(pred_outputs, ignore_index=True).to_csv(OUT / "segmented_predictions_test.csv", index=False)

    print(f"Validation targets: {min(validation_targets).date()} -> {max(validation_targets).date()}")
    print(f"Test targets: {min(test_targets).date()} -> {max(test_targets).date()}")
    print("\nRAW CANDIDATES TEST")
    print(raw[raw["split"] == "test"].sort_values("wmape_model_pct").to_string(index=False))
    print("\nSEGMENTED STRATEGIES TEST")
    print(strategy_summary.to_string(index=False))
    print(f"\nWrote outputs to: {OUT}")


if __name__ == "__main__":
    main()
