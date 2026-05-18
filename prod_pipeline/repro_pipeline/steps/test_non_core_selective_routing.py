from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "prod_pipeline" / "output" / "experiments" / "non_core_selective_routing"
SRC = (
    ROOT
    / "prod_pipeline"
    / "output"
    / "experiments"
    / "missing_core_disk_h1_h9_v2_core_features"
    / "missing_core_oos_current_routed_h1369.csv"
)
CURRENT_OOS = ROOT / "data" / "prod" / "global_panel_monthly" / "predictions_all_horizons_oos_current_routed.csv"

KEY_SEG = ["top_customer_group_code", "horizon_months"]
KEY_FINE = ["top_customer_group_code", "ItemGroupCode", "horizon_months"]
MIN_SEG_ROWS = 500
MIN_SEG_ACTUAL = 10_000.0
MIN_REL_IMPROVE = 0.05
MAX_ABS_BIAS_RATE = 0.35


def wmape(actual: pd.Series, pred: pd.Series) -> float:
    den = actual.abs().sum()
    if den <= 0:
        return np.nan
    return float((actual - pred).abs().sum() / den * 100.0)


def segment_stats(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = (
        df.groupby(keys, dropna=False, as_index=False)
        .agg(
            rows=("y_target", "size"),
            actual_sum=("y_target", "sum"),
            actual_abs_sum=("y_target", lambda s: float(np.abs(s).sum())),
            baseline_sum=("pred_baseline_t12", "sum"),
            ml_sum=("pred_lgbm", "sum"),
            abs_err_baseline=("abs_err_baseline", "sum"),
            abs_err_ml=("abs_err_ml", "sum"),
        )
        .copy()
    )
    g["baseline_wmape_pct"] = g["abs_err_baseline"] / g["actual_abs_sum"].replace(0, np.nan) * 100.0
    g["ml_wmape_pct"] = g["abs_err_ml"] / g["actual_abs_sum"].replace(0, np.nan) * 100.0
    g["ml_rel_improve"] = (g["abs_err_baseline"] - g["abs_err_ml"]) / g["abs_err_baseline"].replace(0, np.nan)
    g["ml_bias_rate"] = (g["ml_sum"] - g["actual_sum"]) / g["actual_abs_sum"].replace(0, np.nan)
    g["use_ml"] = (
        (g["rows"] >= MIN_SEG_ROWS)
        & (g["actual_abs_sum"] >= MIN_SEG_ACTUAL)
        & (g["ml_rel_improve"] >= MIN_REL_IMPROVE)
        & (g["ml_bias_rate"].abs() <= MAX_ABS_BIAS_RATE)
    )
    return g


def metrics(df: pd.DataFrame, pred_col: str, label: str, grain: list[str]) -> dict[str, object]:
    by = (
        df.groupby(grain, dropna=False, as_index=False)
        .agg(actual=("y_target", "sum"), pred=(pred_col, "sum"), baseline=("pred_baseline_t12", "sum"))
    )
    den = by["actual"].abs().sum()
    base_abs = (by["actual"] - by["baseline"]).abs().sum()
    pred_abs = (by["actual"] - by["pred"]).abs().sum()
    return {
        "label": label,
        "grain": "+".join(grain),
        "groups": int(len(by)),
        "actual_sum": float(by["actual"].sum()),
        "baseline_sum": float(by["baseline"].sum()),
        "pred_sum": float(by["pred"].sum()),
        "baseline_wmape_pct": float(base_abs / den * 100.0) if den else np.nan,
        "pred_wmape_pct": float(pred_abs / den * 100.0) if den else np.nan,
        "rel_improve_vs_baseline_pct": float((base_abs - pred_abs) / base_abs * 100.0) if base_abs else np.nan,
    }


def main() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    usecols = [
        "horizon_months",
        "ItemKey",
        "ItemGroupCode",
        "top_customer_key",
        "top_customer_group_code",
        "target_ds",
        "y_target",
        "pred_baseline_t12",
        "pred_lgbm",
    ]
    df = pd.read_csv(SRC, usecols=usecols, low_memory=False)
    for c in ["horizon_months", "y_target", "pred_baseline_t12", "pred_lgbm"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["horizon_months"] = df["horizon_months"].astype(int)
    df["top_customer_group_code"] = df["top_customer_group_code"].fillna("UNK").astype(str)
    df["ItemGroupCode"] = df["ItemGroupCode"].fillna("UNK").astype(str)
    df["abs_err_baseline"] = (df["y_target"] - df["pred_baseline_t12"]).abs()
    df["abs_err_ml"] = (df["y_target"] - df["pred_lgbm"]).abs()

    # The source file is the original ML export. Its baseline predates the later
    # actual-LY baseline correction, so patch in current baseline on identical keys
    # before deciding routes.
    cur_cols = [
        "horizon_months",
        "ItemKey",
        "top_customer_key",
        "target_ds",
        "strategy",
        "pred_baseline_t12",
    ]
    current_parts = []
    for chunk in pd.read_csv(CURRENT_OOS, usecols=cur_cols, chunksize=250_000, low_memory=False):
        chunk = chunk[chunk["strategy"].eq("missing_core_v2")].copy()
        if chunk.empty:
            continue
        chunk["horizon_months"] = pd.to_numeric(chunk["horizon_months"], errors="coerce").fillna(-1).astype(int)
        chunk["pred_baseline_t12"] = pd.to_numeric(chunk["pred_baseline_t12"], errors="coerce").fillna(0.0)
        current_parts.append(
            chunk[["horizon_months", "ItemKey", "top_customer_key", "target_ds", "pred_baseline_t12"]]
            .rename(columns={"pred_baseline_t12": "pred_baseline_t12_current"})
        )
    if current_parts:
        current = pd.concat(current_parts, ignore_index=True).drop_duplicates(
            ["horizon_months", "ItemKey", "top_customer_key", "target_ds"], keep="last"
        )
        df = df.merge(current, on=["horizon_months", "ItemKey", "top_customer_key", "target_ds"], how="left")
        df["baseline_source"] = np.where(df["pred_baseline_t12_current"].notna(), "current_oos", "source_original")
        df["pred_baseline_t12"] = df["pred_baseline_t12_current"].fillna(df["pred_baseline_t12"])
        df = df.drop(columns=["pred_baseline_t12_current"])

    df["abs_err_baseline"] = (df["y_target"] - df["pred_baseline_t12"]).abs()
    df["abs_err_ml"] = (df["y_target"] - df["pred_lgbm"]).abs()

    seg = segment_stats(df, KEY_SEG)
    fine = segment_stats(df, KEY_FINE)

    routed = df.merge(seg[KEY_SEG + ["use_ml"]], on=KEY_SEG, how="left")
    routed["use_ml"] = routed["use_ml"].fillna(False).astype(bool)
    routed["pred_routed_cg_h"] = np.where(routed["use_ml"], routed["pred_lgbm"], routed["pred_baseline_t12"])

    routed_fine = df.merge(fine[KEY_FINE + ["use_ml"]], on=KEY_FINE, how="left")
    routed_fine["use_ml"] = routed_fine["use_ml"].fillna(False).astype(bool)
    routed["pred_routed_cg_ig_h"] = np.where(
        routed_fine["use_ml"].to_numpy(), routed_fine["pred_lgbm"].to_numpy(), routed_fine["pred_baseline_t12"].to_numpy()
    )

    # Hybrid: prefer fine segment when it passes, otherwise customer-group+horizon.
    routed["pred_routed_hybrid"] = np.where(
        routed_fine["use_ml"].to_numpy(),
        routed_fine["pred_lgbm"].to_numpy(),
        routed["pred_routed_cg_h"].to_numpy(),
    )

    grains = [
        ["target_ds", "horizon_months"],
        ["top_customer_group_code", "target_ds", "horizon_months"],
        ["top_customer_key", "target_ds", "horizon_months"],
    ]
    rows: list[dict[str, object]] = []
    for grain in grains:
        rows.append(metrics(routed, "pred_baseline_t12", "baseline", grain))
        rows.append(metrics(routed, "pred_lgbm", "original_ml", grain))
        rows.append(metrics(routed, "pred_routed_cg_h", "routed_customer_group_horizon", grain))
        rows.append(metrics(routed, "pred_routed_cg_ig_h", "routed_customer_group_item_group_horizon", grain))
        rows.append(metrics(routed, "pred_routed_hybrid", "routed_hybrid", grain))
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "non_core_selective_routing_metrics.csv", index=False)
    seg.to_csv(EXP / "route_segments_customer_group_horizon.csv", index=False)
    fine.to_csv(EXP / "route_segments_customer_group_item_group_horizon.csv", index=False)

    by_h = []
    for h, hdf in routed.groupby("horizon_months"):
        for pred_col, label in [
            ("pred_baseline_t12", "baseline"),
            ("pred_lgbm", "original_ml"),
            ("pred_routed_cg_h", "routed_customer_group_horizon"),
            ("pred_routed_hybrid", "routed_hybrid"),
        ]:
            by_h.append(metrics(hdf, pred_col, label, ["target_ds"]))
            by_h[-1]["horizon_months"] = int(h)
    pd.DataFrame(by_h).to_csv(EXP / "non_core_selective_routing_by_horizon.csv", index=False)

    manifest = {
        "source": str(SRC.relative_to(ROOT)),
        "rows": int(len(df)),
        "customer_group_horizon_segments": int(len(seg)),
        "customer_group_horizon_ml_segments": int(seg["use_ml"].sum()),
        "fine_segments": int(len(fine)),
        "fine_ml_segments": int(fine["use_ml"].sum()),
        "thresholds": {
            "min_seg_rows": MIN_SEG_ROWS,
            "min_seg_actual": MIN_SEG_ACTUAL,
            "min_rel_improve": MIN_REL_IMPROVE,
            "max_abs_bias_rate": MAX_ABS_BIAS_RATE,
        },
    }
    (EXP / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


