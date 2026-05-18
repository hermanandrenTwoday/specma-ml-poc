from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from macro_feature_utils import add_macro_features_to_panel, parse_lag_list, parse_lead_list

HORIZON = 3
TEST_MONTHS = 12
RANDOM_STATE = 42
LAGS = [1, 2, 3, 6, 9, 12, 18, 24, 36]
ROLL_WINDOWS = [3, 6, 12, 18, 24]

def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))


def normalize_code_value(value: object) -> str:
    if pd.isna(value):
        return "UNK"
    s = str(value).strip()
    if s == "" or s.lower() == "nan":
        return "UNK"
    if s.endswith(".0"):
        s = s[:-2]
    return s


def wmape(y_true: pd.Series, y_pred: pd.Series) -> float:
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return float(np.abs(y_true - y_pred).sum() / denom)


def mape_pct(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true = y_true.replace(0, np.nan)
    return float((np.abs((y_true - y_pred) / y_true)).mean() * 100.0)


def macro_item_wmape(
    item_keys: pd.Series,
    y_true: pd.Series,
    y_pred: pd.Series,
) -> float:
    tmp = pd.DataFrame({"ItemKey": item_keys.astype(str), "y_true": y_true, "y_pred": y_pred})
    rows = []
    for _, g in tmp.groupby("ItemKey", sort=False):
        v = wmape(g["y_true"], g["y_pred"])
        if not np.isnan(v):
            rows.append(v)
    if not rows:
        return np.nan
    return float(np.mean(rows))


def build_item_stats(wf: pd.DataFrame) -> pd.DataFrame:
    stats = (
        wf.groupby("ItemKey")
        .agg(
            n_obs_months=("ds", "count"),
            total_qty=("y", "sum"),
            first_ds=("ds", "min"),
            last_ds=("ds", "max"),
        )
        .reset_index()
    )
    stats["span_months"] = ((stats["last_ds"].dt.year - stats["first_ds"].dt.year) * 12 + (stats["last_ds"].dt.month - stats["first_ds"].dt.month) + 1).astype(int)
    stats["coverage_rate"] = stats["n_obs_months"] / stats["span_months"].replace(0, np.nan)
    return stats


def make_full_grid_for_items(wf: pd.DataFrame, item_keys: list[str]) -> pd.DataFrame:
    all_months = pd.date_range(wf["ds"].min(), wf["ds"].max(), freq="MS")
    additive_cols = [
        "y",
        "sales_sek",
        "cost_sek",
        "margin_sek",
        "n_orders",
        "n_customers",
        "n_customer_groups",
        "n_customer_main_groups",
        "n_customer_countries",
        "n_responsible_persons",
        "n_payment_terms",
        "n_rows",
    ]
    ffill_cols = ["avg_unit_price_sek", "top_customer_share", "customer_hhi", "ItemNetWeight"]
    static_cols = [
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

    out = []
    for item in item_keys:
        g = wf[wf["ItemKey"] == item].copy().sort_values("ds")
        if g.empty:
            continue

        full = pd.DataFrame({"ds": all_months})
        full = full.merge(g, on="ds", how="left", suffixes=("", "_orig"))
        full["ItemKey"] = item

        for c in additive_cols:
            if c in full.columns:
                full[c] = pd.to_numeric(full[c], errors="coerce").fillna(0.0)
        for c in ffill_cols:
            if c in full.columns:
                full[c] = pd.to_numeric(full[c], errors="coerce").ffill().fillna(0.0)
        for c in static_cols:
            if c in full.columns:
                v = g[c].dropna()
                fill = str(v.iloc[0]) if not v.empty else "UNK"
                full[c] = full[c].fillna(fill).astype(str)

        if {"n_orders", "n_customers"}.issubset(full.columns):
            full["orders_per_customer"] = np.where(full["n_customers"] > 0, full["n_orders"] / full["n_customers"], 0.0)
        else:
            full["orders_per_customer"] = 0.0
        if {"y", "n_orders"}.issubset(full.columns):
            full["qty_per_order"] = np.where(full["n_orders"] > 0, full["y"] / full["n_orders"], 0.0)
        else:
            full["qty_per_order"] = 0.0
        if {"margin_sek", "sales_sek"}.issubset(full.columns):
            full["margin_pct"] = np.where(full["sales_sek"] > 0, full["margin_sek"] / full["sales_sek"], 0.0)
        else:
            full["margin_pct"] = 0.0

        out.append(full)

    if not out:
        raise ValueError("No rows created in full panel grid.")
    panel = pd.concat(out, ignore_index=True)
    return panel.sort_values(["ItemKey", "ds"]).reset_index(drop=True)


def add_time_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["ItemKey", "ds"]).reset_index(drop=True).copy()
    g = panel.groupby("ItemKey", group_keys=False)

    for lag in LAGS:
        panel[f"lag_{lag}"] = g["y"].shift(lag)
    for w in ROLL_WINDOWS:
        panel[f"roll_mean_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        panel[f"roll_std_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).std())
        panel[f"roll_qty_sum_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())
    # Intermittency-specific frequency signal.
    for w in [3, 6, 12, 24]:
        panel[f"roll_nz_rate_{w}"] = g["y"].transform(lambda s: (s.shift(1) > 0).rolling(w, min_periods=1).mean())

    week = panel["ds"].dt.isocalendar().week.astype(int)
    month = panel["ds"].dt.month.astype(int)
    panel["sin_weekofyear"] = np.sin(2 * np.pi * week / 52.0)
    panel["cos_weekofyear"] = np.cos(2 * np.pi * week / 52.0)
    panel["sin_month"] = np.sin(2 * np.pi * month / 12.0)
    panel["cos_month"] = np.cos(2 * np.pi * month / 12.0)

    panel["purchase_ds"] = panel["ds"].where(panel["y"] > 0)
    panel["first_purchase_ds"] = panel.groupby("ItemKey")["purchase_ds"].transform("min")
    panel["last_purchase_before_ds"] = panel.groupby("ItemKey")["purchase_ds"].transform(lambda s: s.ffill().shift(1))
    panel["days_since_prev_purchase"] = (panel["ds"] - panel["last_purchase_before_ds"]).dt.days
    panel["days_since_start_purchase"] = (panel["ds"] - panel["first_purchase_ds"]).dt.days
    panel = panel.drop(columns=["purchase_ds", "first_purchase_ds", "last_purchase_before_ds"])
    return panel


def reg_params(objective: str, random_state: int, n_estimators: int = 1500) -> dict:
    p = dict(
        objective=objective,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        verbosity=-1,
    )
    if objective == "tweedie":
        p["tweedie_variance_power"] = 1.3
    return p


def clf_params(random_state: int, n_estimators: int = 1500) -> dict:
    return dict(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        is_unbalance=True,
        random_state=random_state,
        verbosity=-1,
    )


def quantile_params(alpha: float, random_state: int, n_estimators: int = 600) -> dict:
    p = reg_params("quantile", random_state=random_state, n_estimators=n_estimators)
    p["alpha"] = alpha
    return p


def train_quantile_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    cat_feature_cols: list[str],
    n_estimators: int,
) -> dict[float, LGBMRegressor]:
    sample_weight = np.where(y_train > 0, 2.0, 1.0)
    models: dict[float, LGBMRegressor] = {}
    for q in (0.1, 0.5, 0.9):
        m = LGBMRegressor(**quantile_params(alpha=q, random_state=seed + int(q * 1000), n_estimators=n_estimators))
        m.fit(X_train, y_train, sample_weight=sample_weight, categorical_feature=cat_feature_cols)
        models[q] = m
    return models


def predict_quantiles(q_models: dict[float, LGBMRegressor], X: pd.DataFrame) -> np.ndarray:
    q10 = np.clip(q_models[0.1].predict(X), 0, None)
    q50 = np.clip(q_models[0.5].predict(X), 0, None)
    q90 = np.clip(q_models[0.9].predict(X), 0, None)
    q = np.column_stack([q10, q50, q90])
    return np.sort(q, axis=1)


def fit_predict_mode(
    mode: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    seed: int,
    cat_feature_cols: list[str],
) -> tuple[np.ndarray, dict[str, int]]:
    sample_weight = np.where(y_tr > 0, 2.0, 1.0)

    if mode == "direct_l2":
        m = LGBMRegressor(**reg_params("regression", seed))
        m.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weight,
            eval_set=[(X_va, y_va)],
            eval_metric="l2",
            categorical_feature=cat_feature_cols,
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        pred = np.clip(m.predict(X_va), 0, None)
        bi = int(m.best_iteration_ or m.n_estimators)
        return pred, {"direct_best_iter": bi}

    if mode == "tweedie":
        m = LGBMRegressor(**reg_params("tweedie", seed))
        m.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weight,
            eval_set=[(X_va, y_va)],
            eval_metric="tweedie",
            categorical_feature=cat_feature_cols,
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        pred = np.clip(m.predict(X_va), 0, None)
        bi = int(m.best_iteration_ or m.n_estimators)
        return pred, {"tweedie_best_iter": bi}

    if mode == "hurdle_log":
        y_occ_tr = (y_tr > 0).astype(int)
        y_occ_va = (y_va > 0).astype(int)
        occ_sw = np.where(y_occ_tr > 0, 2.0, 1.0)

        occ = LGBMClassifier(**clf_params(seed))
        occ.fit(
            X_tr,
            y_occ_tr,
            sample_weight=occ_sw,
            eval_set=[(X_va, y_occ_va)],
            eval_metric="binary_logloss",
            categorical_feature=cat_feature_cols,
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        p_occ = occ.predict_proba(X_va)[:, 1]
        occ_bi = int(occ.best_iteration_ or occ.n_estimators)

        pos_mask = y_tr > 0
        if int(pos_mask.sum()) >= 50:
            size = LGBMRegressor(**reg_params("regression", seed + 777))
            y_size_tr = np.log1p(y_tr[pos_mask])
            y_size_va = np.log1p(y_va.clip(lower=0))
            size.fit(
                X_tr.loc[pos_mask],
                y_size_tr,
                eval_set=[(X_va, y_size_va)],
                eval_metric="l2",
                categorical_feature=cat_feature_cols,
                callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
            )
            size_log = size.predict(X_va)
            size_bi = int(size.best_iteration_ or size.n_estimators)
        else:
            size_log = np.full(len(X_va), np.log1p(max(float(y_tr.mean()), 0.0)))
            size_bi = 0

        pred = np.clip(p_occ * np.expm1(size_log), 0, None)
        return pred, {"hurdle_occ_best_iter": occ_bi, "hurdle_size_best_iter": size_bi}

    raise ValueError(f"Unsupported mode: {mode}")


def train_mode_full(
    mode: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    iter_info: dict[str, int],
    seed: int,
    cat_feature_cols: list[str],
) -> dict[str, object]:
    sample_weight = np.where(y_train > 0, 2.0, 1.0)

    if mode == "direct_l2":
        p = reg_params("regression", seed, n_estimators=max(100, int(iter_info.get("direct_best_iter", 300))))
        m = LGBMRegressor(**p)
        m.fit(X_train, y_train, sample_weight=sample_weight, categorical_feature=cat_feature_cols)
        return {"mode": mode, "models": {"direct": m}}

    if mode == "tweedie":
        p = reg_params("tweedie", seed, n_estimators=max(100, int(iter_info.get("tweedie_best_iter", 300))))
        m = LGBMRegressor(**p)
        m.fit(X_train, y_train, sample_weight=sample_weight, categorical_feature=cat_feature_cols)
        return {"mode": mode, "models": {"tweedie": m}}

    if mode == "hurdle_log":
        p_occ = clf_params(seed, n_estimators=max(100, int(iter_info.get("hurdle_occ_best_iter", 300))))
        occ = LGBMClassifier(**p_occ)
        y_occ = (y_train > 0).astype(int)
        occ_sw = np.where(y_occ > 0, 2.0, 1.0)
        occ.fit(X_train, y_occ, sample_weight=occ_sw, categorical_feature=cat_feature_cols)

        pos_mask = y_train > 0
        if int(pos_mask.sum()) >= 50:
            p_size = reg_params(
                "regression",
                seed + 777,
                n_estimators=max(100, int(iter_info.get("hurdle_size_best_iter", 300))),
            )
            size = LGBMRegressor(**p_size)
            size.fit(X_train.loc[pos_mask], np.log1p(y_train[pos_mask]), categorical_feature=cat_feature_cols)
            const_log = None
        else:
            size = None
            const_log = np.log1p(max(float(y_train.mean()), 0.0))
        return {"mode": mode, "models": {"occ": occ, "size": size, "const_log": const_log}}

    raise ValueError(f"Unsupported mode: {mode}")


def predict_mode(trained: dict[str, object], X: pd.DataFrame) -> np.ndarray:
    mode = str(trained["mode"])
    models = trained["models"]
    if mode == "direct_l2":
        return np.clip(models["direct"].predict(X), 0, None)
    if mode == "tweedie":
        return np.clip(models["tweedie"].predict(X), 0, None)
    if mode == "hurdle_log":
        p_occ = models["occ"].predict_proba(X)[:, 1]
        if models["size"] is not None:
            size_log = models["size"].predict(X)
        else:
            size_log = np.full(len(X), float(models["const_log"]))
        return np.clip(p_occ * np.expm1(size_log), 0, None)
    raise ValueError(f"Unsupported mode: {mode}")


def save_level_plot(
    df: pd.DataFrame,
    x_col: str,
    actual_col: str,
    baseline_col: str,
    model_col: str,
    title: str,
    path: Path,
    show_baseline: bool = True,
    p10_col: str | None = None,
    p90_col: str | None = None,
) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(df[x_col], df[actual_col], color="#1f1f1f", linewidth=2.1, label="Actual")
    if show_baseline:
        ax.plot(
            df[x_col],
            df[baseline_col],
            color="#8c8c8c",
            linestyle=(0, (3, 2)),
            linewidth=2.0,
            label="Baseline (t-12)",
        )
    if p10_col and p90_col and p10_col in df.columns and p90_col in df.columns:
        ax.fill_between(
            df[x_col],
            df[p10_col],
            df[p90_col],
            color="#9ecae1",
            alpha=0.28,
            label="P10-P90",
        )
    ax.plot(df[x_col], df[model_col], color="#1f77b4", linewidth=2.1, label="Global panel")
    ax.set_title(title)
    ax.set_xlabel("Target month")
    ax.set_ylabel("Quantity")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=45)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def make_group_metrics(test: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    groups = test[group_col].fillna("UNK").astype(str).unique().tolist()
    for g in groups:
        d = test[test[group_col].fillna("UNK").astype(str) == g]
        by_w = (
            d.groupby("target_ds", as_index=False)
            .agg(
                y_target=("y_target", "sum"),
                pred_baseline_t12=("pred_baseline_t12", "sum"),
                pred_lgbm=("pred_lgbm", "sum"),
            )
            .sort_values("target_ds")
        )
        mae_baseline = float(np.abs(by_w["y_target"] - by_w["pred_baseline_t12"]).mean())
        mae_model = float(np.abs(by_w["y_target"] - by_w["pred_lgbm"]).mean())
        mae_den = float(np.abs(by_w["y_target"]).mean())
        rows.append(
            {
                group_col: g,
                "n_items": int(d["ItemKey"].nunique()),
                "rows": len(d),
                "target_sum": float(by_w["y_target"].sum()),
                "wmape_baseline_pct": wmape(by_w["y_target"], by_w["pred_baseline_t12"]) * 100.0,
                "wmape_model_pct": wmape(by_w["y_target"], by_w["pred_lgbm"]) * 100.0,
                "mae_baseline": mae_baseline,
                "mae_model": mae_model,
                "mae_baseline_pct": (100.0 * mae_baseline / mae_den) if mae_den > 0 else np.nan,
                "mae_model_pct": (100.0 * mae_model / mae_den) if mae_den > 0 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["wmape_improvement_rel_pct"] = 100.0 * (
        out["wmape_baseline_pct"] - out["wmape_model_pct"]
    ) / out["wmape_baseline_pct"].replace(0, np.nan)
    out["mae_improvement_rel_pct"] = 100.0 * (
        out["mae_baseline_pct"] - out["mae_model_pct"]
    ) / out["mae_baseline_pct"].replace(0, np.nan)
    return out.sort_values("target_sum", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Global panel monthly model for all items (m3).")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--test-months", type=int, default=TEST_MONTHS)
    parser.add_argument("--top-plots", type=int, default=3)
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "direct_l2", "tweedie", "hurdle_log"],
        help="Force training mode or let validation select automatically.",
    )
    parser.add_argument(
        "--macro-csv",
        type=str,
        default="",
        help="Optional macro CSV from crawler (endpoint,type,date,value).",
    )
    parser.add_argument(
        "--macro-lags",
        type=str,
        default="1,2,3,6",
        help="Comma-separated macro lags in months (example: 1,2,3,6).",
    )
    parser.add_argument(
        "--macro-leads",
        type=str,
        default="",
        help="Optional comma-separated macro leads in months (example: 1,2,3,6).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    src = root / "data" / "processed" / "monthly_features.csv"
    out_base = root / "data" / "model_lab" / "global_panel_all_m3"
    data_dir = out_base / "01_data"
    feat_dir = out_base / "02_features"
    eval_dir = out_base / "03_evaluation"
    fcst_dir = out_base / "04_forecast"
    plot_dir = out_base / "05_plots"
    for d in [data_dir, feat_dir, eval_dir, fcst_dir, plot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    usecols = [
        "ItemKey",
        "ds",
        "y",
        "sales_sek",
        "cost_sek",
        "margin_sek",
        "avg_unit_price_sek",
        "n_orders",
        "n_customers",
        "n_customer_groups",
        "n_customer_main_groups",
        "n_customer_countries",
        "n_responsible_persons",
        "n_payment_terms",
        "n_rows",
        "top_customer_share",
        "customer_hhi",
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
        "ItemNetWeight",
    ]
    head_cols = pd.read_csv(src, nrows=0).columns.tolist()
    usecols = [c for c in usecols if c in head_cols]
    wf = pd.read_csv(src, usecols=usecols, low_memory=False)
    wf["ds"] = pd.to_datetime(wf["ds"], errors="coerce")
    wf = wf.dropna(subset=["ds"]).copy()
    wf["y"] = pd.to_numeric(wf["y"], errors="coerce").fillna(0.0)

    stats = build_item_stats(wf)
    eligible = stats[(stats["n_obs_months"] >= 18) & (stats["span_months"] >= 24)].copy()
    item_keys = eligible["ItemKey"].astype(str).tolist()
    eligible.to_csv(data_dir / "eligible_items.csv", index=False)

    panel = make_full_grid_for_items(wf, item_keys)
    panel = add_time_features(panel)
    if str(args.macro_csv).strip():
        lag_steps = parse_lag_list(args.macro_lags)
        lead_steps = parse_lead_list(args.macro_leads)
        panel, macro_cols = add_macro_features_to_panel(
            panel=panel,
            macro_csv_path=Path(args.macro_csv),
            cadence="monthly",
            lag_steps=lag_steps,
            lead_steps=lead_steps,
        )
        print(f"Added macro features: {len(macro_cols)} columns from {args.macro_csv}")

    cat_cols = [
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
    present_cat = [c for c in cat_cols if c in panel.columns]
    for c in present_cat:
        panel[c] = panel[c].apply(normalize_code_value)
        panel[f"{c}_code"], _ = pd.factorize(panel[c], sort=True)

    horizon = int(args.horizon)
    test_months = int(args.test_months)
    panel["y_target"] = panel.groupby("ItemKey")["y"].shift(-horizon)
    panel["target_ds"] = panel.groupby("ItemKey")["ds"].shift(-horizon)
    panel["baseline_t12"] = panel.groupby("ItemKey")["y"].shift(12 - horizon)
    model_df = panel.dropna(subset=["y_target", "target_ds", "baseline_t12"]).copy()

    target_months = np.sort(model_df["target_ds"].unique())
    test_targets = set(target_months[-test_months:])
    min_test_target = min(test_targets)
    train = model_df[model_df["target_ds"] < min_test_target].copy()
    test = model_df[model_df["target_ds"].isin(test_targets)].copy()

    exclude = {
        "ds",
        "target_ds",
        "y_target",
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
    feature_cols = [c for c in model_df.columns if c not in exclude and pd.api.types.is_numeric_dtype(model_df[c])]
    cat_feature_cols = [c for c in feature_cols if c.endswith("_code")]

    X_train_raw = train[feature_cols].copy()
    y_train = train["y_target"].copy()
    X_test_raw = test[feature_cols].copy()
    y_test = test["y_target"].copy()
    med = X_train_raw.median(numeric_only=True)
    X_train = X_train_raw.fillna(med)
    X_test = X_test_raw.fillna(med)

    # One random validation split for fast mode selection.
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.arange(len(X_train))
    rng.shuffle(idx)
    split = int(len(idx) * 0.8)
    tr_idx = idx[:split]
    va_idx = idx[split:]
    X_tr = X_train.iloc[tr_idx]
    y_tr = y_train.iloc[tr_idx]
    X_va = X_train.iloc[va_idx]
    y_va = y_train.iloc[va_idx]
    item_va = train.iloc[va_idx]["ItemKey"].astype(str).reset_index(drop=True)
    base_va = train.iloc[va_idx]["baseline_t12"].reset_index(drop=True)
    y_va_r = y_va.reset_index(drop=True)

    candidate_modes = [args.mode] if args.mode != "auto" else ["direct_l2", "tweedie", "hurdle_log"]
    mode_rows = []
    mode_iters: dict[str, dict[str, int]] = {}
    for mode in candidate_modes:
        p_val, iter_info = fit_predict_mode(mode, X_tr, y_tr, X_va, y_va, RANDOM_STATE, cat_feature_cols)
        mode_iters[mode] = iter_info
        p_val_s = pd.Series(p_val).reset_index(drop=True)
        val_wmape_model = wmape(y_va_r, p_val_s) * 100.0
        val_wmape_base = wmape(y_va_r, base_va) * 100.0
        val_item_macro_model = macro_item_wmape(item_va, y_va_r, p_val_s) * 100.0
        val_item_macro_base = macro_item_wmape(item_va, y_va_r, base_va) * 100.0
        val_item_macro_impr = 100.0 * (val_item_macro_base - val_item_macro_model) / val_item_macro_base if val_item_macro_base else np.nan
        mode_rows.append(
            {
                "mode": mode,
                "val_wmape_pct": val_wmape_model,
                "val_wmape_baseline_pct": val_wmape_base,
                "val_item_macro_wmape_pct": val_item_macro_model,
                "val_item_macro_wmape_baseline_pct": val_item_macro_base,
                "val_item_macro_improvement_rel_pct": val_item_macro_impr,
                "val_mae": float(np.abs(y_va - p_val).mean()),
                "val_rmse": float(np.sqrt(((y_va - p_val) ** 2).mean())),
                "val_mape_pct": mape_pct(y_va, p_val_s),
                **iter_info,
            }
        )
    mode_df = pd.DataFrame(mode_rows).sort_values(
        ["val_item_macro_wmape_pct", "val_wmape_pct"],
        ascending=[True, True],
        na_position="last",
    )
    best_mode = str(mode_df.iloc[0]["mode"])
    trained = train_mode_full(
        mode=best_mode,
        X_train=X_train,
        y_train=y_train,
        iter_info=mode_iters[best_mode],
        seed=RANDOM_STATE,
        cat_feature_cols=cat_feature_cols,
    )
    iter_vals = [int(v) for v in mode_iters[best_mode].values() if int(v) > 0]
    q_n_estimators = max(200, int(np.median(iter_vals))) if iter_vals else 600
    q_models = train_quantile_models(
        X_train=X_train,
        y_train=y_train,
        seed=RANDOM_STATE + 9_999,
        cat_feature_cols=cat_feature_cols,
        n_estimators=q_n_estimators,
    )

    test["pred_baseline_t12"] = test["baseline_t12"]
    test["pred_lgbm"] = predict_mode(trained, X_test)
    q_test = predict_quantiles(q_models, X_test)
    test["pred_p10"] = q_test[:, 0]
    test["pred_p50"] = q_test[:, 1]
    test["pred_p90"] = q_test[:, 2]
    test["in_p10_p90"] = ((test["y_target"] >= test["pred_p10"]) & (test["y_target"] <= test["pred_p90"])).astype(int)
    test["ape_baseline_pct"] = np.where(
        y_test == 0, np.nan, np.abs((y_test - test["pred_baseline_t12"]) / y_test) * 100.0
    )
    test["ape_lgbm_pct"] = np.where(y_test == 0, np.nan, np.abs((y_test - test["pred_lgbm"]) / y_test) * 100.0)

    overall_summary = pd.DataFrame(
        [
            {
                "model": "baseline_t12",
                "horizon_months": horizon,
                "run_mode": args.mode,
                "items": len(item_keys),
                "test_rows": len(test),
                "test_start": test["target_ds"].min().date(),
                "test_end": test["target_ds"].max().date(),
                "wmape_pct": wmape(test["y_target"], test["pred_baseline_t12"]) * 100.0,
                "mae": float(np.abs(test["y_target"] - test["pred_baseline_t12"]).mean()),
                "rmse": float(np.sqrt(((test["y_target"] - test["pred_baseline_t12"]) ** 2).mean())),
                "mape_pct": mape_pct(test["y_target"], test["pred_baseline_t12"]),
                "p10_p90_coverage_pct": np.nan,
                "avg_band_width": np.nan,
            },
            {
                "model": f"global_panel_{best_mode}_h{horizon}",
                "horizon_months": horizon,
                "run_mode": args.mode,
                "items": len(item_keys),
                "test_rows": len(test),
                "test_start": test["target_ds"].min().date(),
                "test_end": test["target_ds"].max().date(),
                "wmape_pct": wmape(test["y_target"], test["pred_lgbm"]) * 100.0,
                "mae": float(np.abs(test["y_target"] - test["pred_lgbm"]).mean()),
                "rmse": float(np.sqrt(((test["y_target"] - test["pred_lgbm"]) ** 2).mean())),
                "mape_pct": mape_pct(test["y_target"], test["pred_lgbm"]),
                "p10_p90_coverage_pct": float(test["in_p10_p90"].mean() * 100.0),
                "avg_band_width": float((test["pred_p90"] - test["pred_p10"]).mean()),
            },
        ]
    )

    per_item = (
        test.groupby("ItemKey")
        .apply(
            lambda g: pd.Series(
                {
                    "rows": len(g),
                    "target_sum": float(g["y_target"].sum()),
                    "wmape_baseline_pct": wmape(g["y_target"], g["pred_baseline_t12"]) * 100.0,
                    "wmape_model_pct": wmape(g["y_target"], g["pred_lgbm"]) * 100.0,
                    "mae_baseline": float(np.abs(g["y_target"] - g["pred_baseline_t12"]).mean()),
                    "mae_model": float(np.abs(g["y_target"] - g["pred_lgbm"]).mean()),
                    "model_win_rate_pct": float(
                        (np.abs(g["y_target"] - g["pred_lgbm"]) < np.abs(g["y_target"] - g["pred_baseline_t12"])).mean()
                        * 100.0
                    ),
                }
            )
        )
        .reset_index()
    )
    per_item["wmape_improvement_rel_pct"] = 100.0 * (
        per_item["wmape_baseline_pct"] - per_item["wmape_model_pct"]
    ) / per_item["wmape_baseline_pct"].replace(0, np.nan)

    # Group labels are already present in test from model_df/panel.
    test["ItemGroupCode"] = test["ItemGroupCode"].apply(normalize_code_value)
    test["top_customer_key"] = test["top_customer_key"].apply(normalize_code_value)
    test["top_customer_group_code"] = test["top_customer_group_code"].apply(normalize_code_value)

    group_metrics = make_group_metrics(test, "ItemGroupCode")
    customer_metrics = make_group_metrics(test, "top_customer_key")
    customer_group_metrics = make_group_metrics(test, "top_customer_group_code")

    latest_rows = model_df.sort_values("ds").groupby("ItemKey").tail(1).copy()
    X_future = latest_rows[feature_cols].fillna(med)
    latest_rows["pred_lgbm"] = predict_mode(trained, X_future)
    q_future = predict_quantiles(q_models, X_future)
    latest_rows["pred_p10"] = q_future[:, 0]
    latest_rows["pred_p50"] = q_future[:, 1]
    latest_rows["pred_p90"] = q_future[:, 2]
    latest_rows["target_ds"] = latest_rows["ds"] + pd.DateOffset(months=horizon)
    future = latest_rows[
        ["ItemKey", "ds", "target_ds", "baseline_t12", "pred_lgbm", "pred_p10", "pred_p50", "pred_p90"]
    ].rename(
        columns={"ds": "origin_ds", "baseline_t12": "pred_baseline_t12"}
    )

    panel.to_csv(feat_dir / "global_panel_all_features_full.csv", index=False)
    mode_df.to_csv(eval_dir / "global_panel_m3_mode_selection.csv", index=False)
    overall_summary.to_csv(eval_dir / "global_panel_m3_overall_summary.csv", index=False)
    per_item.to_csv(eval_dir / "global_panel_m3_per_item_metrics.csv", index=False)
    group_metrics.to_csv(eval_dir / "global_panel_m3_item_group_metrics.csv", index=False)
    customer_metrics.to_csv(eval_dir / "global_panel_m3_customer_metrics.csv", index=False)
    customer_group_metrics.to_csv(eval_dir / "global_panel_m3_customer_group_metrics.csv", index=False)
    test[
        [
            "ItemKey",
            "ItemGroupCode",
            "top_customer_key",
            "top_customer_group_code",
            "ds",
            "target_ds",
            "y_target",
            "pred_baseline_t12",
            "pred_lgbm",
            "pred_p10",
            "pred_p50",
            "pred_p90",
            "ape_baseline_pct",
            "ape_lgbm_pct",
            "in_p10_p90",
        ]
    ].to_csv(eval_dir / "global_panel_m3_test_predictions.csv", index=False)
    future.to_csv(fcst_dir / "global_panel_m3_future_predictions.csv", index=False)

    # Plots: overall + top items + top item groups + top customers + top customer groups.
    total_test = (
        test.groupby("target_ds", as_index=False)
        .agg(
            y_target=("y_target", "sum"),
            pred_baseline_t12=("pred_baseline_t12", "sum"),
            pred_lgbm=("pred_lgbm", "sum"),
            pred_p10=("pred_p10", "sum"),
            pred_p90=("pred_p90", "sum"),
        )
        .sort_values("target_ds")
    )
    save_level_plot(
        total_test,
        x_col="target_ds",
        actual_col="y_target",
        baseline_col="pred_baseline_t12",
        model_col="pred_lgbm",
        title=f"Total (Monthly m{horizon})",
        path=plot_dir / "global_panel_m3_total_level.png",
        p10_col="pred_p10",
        p90_col="pred_p90",
    )
    save_level_plot(
        total_test,
        x_col="target_ds",
        actual_col="y_target",
        baseline_col="pred_baseline_t12",
        model_col="pred_lgbm",
        title=f"Total (Monthly m{horizon}, no baseline)",
        path=plot_dir / "global_panel_m3_total_level_no_baseline.png",
        show_baseline=False,
        p10_col="pred_p10",
        p90_col="pred_p90",
    )

    top_n = max(1, int(args.top_plots))
    top_items = per_item.sort_values("target_sum", ascending=False)["ItemKey"].head(top_n).tolist()
    for item in top_items:
        d = test[test["ItemKey"] == item].sort_values("target_ds")
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Item {item} (Monthly m{horizon})",
            path=plot_dir / f"global_panel_m3_item_{safe_slug(item)}_level.png",
            p10_col="pred_p10",
            p90_col="pred_p90",
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Item {item} (Monthly m{horizon}, no baseline)",
            path=plot_dir / f"global_panel_m3_item_{safe_slug(item)}_level_no_baseline.png",
            show_baseline=False,
            p10_col="pred_p10",
            p90_col="pred_p90",
        )

    top_groups = group_metrics.sort_values("target_sum", ascending=False)["ItemGroupCode"].head(top_n).tolist()
    for g in top_groups:
        d = (
            test[test["ItemGroupCode"] == str(g)]
            .groupby("target_ds", as_index=False)
            .agg(
                y_target=("y_target", "sum"),
                pred_baseline_t12=("pred_baseline_t12", "sum"),
                pred_lgbm=("pred_lgbm", "sum"),
                pred_p10=("pred_p10", "sum"),
                pred_p90=("pred_p90", "sum"),
            )
            .sort_values("target_ds")
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Item Group {g} (Monthly m{horizon})",
            path=plot_dir / f"global_panel_m3_itemgroup_{safe_slug(g)}_level.png",
            p10_col="pred_p10",
            p90_col="pred_p90",
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Item Group {g} (Monthly m{horizon}, no baseline)",
            path=plot_dir / f"global_panel_m3_itemgroup_{safe_slug(g)}_level_no_baseline.png",
            show_baseline=False,
            p10_col="pred_p10",
            p90_col="pred_p90",
        )

    top_customers = customer_metrics.sort_values("target_sum", ascending=False)["top_customer_key"].head(top_n).tolist()
    for c in top_customers:
        d = (
            test[test["top_customer_key"] == str(c)]
            .groupby("target_ds", as_index=False)
            .agg(
                y_target=("y_target", "sum"),
                pred_baseline_t12=("pred_baseline_t12", "sum"),
                pred_lgbm=("pred_lgbm", "sum"),
                pred_p10=("pred_p10", "sum"),
                pred_p90=("pred_p90", "sum"),
            )
            .sort_values("target_ds")
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Customer {c} (Monthly m{horizon})",
            path=plot_dir / f"global_panel_m3_customer_{safe_slug(c)}_level.png",
            p10_col="pred_p10",
            p90_col="pred_p90",
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Customer {c} (Monthly m{horizon}, no baseline)",
            path=plot_dir / f"global_panel_m3_customer_{safe_slug(c)}_level_no_baseline.png",
            show_baseline=False,
            p10_col="pred_p10",
            p90_col="pred_p90",
        )

    top_cgroups = (
        customer_group_metrics.sort_values("target_sum", ascending=False)["top_customer_group_code"].head(top_n).tolist()
    )
    for g in top_cgroups:
        d = (
            test[test["top_customer_group_code"] == str(g)]
            .groupby("target_ds", as_index=False)
            .agg(
                y_target=("y_target", "sum"),
                pred_baseline_t12=("pred_baseline_t12", "sum"),
                pred_lgbm=("pred_lgbm", "sum"),
                pred_p10=("pred_p10", "sum"),
                pred_p90=("pred_p90", "sum"),
            )
            .sort_values("target_ds")
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Customer Group {g} (Monthly m{horizon})",
            path=plot_dir / f"global_panel_m3_customergroup_{safe_slug(g)}_level.png",
            p10_col="pred_p10",
            p90_col="pred_p90",
        )
        save_level_plot(
            d,
            x_col="target_ds",
            actual_col="y_target",
            baseline_col="pred_baseline_t12",
            model_col="pred_lgbm",
            title=f"Customer Group {g} (Monthly m{horizon}, no baseline)",
            path=plot_dir / f"global_panel_m3_customergroup_{safe_slug(g)}_level_no_baseline.png",
            show_baseline=False,
            p10_col="pred_p10",
            p90_col="pred_p90",
        )

    print(f"Eligible items used: {len(item_keys):,}")
    print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")
    print("Mode selection:")
    print(mode_df.to_string(index=False))
    print(f"Selected mode: {best_mode}")
    print(f"Requested mode: {args.mode}")
    print(overall_summary.to_string(index=False))
    print(f"Saved outputs in: {out_base}")


if __name__ == "__main__":
    main()
