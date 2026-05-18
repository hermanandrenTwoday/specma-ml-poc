from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ["ItemKey", "top_customer_key"]

OUTPUT_PREDICTIONS_COLS = [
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
    "dominant_customer_key",
    "dominant_customer_group_code",
    "dominant_customer_main_group_code",
    "dominant_customer_country_code",
]

KEY_ALIAS_MAP = {
    "top_customer_key": "dominant_customer_key",
    "top_customer_group_code": "dominant_customer_group_code",
    "top_customer_main_group_code": "dominant_customer_main_group_code",
    "top_customer_country_code": "dominant_customer_country_code",
}


def _existing_cols(path: Path, wanted: list[str]) -> list[str]:
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    return [c for c in wanted if c in cols]


def _clean_code(s: pd.Series, unknown: str = "UNK") -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    out = out.replace({"": unknown, "nan": unknown, "None": unknown, "<NA>": unknown, "Blank": unknown})
    return out


def add_alias_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for src, alias in KEY_ALIAS_MAP.items():
        if src in out.columns and alias not in out.columns:
            out[alias] = out[src]
    return out


def _load_clean_orders_with_dims(root: Path, cutoff_date: str = "2026-03-31") -> pd.DataFrame:
    data_dir = root / "data"
    orders_path = data_dir / "InvoicedOrders.csv"
    item_path = data_dir / "Dim_Item.csv"
    customer_path = data_dir / "Dim_Customer.csv"

    order_cols_needed = [
        "ItemKey",
        "CustomerKey",
        "CalendarKey",
        "SalesOrderKey",
        "LineNo",
        "QTY",
        "SalesAmount",
        "SalesAmountTCY",
        "Cost",
        "CostTCY",
        "SalesUnitPrice",
        "CurrencyRate",
    ]
    item_cols_needed = [
        "ItemKey",
        "ItemGroupCode",
        "ItemClassificationCode",
        "ItemClassificationName",
        "ItemABC",
        "ItemNetWeight",
        "ItemCountryOfOriginCode",
        "ItemPrimaryVendorCode",
        "ItemGIMCode",
        "ItemSiteContractNumber",
    ]
    customer_cols_needed = [
        "CustomerKey",
        "CustomerGroupCode",
        "CustomerMainGroupCode",
        "CustomerCountryCode",
        "CustomerPaymentTermCode",
        "CustomerResponsiblePersonCode",
    ]

    orders_usecols = _existing_cols(orders_path, order_cols_needed)
    item_usecols = _existing_cols(item_path, item_cols_needed)
    customer_usecols = _existing_cols(customer_path, customer_cols_needed)

    orders = pd.read_csv(orders_path, dtype=str, usecols=orders_usecols, low_memory=False)
    dim_item = pd.read_csv(item_path, dtype=str, usecols=item_usecols, low_memory=False)
    dim_customer = pd.read_csv(customer_path, dtype=str, usecols=customer_usecols, low_memory=False)

    df = orders.merge(dim_item, on="ItemKey", how="left", indicator=True).merge(dim_customer, on="CustomerKey", how="left")
    df["missing_dim_item"] = df["_merge"].eq("left_only")
    df = df.drop(columns=["_merge"])

    for dt_col in ["CalendarKey"]:
        if dt_col in df.columns:
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")

    numeric_cols = [
        "QTY",
        "SalesAmount",
        "SalesAmountTCY",
        "Cost",
        "CostTCY",
        "SalesUnitPrice",
        "CurrencyRate",
        "ItemNetWeight",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    code_cols = [
        "ItemKey",
        "CustomerKey",
        "ItemGroupCode",
        "ItemClassificationCode",
        "ItemClassificationName",
        "ItemABC",
        "ItemCountryOfOriginCode",
        "ItemPrimaryVendorCode",
        "ItemGIMCode",
        "ItemSiteContractNumber",
        "CustomerGroupCode",
        "CustomerMainGroupCode",
        "CustomerCountryCode",
        "CustomerPaymentTermCode",
        "CustomerResponsiblePersonCode",
    ]
    for col in code_cols:
        if col in df.columns:
            df[col] = _clean_code(df[col])

    c = pd.Timestamp(cutoff_date)
    df = df.dropna(subset=["CalendarKey", "QTY"]).copy()
    df = df[df["CalendarKey"] <= c]
    df = df[df["ItemKey"] != "UNK"]
    df = df[df["CustomerKey"] != "UNK"]

    suffix = df["ItemKey"].astype(str).str.extract(r"(-[^-]+)$", expand=False).fillna("NO_SUFFIX")
    missing = df["missing_dim_item"].fillna(False)
    df.loc[missing, "ItemGroupCode"] = "UNMAPPED_" + suffix.loc[missing].str.replace("-", "", regex=False)
    df.loc[missing, "ItemClassificationCode"] = "UNMAPPED"
    df.loc[missing, "ItemClassificationName"] = "DIM_ITEM_MISSING"
    df.loc[missing, "ItemABC"] = "UNK"
    for col in [
        "ItemCountryOfOriginCode",
        "ItemPrimaryVendorCode",
        "ItemGIMCode",
        "ItemSiteContractNumber",
    ]:
        if col in df.columns:
            df.loc[missing, col] = "UNK"
    if "ItemNetWeight" in df.columns:
        df.loc[missing, "ItemNetWeight"] = 0.0

    df["SalesAmountSEK"] = pd.to_numeric(df.get("SalesAmountTCY", np.nan), errors="coerce") * pd.to_numeric(
        df.get("CurrencyRate", np.nan), errors="coerce"
    )
    df["CostSEK"] = pd.to_numeric(df.get("CostTCY", np.nan), errors="coerce") * pd.to_numeric(
        df.get("CurrencyRate", np.nan), errors="coerce"
    )
    df["SalesUnitPriceSEK"] = pd.to_numeric(df.get("SalesUnitPrice", np.nan), errors="coerce") * pd.to_numeric(
        df.get("CurrencyRate", np.nan), errors="coerce"
    )

    if "SalesAmount" in df.columns:
        df["SalesAmountSEK"] = df["SalesAmountSEK"].fillna(pd.to_numeric(df["SalesAmount"], errors="coerce"))
    if "Cost" in df.columns:
        df["CostSEK"] = df["CostSEK"].fillna(pd.to_numeric(df["Cost"], errors="coerce"))
    if "SalesUnitPrice" in df.columns:
        df["SalesUnitPriceSEK"] = df["SalesUnitPriceSEK"].fillna(pd.to_numeric(df["SalesUnitPrice"], errors="coerce"))

    df["GrossMarginSEK"] = df["SalesAmountSEK"] - df["CostSEK"]
    return df


def build_monthly_pair_observed(root: Path, cutoff_date: str = "2026-03-31") -> pd.DataFrame:
    base = _load_clean_orders_with_dims(root=root, cutoff_date=cutoff_date).copy()
    base["ds"] = base["CalendarKey"].dt.to_period("M").dt.to_timestamp()

    pair_cols = ["ItemKey", "CustomerKey", "ds"]
    agg_spec = {
        "QTY": "sum",
        "SalesAmountSEK": "sum",
        "CostSEK": "sum",
        "GrossMarginSEK": "sum",
        "SalesUnitPriceSEK": "mean",
        "CustomerGroupCode": "first",
        "CustomerMainGroupCode": "first",
        "CustomerCountryCode": "first",
        "CustomerPaymentTermCode": "first",
        "CustomerResponsiblePersonCode": "first",
        "ItemGroupCode": "first",
        "ItemClassificationCode": "first",
        "ItemClassificationName": "first",
        "ItemABC": "first",
        "ItemNetWeight": "first",
        "ItemCountryOfOriginCode": "first",
        "ItemPrimaryVendorCode": "first",
        "ItemGIMCode": "first",
        "ItemSiteContractNumber": "first",
    }
    if "SalesOrderKey" in base.columns:
        agg_spec["SalesOrderKey"] = pd.Series.nunique

    observed = base.groupby(pair_cols, as_index=False).agg(agg_spec)

    observed = observed.rename(
        columns={
            "CustomerKey": "top_customer_key",
            "CustomerGroupCode": "top_customer_group_code",
            "CustomerMainGroupCode": "top_customer_main_group_code",
            "CustomerCountryCode": "top_customer_country_code",
            "CustomerResponsiblePersonCode": "top_responsible_person_code",
            "QTY": "y",
            "SalesAmountSEK": "sales_sek",
            "CostSEK": "cost_sek",
            "GrossMarginSEK": "margin_sek",
            "SalesUnitPriceSEK": "avg_unit_price_sek",
            "SalesOrderKey": "n_orders",
        }
    )

    if "n_orders" not in observed.columns:
        observed["n_orders"] = 1.0

    observed["n_rows"] = 1.0
    observed["n_customers"] = 1.0
    observed["n_customer_groups"] = (observed["top_customer_group_code"].astype(str) != "UNK").astype(float)
    observed["n_customer_main_groups"] = (observed["top_customer_main_group_code"].astype(str) != "UNK").astype(float)
    observed["n_customer_countries"] = (observed["top_customer_country_code"].astype(str) != "UNK").astype(float)
    observed["n_responsible_persons"] = (observed["top_responsible_person_code"].astype(str) != "UNK").astype(float)
    observed["n_payment_terms"] = (
        observed.get("CustomerPaymentTermCode", pd.Series(index=observed.index, dtype="object")).astype(str) != "UNK"
    ).astype(float)

    period_total = observed.groupby(["ItemKey", "ds"], dropna=False)["y"].transform("sum")
    observed["top_customer_share"] = np.where(period_total != 0, observed["y"] / period_total, 0.0)
    observed["customer_hhi"] = observed.groupby(["ItemKey", "ds"], dropna=False)["top_customer_share"].transform(
        lambda x: float((x * x).sum())
    )

    ordered_cols = [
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
        "top_customer_key",
        "top_customer_group_code",
        "top_customer_main_group_code",
        "top_customer_country_code",
        "top_responsible_person_code",
        "ItemGroupCode",
        "ItemClassificationCode",
        "ItemClassificationName",
        "ItemABC",
        "ItemNetWeight",
        "ItemCountryOfOriginCode",
        "ItemPrimaryVendorCode",
        "ItemGIMCode",
        "ItemSiteContractNumber",
    ]
    ordered_cols = [c for c in ordered_cols if c in observed.columns]

    for col in ordered_cols:
        if col in observed.columns and observed[col].dtype == "object":
            observed[col] = _clean_code(observed[col])

    return observed[ordered_cols].sort_values(["ItemKey", "top_customer_key", "ds"]).reset_index(drop=True)


def build_item_stats_from_pair_observed(observed: pd.DataFrame) -> pd.DataFrame:
    item_month = (
        observed.groupby(["ItemKey", "ds"], as_index=False)["y"].sum().sort_values(["ItemKey", "ds"]).reset_index(drop=True)
    )
    stats = (
        item_month.groupby("ItemKey")
        .agg(
            n_obs_months=("ds", "count"),
            total_qty=("y", "sum"),
            first_ds=("ds", "min"),
            last_ds=("ds", "max"),
        )
        .reset_index()
    )
    stats["span_months"] = (
        (stats["last_ds"].dt.year - stats["first_ds"].dt.year) * 12
        + (stats["last_ds"].dt.month - stats["first_ds"].dt.month)
        + 1
    ).astype(int)
    stats["coverage_rate"] = stats["n_obs_months"] / stats["span_months"].replace(0, np.nan)
    return stats


def make_full_grid_for_pairs(observed: pd.DataFrame) -> pd.DataFrame:
    all_months = pd.date_range(observed["ds"].min(), observed["ds"].max(), freq="MS")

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
        "top_customer_group_code",
        "top_customer_main_group_code",
        "top_customer_country_code",
        "top_responsible_person_code",
    ]

    pairs = observed[PAIR_KEYS].drop_duplicates().reset_index(drop=True)
    if pairs.empty:
        raise ValueError("No rows created in full pair panel grid.")

    month_df = pd.DataFrame({"ds": all_months})
    panel = pairs.assign(__key=1).merge(month_df.assign(__key=1), on="__key", how="outer").drop(columns="__key")
    panel = panel.merge(observed, on=PAIR_KEYS + ["ds"], how="left")

    for c in additive_cols:
        if c in panel.columns:
            panel[c] = pd.to_numeric(panel[c], errors="coerce").fillna(0.0)
    for c in ffill_cols:
        if c in panel.columns:
            panel[c] = (
                pd.to_numeric(panel[c], errors="coerce")
                .groupby([panel["ItemKey"], panel["top_customer_key"]], sort=False)
                .ffill()
                .fillna(0.0)
            )
    present_static = [c for c in static_cols if c in observed.columns]
    if present_static:
        static = observed.groupby(PAIR_KEYS, as_index=False, dropna=False)[present_static].first()
        panel = panel.drop(columns=present_static, errors="ignore").merge(static, on=PAIR_KEYS, how="left")
        for c in present_static:
            panel[c] = panel[c].fillna("UNK").astype(str)

    panel["orders_per_customer"] = np.where(panel["n_customers"] > 0, panel["n_orders"] / panel["n_customers"], 0.0)
    panel["qty_per_order"] = np.where(panel["n_orders"] > 0, panel["y"] / panel["n_orders"], 0.0)
    panel["margin_pct"] = np.where(panel["sales_sek"] > 0, panel["margin_sek"] / panel["sales_sek"], 0.0)
    panel = panel.sort_values(PAIR_KEYS + ["ds"]).reset_index(drop=True)

    panel["pair_age_months"] = panel.groupby(PAIR_KEYS, dropna=False).cumcount()
    first_item_ds = panel.groupby("ItemKey", dropna=False)["ds"].transform("min")
    panel["item_age_months"] = (
        (panel["ds"].dt.year - first_item_ds.dt.year) * 12 + (panel["ds"].dt.month - first_item_ds.dt.month)
    ).astype(int)
    return panel


def add_time_features_pair(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(PAIR_KEYS + ["ds"]).reset_index(drop=True).copy()
    panel["__series_id"] = panel["ItemKey"].astype(str) + "||" + panel["top_customer_key"].astype(str)
    g = panel.groupby("__series_id", group_keys=False)

    lags = [1, 2, 3, 6, 9, 12, 18, 24, 36]
    windows = [3, 6, 12, 18, 24]

    for lag in lags:
        panel[f"lag_{lag}"] = g["y"].shift(lag)
    for w in windows:
        panel[f"roll_mean_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        panel[f"roll_std_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).std())
        panel[f"roll_qty_sum_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())
    for w in [3, 6, 12, 24]:
        panel[f"roll_nz_rate_{w}"] = g["y"].transform(lambda s: (s.shift(1) > 0).rolling(w, min_periods=1).mean())

    week = panel["ds"].dt.isocalendar().week.astype(int)
    month = panel["ds"].dt.month.astype(int)
    panel["sin_weekofyear"] = np.sin(2 * np.pi * week / 52.0)
    panel["cos_weekofyear"] = np.cos(2 * np.pi * week / 52.0)
    panel["sin_month"] = np.sin(2 * np.pi * month / 12.0)
    panel["cos_month"] = np.cos(2 * np.pi * month / 12.0)

    panel["purchase_ds"] = panel["ds"].where(panel["y"] > 0)
    panel["first_purchase_ds"] = panel.groupby("__series_id")["purchase_ds"].transform("min")
    panel["last_purchase_before_ds"] = panel.groupby("__series_id")["purchase_ds"].transform(
        lambda s: s.ffill().shift(1)
    )
    panel["days_since_prev_purchase"] = (panel["ds"] - panel["last_purchase_before_ds"]).dt.days
    panel["days_since_start_purchase"] = (panel["ds"] - panel["first_purchase_ds"]).dt.days

    panel = panel.drop(columns=["purchase_ds", "first_purchase_ds", "last_purchase_before_ds", "__series_id"])
    return panel


def export_scored_predictions(scored: pd.DataFrame) -> pd.DataFrame:
    out = add_alias_columns(scored)
    keep = [c for c in OUTPUT_PREDICTIONS_COLS if c in out.columns]
    return out[keep].copy()
