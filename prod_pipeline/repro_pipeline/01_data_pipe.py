from __future__ import annotations
# Converted from ml-test/data_pipe.ipynb. Keep this as the script data-pipe source.


# %%
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
orders_path = DATA_DIR / "InvoicedOrders.csv"
item_path = DATA_DIR / "Dim_Item.csv"
customer_path = DATA_DIR / "Dim_Customer.csv"

order_cols_needed = [
    "ItemKey",
    "CustomerKey",
    "CalendarKey",
    "CalendarOrderDateKey",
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
    "ItemID",
    "ItemName",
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
    "CustomerResponsiblePersonName",
]


def _existing_cols(path: Path, wanted: list[str]) -> list[str]:
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    return [c for c in wanted if c in cols]


orders_usecols = _existing_cols(orders_path, order_cols_needed)
item_usecols = _existing_cols(item_path, item_cols_needed)
customer_usecols = _existing_cols(customer_path, customer_cols_needed)

if "--smoke" in sys.argv:
    missing = {
        "orders": sorted(set(["ItemKey", "CustomerKey", "CalendarKey", "QTY"]) - set(orders_usecols)),
        "item": sorted(set(["ItemKey", "ItemGroupCode"]) - set(item_usecols)),
        "customer": sorted(set(["CustomerKey", "CustomerGroupCode"]) - set(customer_usecols)),
    }
    bad = {k: v for k, v in missing.items() if v}
    if bad:
        raise RuntimeError(f"Data pipe source schema missing required columns: {bad}")
    print("Smoke OK: data-pipe notebook conversion can read required source schemas.")
    raise SystemExit(0)

invoicedOrders = pd.read_csv(orders_path, dtype=str, usecols=orders_usecols, low_memory=False)
Dim_item = pd.read_csv(item_path, dtype=str, usecols=item_usecols, low_memory=False)
Dim_customer = pd.read_csv(customer_path, dtype=str, usecols=customer_usecols, low_memory=False)

poc_df = (
    invoicedOrders
    .merge(Dim_item, on="ItemKey", how="inner")
    .merge(Dim_customer, on="CustomerKey", how="left", suffixes=("", "_customer"))
)

print(f"orders rows: {len(invoicedOrders):,}")
print(f"rows after item/customer join: {len(poc_df):,}")
print(f"columns loaded: {poc_df.shape[1]:,}")
poc_df.head()


# %%
import numpy as np
import pandas as pd

clean_df = poc_df.copy()

# Dates
for dt_col in ["CalendarKey", "CalendarOrderDateKey"]:
    if dt_col in clean_df.columns:
        clean_df[dt_col] = pd.to_datetime(clean_df[dt_col], errors="coerce")

# Numeric fields used in modeling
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
    if col in clean_df.columns:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")


def _clean_code(s: pd.Series, unknown: str = "UNKNOWN") -> pd.Series:
    out = s.fillna("").astype(str).str.strip()
    out = out.replace({"": unknown, "nan": unknown, "None": unknown, "<NA>": unknown})
    return out


# Keep categorical keys/codes clean and explicit
code_cols = [
    "ItemKey",
    "CustomerKey",
    "ItemGroupCode",
    "ItemClassificationCode",
    "ItemCountryOfOriginCode",
    "ItemPrimaryVendorCode",
    "ItemGIMCode",
    "ItemSiteContractNumber",
    "CustomerGroupCode",
    "CustomerMainGroupCode",
    "CustomerCountryCode",
    "CustomerPaymentTermCode",
    "CustomerResponsiblePersonCode",
    "CustomerResponsiblePersonName",
]
for col in code_cols:
    if col in clean_df.columns:
        clean_df[col] = _clean_code(clean_df[col])

# Hard training cutoff (remove future/outlier dates)
cutoff_date = pd.Timestamp("2026-03-31")

before_rows = len(clean_df)
clean_df = clean_df.dropna(subset=["CalendarKey", "QTY"])
clean_df = clean_df[clean_df["CalendarKey"] <= cutoff_date]
clean_df = clean_df[clean_df["ItemKey"] != "UNKNOWN"]
clean_df = clean_df[clean_df["CustomerKey"] != "UNKNOWN"]
clean_df = clean_df[~clean_df["ItemKey"].str.startswith("-")]

# SEK normalization using transaction currency + exchange rate
clean_df["SalesAmountSEK"] = clean_df.get("SalesAmountTCY", np.nan) * clean_df.get("CurrencyRate", np.nan)
clean_df["CostSEK"] = clean_df.get("CostTCY", np.nan) * clean_df.get("CurrencyRate", np.nan)
clean_df["SalesUnitPriceSEK"] = clean_df.get("SalesUnitPrice", np.nan) * clean_df.get("CurrencyRate", np.nan)

# Fallbacks when TCY/rate is missing
if "SalesAmount" in clean_df.columns:
    clean_df["SalesAmountSEK"] = clean_df["SalesAmountSEK"].fillna(clean_df["SalesAmount"])
if "Cost" in clean_df.columns:
    clean_df["CostSEK"] = clean_df["CostSEK"].fillna(clean_df["Cost"])
if "SalesUnitPrice" in clean_df.columns:
    clean_df["SalesUnitPriceSEK"] = clean_df["SalesUnitPriceSEK"].fillna(clean_df["SalesUnitPrice"])

clean_df["GrossMarginSEK"] = clean_df["SalesAmountSEK"] - clean_df["CostSEK"]
clean_df["GrossMarginPct"] = clean_df["GrossMarginSEK"] / clean_df["SalesAmountSEK"].replace(0, np.nan)

# Pseudonymize responsible person but preserve category signal.
# Prefer code when available; fallback to name.
resp_code = clean_df.get("CustomerResponsiblePersonCode", pd.Series(index=clean_df.index, dtype="object"))
resp_name = clean_df.get("CustomerResponsiblePersonName", pd.Series(index=clean_df.index, dtype="object"))

resp_code = _clean_code(resp_code)
resp_name = _clean_code(resp_name)
resp_raw = np.where(resp_code != "UNKNOWN", "CODE_" + resp_code, np.where(resp_name != "UNKNOWN", "NAME_" + resp_name, "UNKNOWN"))

resp_to_mask = {v: f"RESP_{i:04d}" for i, v in enumerate(sorted(pd.Series(resp_raw).unique()), start=1)}
clean_df["ResponsiblePersonMasked"] = pd.Series(resp_raw, index=clean_df.index).map(resp_to_mask)

# Deterministic ordering
sort_cols = [c for c in ["ItemKey", "CalendarKey", "SalesOrderKey", "LineNo"] if c in clean_df.columns]
clean_df = clean_df.sort_values(sort_cols).reset_index(drop=True)

print(f"rows before cleaning: {before_rows:,}")
print(f"rows after cleaning:  {len(clean_df):,}")
print(f"columns after cleaning: {clean_df.shape[1]:,}")
clean_df.head()


# %%
# Training data aggregates (item-level + customer context)
item_static_cols = [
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
item_static_cols = [c for c in item_static_cols if c in clean_df.columns]

item_static = (
    clean_df[["ItemKey", "CalendarKey", *item_static_cols]]
    .sort_values(["ItemKey", "CalendarKey"])
    .drop_duplicates(subset=["ItemKey"], keep="last")
    .drop(columns=["CalendarKey"])
)


def _top_code(base: pd.DataFrame, code_col: str, out_col: str) -> pd.DataFrame:
    if code_col not in base.columns:
        return pd.DataFrame(columns=["ItemKey", "ds", out_col])
    tmp = (
        base.groupby(["ItemKey", "ds", code_col], as_index=False)["QTY"]
        .sum()
        .sort_values(["ItemKey", "ds", "QTY", code_col], ascending=[True, True, False, True])
    )
    top = tmp.drop_duplicates(subset=["ItemKey", "ds"], keep="first")
    return top[["ItemKey", "ds", code_col]].rename(columns={code_col: out_col})


def aggregate_panel(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if freq == "weekly":
        period = df["CalendarKey"].dt.to_period("W").dt.start_time
    else:
        period = df["CalendarKey"].dt.to_period("M").dt.to_timestamp()

    base = df.assign(ds=period)

    panel = (
        base
        .groupby(["ItemKey", "ds"], as_index=False)
        .agg(
            y=("QTY", "sum"),
            sales_sek=("SalesAmountSEK", "sum"),
            cost_sek=("CostSEK", "sum"),
            margin_sek=("GrossMarginSEK", "sum"),
            avg_unit_price_sek=("SalesUnitPriceSEK", "mean"),
            n_orders=("SalesOrderKey", "nunique"),
            n_customers=("CustomerKey", "nunique"),
            n_customer_groups=("CustomerGroupCode", "nunique"),
            n_customer_main_groups=("CustomerMainGroupCode", "nunique"),
            n_customer_countries=("CustomerCountryCode", "nunique"),
            n_responsible_persons=("ResponsiblePersonMasked", "nunique"),
            n_payment_terms=("CustomerPaymentTermCode", "nunique"),
            n_rows=("QTY", "size"),
        )
    )

    # Customer concentration features within item-period
    cust = (
        base.groupby(["ItemKey", "ds", "CustomerKey"], as_index=False)["QTY"]
        .sum()
        .rename(columns={"QTY": "cust_qty"})
    )
    cust["period_qty"] = cust.groupby(["ItemKey", "ds"])["cust_qty"].transform("sum")
    cust["cust_share"] = cust["cust_qty"] / cust["period_qty"].replace(0, np.nan)

    cust_mix = (
        cust.groupby(["ItemKey", "ds"], as_index=False)
        .agg(
            top_customer_share=("cust_share", "max"),
            customer_hhi=("cust_share", lambda x: (x * x).sum()),
        )
    )

    # Dominant profile codes in each item-period
    top_customer_key = _top_code(base, "CustomerKey", "top_customer_key")
    top_customer_group = _top_code(base, "CustomerGroupCode", "top_customer_group_code")
    top_customer_main_group = _top_code(base, "CustomerMainGroupCode", "top_customer_main_group_code")
    top_customer_country = _top_code(base, "CustomerCountryCode", "top_customer_country_code")
    top_responsible_person = _top_code(base, "ResponsiblePersonMasked", "top_responsible_person_code")

    panel = (
        panel
        .merge(cust_mix, on=["ItemKey", "ds"], how="left")
        .merge(top_customer_key, on=["ItemKey", "ds"], how="left")
        .merge(top_customer_group, on=["ItemKey", "ds"], how="left")
        .merge(top_customer_main_group, on=["ItemKey", "ds"], how="left")
        .merge(top_customer_country, on=["ItemKey", "ds"], how="left")
        .merge(top_responsible_person, on=["ItemKey", "ds"], how="left")
        .merge(item_static, on="ItemKey", how="left")
        .sort_values(["ItemKey", "ds"])
        .reset_index(drop=True)
    )

    # Keep numerical stability for sparse periods
    panel["top_customer_share"] = panel["top_customer_share"].fillna(0.0)
    panel["customer_hhi"] = panel["customer_hhi"].fillna(0.0)
    return panel


weekly_train = aggregate_panel(clean_df, freq="weekly")
monthly_train = aggregate_panel(clean_df, freq="monthly")

print("weekly_train:", weekly_train.shape)
print("monthly_train:", monthly_train.shape)
weekly_train.head()


# %%
from pathlib import Path
import numpy as np
import pandas as pd


def add_time_features(panel: pd.DataFrame, freq: str) -> pd.DataFrame:
    panel = panel.sort_values(["ItemKey", "ds"]).reset_index(drop=True).copy()

    if freq == "weekly":
        lags = [1, 2, 3, 4, 8, 13, 26, 52]
        windows = [4, 8, 13, 26, 52]
    else:
        lags = [1, 2, 3, 6, 12]
        windows = [3, 6, 12]

    g = panel.groupby("ItemKey", group_keys=False)
    for lag in lags:
        panel[f"lag_{lag}"] = g["y"].shift(lag)

    for w in windows:
        panel[f"roll_mean_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        panel[f"roll_std_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).std())
        panel[f"roll_qty_sum_{w}"] = g["y"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum())

    week = panel["ds"].dt.isocalendar().week.astype(int)
    month = panel["ds"].dt.month.astype(int)
    panel["sin_weekofyear"] = np.sin(2 * np.pi * week / 52.0)
    panel["cos_weekofyear"] = np.cos(2 * np.pi * week / 52.0)
    panel["sin_month"] = np.sin(2 * np.pi * month / 12.0)
    panel["cos_month"] = np.cos(2 * np.pi * month / 12.0)

    def _add_recency(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.sort_values("ds").copy()
        purchase_ds = grp["ds"].where(grp["y"] > 0)
        first_purchase = purchase_ds.min()
        last_purchase_before = purchase_ds.ffill().shift(1)

        grp["days_since_prev_purchase"] = (grp["ds"] - last_purchase_before).dt.days
        grp["days_since_start_purchase"] = (grp["ds"] - first_purchase).dt.days
        return grp

    recency_parts = []
    for _, grp in panel.groupby("ItemKey", sort=False):
        recency_parts.append(_add_recency(grp))
    panel = pd.concat(recency_parts, ignore_index=True)
    return panel


weekly_features = add_time_features(weekly_train, freq="weekly")
monthly_features = add_time_features(monthly_train, freq="monthly")

out_dir = ROOT / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)

weekly_train.to_csv(out_dir / "weekly_train.csv", index=False)
monthly_train.to_csv(out_dir / "monthly_train.csv", index=False)
weekly_features.to_csv(out_dir / "weekly_features.csv", index=False)
monthly_features.to_csv(out_dir / "monthly_features.csv", index=False)

print("saved:", out_dir.resolve())
print("weekly_train:", weekly_train.shape)
print("monthly_train:", monthly_train.shape)
print("weekly_features:", weekly_features.shape)
print("monthly_features:", monthly_features.shape)
weekly_features.head()
