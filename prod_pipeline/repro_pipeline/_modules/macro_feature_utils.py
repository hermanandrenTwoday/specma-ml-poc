from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower()).strip("_")


def parse_step_list(raw: str) -> list[int]:
    vals: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        n = int(part)
        if n > 0:
            vals.append(n)
    return sorted(set(vals))


def parse_lag_list(raw: str) -> list[int]:
    return parse_step_list(raw)


def parse_lead_list(raw: str) -> list[int]:
    return parse_step_list(raw)


def _load_macro_wide(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"endpoint", "type", "date", "value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Macro csv missing required columns: {sorted(missing)}")

    df["type"] = df["type"].astype(str).str.lower().str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"]).copy()

    # One macro series column per endpoint URL.
    df["macro_col"] = "macro_" + df["endpoint"].astype(str).map(safe_slug)

    actual = (
        df[df["type"] == "actual"]
        .pivot_table(index="date", columns="macro_col", values="value", aggfunc="last")
        .sort_index()
    )
    forecast = (
        df[df["type"] == "forecast"]
        .pivot_table(index="date", columns="macro_col", values="value", aggfunc="last")
        .sort_index()
    )

    # Use actual when present; otherwise forecast.
    if actual.empty and forecast.empty:
        raise ValueError(f"No usable actual/forecast rows in macro csv: {csv_path}")
    if actual.empty:
        wide = forecast
    elif forecast.empty:
        wide = actual
    else:
        wide = actual.combine_first(forecast)

    wide = wide.sort_index()
    wide.index = pd.to_datetime(wide.index, errors="coerce")
    wide = wide[~wide.index.isna()]
    # Monthly convention (month start), then keep last if duplicates.
    wide.index = wide.index.to_period("M").to_timestamp(how="start")
    wide = wide.groupby(level=0).last().sort_index()
    return wide


def _align_macro_to_ds(
    macro_wide: pd.DataFrame,
    ds_values: pd.Series,
    cadence: str,
) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(ds_values, errors="coerce").dropna().unique()).sort_values()
    if len(idx) == 0:
        raise ValueError("No valid ds dates to align macro features.")

    if cadence not in {"weekly", "monthly"}:
        raise ValueError(f"Unsupported cadence: {cadence}")

    if cadence == "monthly":
        aligned = macro_wide.reindex(idx, method="ffill")
    else:
        # Weekly: use latest known monthly value (forward-fill over weekly ds).
        aligned = macro_wide.reindex(idx, method="ffill")

    aligned.index.name = "ds"
    return aligned


def add_macro_features_to_panel(
    panel: pd.DataFrame,
    macro_csv_path: Path,
    cadence: str,
    lag_steps: list[int],
    lead_steps: list[int] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    macro_wide = _load_macro_wide(macro_csv_path)
    aligned = _align_macro_to_ds(macro_wide, panel["ds"], cadence=cadence)

    out = aligned.copy()
    base_cols = list(out.columns)
    lead_steps = sorted(set([int(x) for x in (lead_steps or []) if int(x) > 0]))
    for col in base_cols:
        for lag in lag_steps:
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
        for lead in lead_steps:
            out[f"{col}_lead{lead}"] = out[col].shift(-lead)

    out = out.reset_index()
    merged = panel.merge(out, on="ds", how="left")
    macro_cols = [c for c in merged.columns if c.startswith("macro_")]
    for c in macro_cols:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    return merged, macro_cols
