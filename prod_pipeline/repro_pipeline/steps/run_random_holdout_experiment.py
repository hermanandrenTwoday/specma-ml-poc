from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
MODULE_DIR = ROOT / "prod_pipeline" / "repro_pipeline" / "_modules"
OUT = ROOT / "prod_pipeline" / "output" / "random_holdout_experiment"
STATIC_TEST_KEYS: set[tuple[str, str, pd.Timestamp]] | None = None

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import run_segmented_random_cv_more_candidates as mod  # noqa: E402


def row_keys(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        list(
            zip(
                df["ItemKey"].astype(str),
                df["top_customer_key"].astype(str),
                pd.to_datetime(df["target_ds"]),
            )
        ),
        index=df.index,
    )


def eligible_horizon_frame(panel: pd.DataFrame, horizon: int, args: object) -> pd.DataFrame:
    ph = panel.copy()
    ph["y_target"] = ph.groupby(mod.PAIR_KEYS)["y"].shift(-horizon)
    ph["pred_baseline_t12"] = ph.groupby(mod.PAIR_KEYS)["y"].shift(12 - horizon)
    ph["target_ds"] = ph["ds"] + pd.DateOffset(months=horizon)
    model_df = ph.dropna(subset=["y_target", "pred_baseline_t12"]).copy()
    return model_df[model_df["pair_age_months"] >= int(args.min_history_months)].copy()


def build_static_test_keys(panel: pd.DataFrame, args: object) -> set[tuple[str, str, pd.Timestamp]]:
    eligible_sets = []
    for horizon in [1, 3, 6, 9]:
        model_df = eligible_horizon_frame(panel, horizon, args)
        eligible_sets.append(set(row_keys(model_df)))
    common = set.intersection(*eligible_sets)
    keys = np.array(sorted(common), dtype=object)
    rng = np.random.default_rng(mod.RANDOM_STATE)
    rng.shuffle(keys)
    test_n = max(1, int(len(keys) * 0.20))
    test_keys = set(map(tuple, keys[:test_n]))
    pd.DataFrame(list(test_keys), columns=["ItemKey", "top_customer_key", "target_ds"]).to_csv(
        OUT / "static_random_oos_keys.csv", index=False
    )
    return test_keys


def random_prepare_horizon(panel: pd.DataFrame, horizon: int, args: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    global STATIC_TEST_KEYS
    if STATIC_TEST_KEYS is None:
        STATIC_TEST_KEYS = build_static_test_keys(panel, args)

    model_df = eligible_horizon_frame(panel, horizon, args)
    key_series = row_keys(model_df)
    is_test = key_series.isin(STATIC_TEST_KEYS)
    return model_df.loc[~is_test].copy(), model_df.loc[is_test].copy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mod.OUT = OUT
    mod.prepare_horizon = random_prepare_horizon
    mod.main()


if __name__ == "__main__":
    main()


