from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
OUT = ROOT / "prod_pipeline" / "output" / "base_forecast"
MODULE_DIR = ROOT / "prod_pipeline" / "repro_pipeline" / "_modules"

PREDICTIONS_FILE = "predictions_all_horizons.csv"
OOS_FILE = "predictions_all_horizons_oos_current_routed.csv"
PROD_FILES = [PREDICTIONS_FILE, OOS_FILE]
PREDICTION_CORE_COLS = [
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

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import export_mode_balanced_item_customer_to_prod as base_export  # noqa: E402

base_export.RANDOM_CV_OUT = ROOT / "prod_pipeline" / "output" / "random_holdout_experiment"
base_export.EXPORT_OUT = ROOT / "prod_pipeline" / "output" / "random_holdout_prod_export"
base_export.STRATEGY = "mode_wmape_pair"
base_export.SEGMENT_COL = "segment_pair"


def backup_prod() -> Path:
    backup = ROOT / "archive" / f"prod_global_panel_monthly_before_base_export_{datetime.now():%Y%m%d_%H%M%S}"
    backup.mkdir(parents=True, exist_ok=False)
    for name in PROD_FILES:
        src = PROD / name
        if src.exists():
            shutil.copy2(src, backup / name)
    return backup


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    oos_cols = pd.read_csv(PROD / OOS_FILE, nrows=0).columns.tolist()

    base_export._build_actuals = lambda panel: pd.DataFrame()
    predictions, _ = base_export._build_full_predictions()
    oos_predictions = base_export._build_oos_predictions()

    if predictions.columns.tolist() != PREDICTION_CORE_COLS:
        raise RuntimeError("predictions_all_horizons.csv schema changed unexpectedly.")
    if oos_predictions.columns.tolist() != oos_cols:
        raise RuntimeError("predictions_all_horizons_oos_current_routed.csv schema changed unexpectedly.")

    predictions.to_csv(OUT / PREDICTIONS_FILE, index=False, float_format="%.2f")
    oos_predictions.to_csv(OUT / OOS_FILE, index=False, float_format="%.2f")

    backup = backup_prod()
    predictions.to_csv(PROD / PREDICTIONS_FILE, index=False, float_format="%.2f")
    oos_predictions.to_csv(PROD / OOS_FILE, index=False, float_format="%.2f")

    manifest = {
        "script": "prod_pipeline/prodscripts/export_base_forecast_to_prod.py",
        "strategy": base_export.STRATEGY,
        "segment_col": base_export.SEGMENT_COL,
        "random_holdout_output": str(base_export.RANDOM_CV_OUT.relative_to(ROOT)),
        "backup_dir": str(backup.relative_to(ROOT)),
        "prod_files_written": PROD_FILES,
        "prediction_rows": int(len(predictions)),
        "oos_prediction_rows": int(len(oos_predictions)),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()


