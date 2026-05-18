from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT / "data" / "prod" / "global_panel_monthly"
PIPELINE = ROOT / "prod_pipeline" / "repro_pipeline"
STEPS = PIPELINE / "steps"

RAW_INPUTS = [
    ROOT / "data" / "InvoicedOrders.csv",
    ROOT / "data" / "Dim_Item.csv",
    ROOT / "data" / "Dim_Customer.csv",
]

PROD_OUTPUTS = [
    PROD / "predictions_all_horizons.csv",
    PROD / "predictions_all_horizons_oos_current_routed.csv",
    PROD / "dim_item_powerbi_slim.csv",
    PROD / "fact_reserve_like_pair_scores.csv",
]


def parse_smoke_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--smoke", action="store_true", help="Validate inputs and planned steps without running heavy jobs.")
    return parser.parse_args()


def check_exists(paths: list[Path]) -> None:
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files: " + ", ".join(missing))


def run_python(script: Path) -> None:
    subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


def run_steps(scripts: list[Path]) -> None:
    check_exists(scripts)
    for script in scripts:
        run_python(script)


def print_plan(name: str, scripts: list[Path]) -> None:
    print(name)
    for script in scripts:
        print(f" - {script.relative_to(ROOT)}")

