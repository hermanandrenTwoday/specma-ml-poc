from __future__ import annotations

from config import STEPS, check_exists, parse_smoke_args, print_plan, run_steps


# Uses existing trained/exported forecast artifacts. This is the light monthly
# refresh path for updated actuals/baseline/history and OOS routing. It does not
# retrain core or non-core models.
SCRIPTS = [
    STEPS / "fix_baseline_sales_tb_to_actual_last_year.py",
    STEPS / "fix_future_missing_core_ly_coverage.py",
    STEPS / "route_missing_core_forecast_to_ly_baseline.py",
    STEPS / "test_non_core_selective_routing.py",
    STEPS / "deploy_non_core_selective_oos_routing.py",
    STEPS / "fix_predictions_actual_history_to_invoice.py",
    STEPS / "fix_predictions_historical_baseline_coverage.py",
]


def main() -> None:
    args = parse_smoke_args("Live inference refresh without model retraining.")
    check_exists(SCRIPTS)
    if args.smoke:
        print_plan("Smoke OK: live inference refresh chain found.", SCRIPTS)
        return
    run_steps(SCRIPTS)


if __name__ == "__main__":
    main()
