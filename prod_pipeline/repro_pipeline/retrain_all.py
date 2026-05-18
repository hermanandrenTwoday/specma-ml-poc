from __future__ import annotations

from config import STEPS, check_exists, parse_smoke_args, print_plan, run_steps


SCRIPTS = [
    STEPS / "run_random_holdout_experiment.py",
    STEPS / "export_base_forecast_to_prod.py",
    STEPS / "enrich_predictions_with_tb.py",
    STEPS / "run_missing_core_disk_h1_h9_v2_core_features.py",
    STEPS / "deploy_missing_core_v2_h1369_enriched.py",
    STEPS / "fix_baseline_sales_tb_to_actual_last_year.py",
    STEPS / "fix_future_missing_core_ly_coverage.py",
    STEPS / "route_missing_core_forecast_to_ly_baseline.py",
    STEPS / "test_non_core_selective_routing.py",
    STEPS / "deploy_non_core_selective_oos_routing.py",
    STEPS / "fix_predictions_actual_history_to_invoice.py",
    STEPS / "fix_predictions_historical_baseline_coverage.py",
]


def main() -> None:
    args = parse_smoke_args("Full retraining and production export.")
    check_exists(SCRIPTS)
    if args.smoke:
        print_plan("Smoke OK: full retraining chain found.", SCRIPTS)
        return
    run_steps(SCRIPTS)


if __name__ == "__main__":
    main()
