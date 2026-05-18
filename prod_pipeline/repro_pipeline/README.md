# Specma Forecast Repro Pipeline

Standalone forecast pipeline. No data files are stored here.

## Entry Points

- `01_data_pipe.py`: script version of `ml-test/data_pipe.ipynb`; writes `data/processed/*` when run fully.
- `retrain_all.py`: full core + non-core retraining, export, baseline fixes, routing and backfill.
- `live_infer.py`: lightweight monthly refresh using existing forecast artifacts; updates LY baseline, history/backfill and OOS routing without retraining.
- `smoke_test.py`: validates source schemas, entrypoint chains, prod file contract and OOS model-vs-baseline.

## Run

```powershell
python prod_pipeline/repro_pipeline/smoke_test.py
python prod_pipeline/repro_pipeline/retrain_all.py
python prod_pipeline/repro_pipeline/live_infer.py
```

## Notes

- `live_infer.py` does not create a new core model. Use `retrain_all.py` when model weights need to change.
- New sparse items are handled through the non-core coverage logic during full retraining; the lightweight live path can only refresh using already exported artifacts and raw actuals.
