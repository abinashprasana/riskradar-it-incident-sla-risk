# Version 1, kept for the record

The original RiskRadar: one row per finished ticket, a random split, and an app
that reported in-sample metrics. Its 0.967 AUC was not a prediction result.

`scripts/run_leaky_baseline.py` still imports `data_processing.py` and
`feature_engineering.py` from here, unmodified, to reproduce that number for
comparison. Nothing else in the repository uses this folder.

The 56 MB `best_model.joblib` is no longer in the tree. `python run_train.py`
rebuilds it from here if `incident_event_log.csv` is copied in, and older commits
still contain it.
