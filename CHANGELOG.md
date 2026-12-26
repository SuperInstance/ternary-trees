# Changelog

## 0.1.1

Trees and forests fitted by 0.1.1 differ from 0.1.0's.

- `RandomForest::fit` draws real bootstrap samples. Every draw was the same row, so on 90 rows of "label = feature" accuracy was 0.33; now 1.0.
- A split needs two non-empty branches, not three, so a feature with two values can split.
- `n_features_per_split` is used; it was ignored.
- `prune` scores each node on the validation rows that reach it, not on all of them.
- `feature_importance` shuffles the column; it reversed it. A missing feature scores 0 instead of panicking.
- `information_gain` of an empty parent is 0, not NaN.
