# Changelog

Changes of statisticshelpers, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel.

## 0.2.0 (2027-01-02)

- Breaking: `match_supply_demand` takes the demand, the supply and the costs of
  their pairs (distances, travel times or any other measure) as Series, instead
  of GeoDataFrames. `demand_col`, `capacity_col`, `max_distance` and `batch_size`
  are removed, `distance_scale` is now `cost_scale`, and the column `distance` of
  the result is `cost`. `pairs` of geometryhelpers gives the distances within a
  maximum. Same results for the same seed.
- geopandas and shapely are no longer needed.
- `best_sequences`: cheapest sequence of states of many groups at once, as the
  Viterbi algorithm of a hidden Markov model.
- Higher lower bounds, the ones of geometryhelpers, tested by the CI: Python
  3.12, numpy 2.5.1, pandas 3.0.5, pyarrow 24.
  The former ones (numpy 2.0 with shapely 2.0.0, pyarrow 20) could not be
  installed together.
- Tests on Linux, macOS and Windows; code checked by ruff.
