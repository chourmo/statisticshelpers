# statisticshelpers

Small pandas and GeoPandas helpers for iterative proportional fitting, categorical
sampling, and spatial supply-demand allocation.

## Installation

statisticshelpers is published as a conda package on the prefix.dev `urbandev`
channel (it is not on PyPI):

```bash
pixi workspace channel add https://prefix.dev/urbandev
pixi add statisticshelpers
```

## Iterative proportional fitting

`iterative_proportional_fitting` adjusts contingency-table values so that each group matches two sets of
marginal totals.

```python
import pandas as pd
from statisticshelpers import iterative_proportional_fitting

index = pd.MultiIndex.from_tuples(
    [
        ("g", "a", "x"),
        ("g", "a", "y"),
        ("g", "b", "x"),
        ("g", "b", "y"),
    ],
    names=["group", "row", "column"],
)
values = pd.Series([25, 25, 25, 25], index=index, name="count")
marginals_1 = pd.Series(
    [60, 40],
    index=pd.MultiIndex.from_tuples(
        [("g", "a"), ("g", "b")], names=["group", "row"]
    ),
)
marginals_2 = pd.Series(
    [50, 50],
    index=pd.MultiIndex.from_tuples(
        [("g", "x"), ("g", "y")], names=["group", "column"]
    ),
)

result = iterative_proportional_fitting(
    values, marginals_1, marginals_2, "group"
)

result, diagnostics = iterative_proportional_fitting(
    values,
    marginals_1,
    marginals_2,
    "group",
    return_diagnostics=True,
)
print(diagnostics)
```

The implementation alternates NumPy row and column scaling, avoiding repeated
pandas merge and reshape operations. Convergence requires the maximum relative
row and column marginal residual to be at or below `error`; reaching
`max_iter` sets `converged=False` and does not raise. Inputs are copied and are
not mutated. Missing table combinations use a small positive value, while
explicit zero combinations remain zero.

## Categorical random choice

`random_choice` draws outcome counts from per-row ratios. It uses one
multinomial draw per dataframe row rather than expanding every count unit into
a separate row, which keeps memory and runtime proportional to dataframe rows.
Every dataframe index label must have a matching ratio index label.

```python
import pandas as pd
from statisticshelpers import random_choice

df = pd.DataFrame(
    {"draws": [2, 1]},
    index=pd.Index(["one", "two"], name="id"),
)
ratios = pd.DataFrame(
    {"A": [0.7, 0.2], "B": [0.3, 0.8]},
    index=pd.Index(["one", "two"], name="id"),
)

sample = random_choice(df, ratios, "draws", seed=42)
```

## Spatial supply-demand matching

`match_supply_demand` assigns demand units to supply locations within a maximum
planar distance. The inputs require matching projected CRS values and use the
CRS distance units for `max_distance` and `distance_scale`.

```python
import geopandas as gpd
from shapely.geometry import Point
from statisticshelpers import match_supply_demand

demand = gpd.GeoDataFrame(
    {"demand": [3]},
    geometry=[Point(0, 0)],
    crs="EPSG:3857",
)
supply = gpd.GeoDataFrame(
    {"capacity": [2, 2]},
    geometry=[Point(0, 0), Point(1, 0)],
    crs="EPSG:3857",
)

allocations, residuals = match_supply_demand(
    demand,
    supply,
    demand_col="demand",
    capacity_col="capacity",
    max_distance=10,
    distance_scale=1,
    seed=42,
    return_residuals=True,
)
```

The allocation heuristic does not guarantee a globally maximum allocation.
The candidate limit can leave feasible demand unmet.

With `return_residuals=True`, the second dictionary contains the allocator's
exact unmet-demand and unused-supply arrays. They are conservation-checked
against the returned allocation count before they are returned.

## Interactive notebook

An executable Marimo walkthrough is available at
[`notebooks/usage.py`](notebooks/usage.py).
Start it with:

```bash
pixi run -e notebook marimo edit notebooks/usage.py
```

## Development

```bash
pixi run -e test test
pixi run -e test python -m build
```

## Publishing to prefix.dev

Prefix.dev hosts conda-format packages; publishing there does not upload to
Anaconda.org. Authenticate with an account that can upload to `urbandev`:

```bash
pixi auth login prefix.dev --oauth
```

Preview the publish set:

```bash
pixi publish --dry-run --target-channel https://prefix.dev/urbandev
```

Build and publish directly to the Prefix.dev `urbandev` channel:

```bash
pixi publish --target-channel https://prefix.dev/urbandev
```

Replace the target if your channel has a different name or namespace:

```bash
pixi publish --target-channel https://prefix.dev/<namespace>/<channel>
```

