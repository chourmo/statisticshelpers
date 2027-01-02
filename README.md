# statisticshelpers

Small pandas helpers for iterative proportional fitting, categorical sampling,
supply-demand allocation, and sequences of states.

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

## Supply-demand matching

`match_supply_demand` assigns demand units to supply locations, from the cost of
each pair that can be matched: a distance, a travel time, a price or any other
measure that makes a pair less likely as it grows. `cost_scale` has the same unit.

```python
import pandas as pd
from statisticshelpers import match_supply_demand

demand = pd.Series([3], index=["home"])
supply = pd.Series([2, 2], index=["a", "b"])
costs = pd.Series(
    [0.0, 1.0],
    index=pd.MultiIndex.from_tuples([("home", "a"), ("home", "b")]),
)

allocations, residuals = match_supply_demand(
    demand,
    supply,
    costs,
    cost_scale=1,
    seed=42,
    return_residuals=True,
)
```

With GeoDataFrames in a projected CRS, `pairs` of geometryhelpers gives the
distances, here within 500 m:

```python
import geometryhelpers as gh

costs = gh.pairs(demand_gdf, 500, supply_gdf)["distance"]
match_supply_demand(
    demand_gdf["demand"], supply_gdf["capacity"], costs, cost_scale=200
)
```

The allocation heuristic does not guarantee a globally maximum allocation.
The candidate limit can leave feasible demand unmet.

With `return_residuals=True`, the second dictionary contains the allocator's
exact unmet-demand and unused-supply arrays. They are conservation-checked
against the returned allocation count before they are returned.

## Sequences of states

`best_sequences` chooses one state by step in each sequence, at the lowest total
cost (the Viterbi algorithm of hidden Markov models). Costs are added: use the
negative logarithm of probabilities.

```python
import pandas as pd
from statisticshelpers import best_sequences

states = pd.DataFrame(
    {"sequence": 0, "step": [0, 0, 1], "cost": [1.0, 0.0, 0.0]},
    index=["a", "b", "c"],
)
transitions = pd.DataFrame(
    {"source": ["a", "b"], "target": ["c", "c"], "cost": [1.0, 5.0]}
)
best_sequences(states, transitions)  # a, then c
```

## Development

```bash
pixi run test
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

