import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo

    import numpy as np
    import pandas as pd

    #import statisticshelpers as sh
    from src.statisticshelpers import iterative_proportional_fitting


@app.cell
def _():
    mo.md(r"""
    # Statisticshelpers: interactive examples

    This notebook explains two package functions:

    1. `iterative_proportional_fitting` adjusts a contingency table to target
       row and column totals.
    2. `match_supply_demand` allocates demand units to nearby supply
       locations.

    The examples use small datasets so that each calculation can be inspected
    directly.
    """)


@app.cell
def _():
    mo.md(r"""
    ## 1. Iterative proportional fitting

    The starting table is a small three-level pandas `Series`. Its index names
    are `group`, `row`, and `column`, and the series name is `count`.

    Two additional Series provide the row and column targets. The function
    averages each group's row and column total, then alternately scales rows
    and columns until the marginal residual is small enough.
    """)


@app.cell
def _():
    values_index = pd.MultiIndex.from_tuples(
        [
            ("g", "a", "x"),
            ("g", "a", "y"),
            ("g", "b", "x"),
            ("g", "b", "y"),
        ],
        names=["group", "row", "column"],
    )
    values = pd.Series(
        [25, 25, 25, 25],
        index=values_index,
        name="count",
    )

    row_marginals = pd.Series(
        [60, 40],
        index=pd.MultiIndex.from_tuples(
            [("g", "a"), ("g", "b")],
            names=["group", "row"],
        ),
        name="row_total",
    )

    column_marginals = pd.Series(
        [50, 50],
        index=pd.MultiIndex.from_tuples(
            [("g", "x"), ("g", "y")],
            names=["group", "column"],
        ),
        name="column_total",
    )
    return column_marginals, row_marginals, values


@app.cell
def _():
    ipf_error = mo.ui.slider(
        start=0.0001,
        stop=0.01,
        step=0.0001,
        value=0.001,
        label="Relative marginal residual threshold",
    )
    ipf_iterations = mo.ui.slider(
        start=1,
        stop=100,
        step=1,
        value=20,
        label="Maximum iterations",
    )
    mo.hstack([ipf_error, ipf_iterations], justify="start")
    return ipf_error, ipf_iterations


@app.cell
def _(column_marginals, ipf_error, ipf_iterations, row_marginals, values):
    fitted, diagnostics = iterative_proportional_fitting(
        values,
        row_marginals,
        column_marginals,
        "group",
        error=ipf_error.value,
        max_iter=ipf_iterations.value,
        return_diagnostics=True,
    )

    row_check = fitted.sum(axis=1)
    column_check = fitted.sum(axis=0)

    mo.vstack(
        [
            mo.md("### Fitted table"),
            mo.ui.table(fitted.reset_index()),
            mo.md("### Diagnostic meaning"),
            mo.ui.table(pd.DataFrame([diagnostics])),
            mo.md(
                f"""
                - Row totals: `{row_check.to_dict()}`
                - Column totals: `{column_check.to_dict()}`
                - `converged=True` means the largest relative row/column residual
                  is no greater than `{ipf_error.value}`.
                """
            ),
        ]
    )


@app.cell
def _():
    mo.md(r"""
    ## 2. Distance-based supply-demand matching

    Demand rows contain one count per location, and supply rows contain one
    capacity per location. The function uses the distances between them only,
    computed here from coordinates in metres.

    In this example:

    - `max_distance` is the search radius: further pairs are not given.
    - `distance_scale` controls how quickly candidate weight decreases.
    - `seed` makes random allocation reproducible.
    """)


@app.cell
def _():


    demand = pd.DataFrame(
        {
            "demand": [8, 5, 6],
            "name": ["North", "Center", "South"],
            "x": [0, 0, 0],
            "y": [800, 0, -800],
        },
    )
    supply = pd.DataFrame(
        {
            "capacity": [7, 6, 8],
            "name": ["Warehouse A", "Warehouse B", "Warehouse C"],
            "x": [-500, 500, 0],
            "y": [100, 100, -700],
        },
    )
    return demand, supply


@app.cell
def _():
    max_distance = mo.ui.slider(
        start=100,
        stop=2000,
        step=100,
        value=1200,
        label="Maximum distance (metres)",
    )
    distance_scale = mo.ui.slider(
        start=100,
        stop=1500,
        step=100,
        value=500,
        label="Distance scale (metres)",
    )
    mo.hstack([max_distance, distance_scale], justify="start")
    return distance_scale, max_distance


@app.cell
def _(demand, distance_scale, max_distance, supply):
    from statisticshelpers import match_supply_demand

    _pairs = demand.reset_index(names="demand_id").merge(
        supply.reset_index(names="supply_id"), how="cross"
    )
    _pairs["distance"] = np.hypot(
        _pairs["x_x"] - _pairs["x_y"], _pairs["y_x"] - _pairs["y_y"]
    )
    distances = _pairs.set_index(["demand_id", "supply_id"])["distance"]

    allocations, residuals = match_supply_demand(
        demand["demand"],
        supply["capacity"],
        distances[distances <= max_distance.value],
        cost_scale=distance_scale.value,
        seed=42,
        return_residuals=True,
    )

    mo.vstack(
        [
            mo.md("### Allocations"),
            mo.ui.table(allocations if not allocations.empty else allocations),
            mo.md("### Unmet demand"),
            mo.ui.table(residuals["demand"].rename("demand").reset_index()),
            mo.md("### Unused supply"),
            mo.ui.table(residuals["supply"].rename("supply").reset_index()),
        ]
    )


@app.cell
def _():
    mo.md(r"""
    ## Interpretation

    - A positive allocation count assigns that many demand units to a supply.
    - Residual demand is the demand not assigned within the search radius or
      after nearby capacities are exhausted.
    - Residual supply is capacity that remains unused.
    - `seed=42` makes the probabilistic allocation reproducible.

    The algorithm is a heuristic, not a guaranteed optimal transportation
    solution. Its candidate limit and search radius may intentionally leave
    feasible or optimal-looking allocations unmatched.
    """)


if __name__ == "__main__":
    app.run()
