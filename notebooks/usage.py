import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo

    import pandas as pd
    import geopandas as gpd
    from shapely.geometry import Point

    #import statisticshelpers as sh
    from src.statisticshelpers import iterative_proportional_fitting


@app.cell
def _():
    mo.md(r"""
    # Statisticshelpers: interactive examples

    This notebook explains two package functions:

    1. `iterative_proportional_fitting` adjusts a contingency table to target
       row and column totals.
    2. `match_supply_demand` allocates spatial demand units to nearby supply
       locations.

    The examples use small datasets so that each calculation can be inspected
    directly.
    """)


@app.cell
def _():
    with open("/Users/vincenttinet/Documents/GitHub/statisticshelpers/src/statisticshelpers/iterative_proportional_fitting.py", "r") as _f:
        ...

    return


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
    capacity per location. Geometry is used only when both GeoDataFrames have
    the same defined projected CRS.

    In this example:

    - `EPSG:3857` uses metres.
    - `max_distance` is the search radius.
    - `distance_scale` controls how quickly candidate weight decreases.
    - `seed` makes random allocation reproducible.
    """)


@app.cell
def _():


    demand = gpd.GeoDataFrame(
        {
            "demand": [8, 5, 6],
            "name": ["North", "Center", "South"],
        },
        geometry=[
            Point(0, 800),
            Point(0, 0),
            Point(0, -800),
        ],
        crs="EPSG:3857",
    )
    supply = gpd.GeoDataFrame(
        {
            "capacity": [7, 6, 8],
            "name": ["Warehouse A", "Warehouse B", "Warehouse C"],
        },
        geometry=[
            Point(-500, 100),
            Point(500, 100),
            Point(0, -700),
        ],
        crs="EPSG:3857",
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

    allocations, residuals = match_supply_demand(
        demand,
        supply,
        demand_col="demand",
        capacity_col="capacity",
        max_distance=max_distance.value,
        distance_scale=distance_scale.value,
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
