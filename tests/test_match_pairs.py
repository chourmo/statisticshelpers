import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from statisticshelpers import match_supply_demand


def make_frames(demand_count=3, supply_counts=(2, 2)):
    demand = gpd.GeoDataFrame(
        {"demand": [demand_count]},
        geometry=[Point(0, 0)],
        crs="EPSG:3857",
    )
    supply = gpd.GeoDataFrame(
        {"capacity": list(supply_counts)},
        geometry=[Point(0, 0), Point(1, 0)],
        crs="EPSG:3857",
    )
    return demand, supply


def test_match_allocates_and_reports_residuals():
    demand, supply = make_frames()

    result, residuals = match_supply_demand(
        demand,
        supply,
        demand_col="demand",
        capacity_col="capacity",
        max_distance=10,
        distance_scale=1,
        seed=42,
        return_residuals=True,
    )

    assert int(result.loc[:, "count"].sum()) == 3
    assert residuals["demand"].tolist() == [0]
    assert int(residuals["supply"].sum()) == 1


def test_match_is_reproducible():
    demand, supply = make_frames()
    kwargs = {
        "demand_col": "demand",
        "capacity_col": "capacity",
        "max_distance": 10,
        "distance_scale": 1,
        "seed": 7,
    }

    first = match_supply_demand(demand, supply, **kwargs)
    second = match_supply_demand(demand, supply, **kwargs)

    pd.testing.assert_frame_equal(first, second)


def test_match_reports_no_allocation_for_unreachable_demand():
    demand, supply = make_frames(demand_count=2)
    supply.geometry = [Point(10, 10), Point(11, 10)]

    result, residuals = match_supply_demand(
        demand,
        supply,
        demand_col="demand",
        capacity_col="capacity",
        max_distance=0.01,
        distance_scale=1,
        return_residuals=True,
    )

    assert result.empty
    assert residuals["demand"].tolist() == [2]
    assert residuals["supply"].tolist() == [2, 2]


def test_match_rejects_duplicate_demand_indices():
    demand, supply = make_frames()
    demand = gpd.GeoDataFrame(
        {"demand": [1, 1]},
        geometry=[Point(0, 0), Point(1, 0)],
        index=[0, 0],
        crs="EPSG:3857",
    )

    with pytest.raises(ValueError, match="demand index must be unique"):
        match_supply_demand(
            demand,
            supply,
            demand_col="demand",
            capacity_col="capacity",
            max_distance=10,
            distance_scale=1,
        )


def test_match_rejects_duplicate_supply_indices():
    demand, supply = make_frames()
    supply.index = [0, 0]

    with pytest.raises(ValueError, match="supply index must be unique"):
        match_supply_demand(
            demand,
            supply,
            demand_col="demand",
            capacity_col="capacity",
            max_distance=10,
            distance_scale=1,
        )


def test_match_rejects_missing_columns():
    demand, supply = make_frames()

    with pytest.raises(ValueError, match="demand"):
        match_supply_demand(
            demand,
            supply,
            demand_col="missing",
            capacity_col="capacity",
            max_distance=10,
            distance_scale=1,
        )
