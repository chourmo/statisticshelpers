import numpy as np
import pandas as pd
import pytest

from statisticshelpers import match_supply_demand


def make_costs(pairs, values):
    return pd.Series(values, index=pd.MultiIndex.from_tuples(pairs), dtype=float)


def make_case(demand_count=3, supply_counts=(2, 2)):
    demand = pd.Series([demand_count], index=["d"], name="demand")
    supply = pd.Series(list(supply_counts), index=["a", "b"], name="capacity")
    return demand, supply, make_costs([("d", "a"), ("d", "b")], [0, 1])


def random_case(seed=0, demands=60, supplies=40):
    """Points in a plane, with the pairs within 30"""
    rng = np.random.default_rng(seed)
    demand = pd.Series(rng.integers(0, 20, demands), index=rng.permutation(demands))
    supply = pd.Series(rng.integers(0, 20, supplies), index=rng.permutation(supplies))
    a, b = rng.random((demands, 2)) * 100, rng.random((supplies, 2)) * 100
    dist = np.hypot(*np.moveaxis(a[:, None] - b[None], 2, 0))
    i, j = np.nonzero(dist <= 30)
    index = pd.MultiIndex.from_arrays([demand.index[i], supply.index[j]])
    return demand, supply, pd.Series(dist[i, j], index=index)


def test_match_allocates_and_reports_residuals():
    result, residuals = match_supply_demand(
        *make_case(), cost_scale=1, seed=42, return_residuals=True
    )

    assert int(result["count"].sum()) == 3
    assert residuals["demand"].tolist() == [0]
    assert int(residuals["supply"].sum()) == 1
    assert residuals["demand"].name == "demand"
    assert residuals["supply"].index.tolist() == ["a", "b"]


@pytest.mark.parametrize("seed", range(3))
def test_counts_add_up(seed):
    demand, supply, costs = random_case(seed)
    result, residuals = match_supply_demand(
        demand, supply, costs, cost_scale=10, seed=seed, return_residuals=True
    )

    assert (result["count"] > 0).all()
    pairs = pd.MultiIndex.from_frame(result[["demand_index", "supply_index"]])
    assert pairs.is_unique
    assert result["cost"].tolist() == costs.loc[pairs].tolist()
    for side, values in (("demand", demand), ("supply", supply)):
        used = result.groupby(f"{side}_index")["count"].sum()
        left = values - used.reindex(values.index, fill_value=0)
        assert (left >= 0).all()
        assert residuals[side].tolist() == left.tolist()


def test_result_does_not_depend_on_the_order_of_the_pairs():
    demand, supply, costs = random_case()
    first = match_supply_demand(demand, supply, costs, cost_scale=10, seed=7)
    second = match_supply_demand(
        demand,
        supply,
        costs.sample(frac=1, random_state=1),
        cost_scale=10,
        seed=7,
    )
    pd.testing.assert_frame_equal(first, second)


def test_cheaper_supply_gets_more():
    demand, supply, costs = make_case(1000, (1000, 1000))
    result = match_supply_demand(demand, supply, costs, cost_scale=1, seed=0)
    counts = result.set_index("supply_index")["count"]
    # odds of e to 1
    assert counts["a"] / 1000 == pytest.approx(np.e / (1 + np.e), abs=0.06)


def test_only_the_cheapest_candidates():
    demand, supply, costs = make_case(4)
    result = match_supply_demand(
        demand, supply, costs, cost_scale=1, max_candidates=1, seed=0
    )
    assert result["supply_index"].tolist() == ["a"]
    assert result["count"].tolist() == [2]
    # a supply without capacity does not count
    supply["a"] = 0
    result = match_supply_demand(
        demand, supply, costs, cost_scale=1, max_candidates=1, seed=0
    )
    assert result["supply_index"].tolist() == ["b"]


def test_match_reports_no_allocation_without_pairs():
    demand, supply, costs = make_case(2)
    result, residuals = match_supply_demand(
        demand, supply, costs.iloc[:0], cost_scale=1, return_residuals=True
    )

    assert result.empty
    assert residuals["demand"].tolist() == [2]
    assert residuals["supply"].tolist() == [2, 2]


@pytest.mark.parametrize("name", ["demand", "supply"])
@pytest.mark.parametrize("count", [-1, 1.5, np.nan])
def test_match_rejects_wrong_counts(name, count):
    demand, supply, costs = make_case()
    values = {"demand": demand, "supply": supply}
    values[name] = pd.Series(float(count), index=values[name].index)
    with pytest.raises(ValueError, match=name):
        match_supply_demand(*values.values(), costs, cost_scale=1)


def test_match_rejects_duplicate_indices():
    demand, supply, costs = make_case()
    with pytest.raises(ValueError, match="demand index must be unique"):
        match_supply_demand(pd.concat([demand, demand]), supply, costs, cost_scale=1)
    with pytest.raises(ValueError, match="supply index must be unique"):
        match_supply_demand(demand, pd.concat([supply, supply]), costs, cost_scale=1)
    with pytest.raises(ValueError, match="costs index must be unique"):
        match_supply_demand(demand, supply, pd.concat([costs, costs]), cost_scale=1)


@pytest.mark.parametrize("cost", [-1, np.nan, np.inf])
def test_match_rejects_wrong_costs(cost):
    demand, supply, _ = make_case()
    costs = make_costs([("d", "a")], [cost])
    with pytest.raises(ValueError, match="finite and non-negative"):
        match_supply_demand(demand, supply, costs, cost_scale=1)


def test_match_rejects_unknown_labels():
    demand, supply, _ = make_case()
    with pytest.raises(ValueError, match="labels"):
        match_supply_demand(demand, supply, make_costs([("d", "z")], [1]), cost_scale=1)


def test_match_rejects_wrong_types():
    demand, supply, costs = make_case()
    with pytest.raises(TypeError, match="demand must be"):
        match_supply_demand(demand.to_frame(), supply, costs, cost_scale=1)
    with pytest.raises(TypeError, match="costs must be"):
        match_supply_demand(demand, supply, costs.reset_index(drop=True), cost_scale=1)
