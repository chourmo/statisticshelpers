"""Allocation of demand to supply, from the cost of each pair."""

from numbers import Integral, Real
from typing import Literal, overload

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype


def _counts(values: pd.Series, name: str) -> np.ndarray:
    """Values of demand or supply, checked, as int64"""
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series")
    if not values.index.is_unique:
        raise ValueError(f"{name} index must be unique")
    if (
        is_bool_dtype(values.dtype)
        or not (is_integer_dtype(values.dtype) or is_float_dtype(values.dtype))
        or bool(values.isna().any())
    ):
        raise ValueError(f"{name} must contain non-negative integer counts")
    if is_float_dtype(values.dtype):
        floats = values.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(floats).all()
            or (floats < 0).any()
            or (floats >= 2**63).any()
            or (floats != np.floor(floats)).any()
        ):
            raise ValueError(f"{name} must contain non-negative integer counts")
    elif bool((values < 0).any()) or bool((values > np.iinfo(np.int64).max).any()):
        raise ValueError(f"{name} contains a count outside the int64 range")
    counts = values.to_numpy(dtype=np.int64, copy=True)
    if sum(map(int, counts)) > np.iinfo(np.int64).max:
        raise ValueError(f"total {name} exceeds the int64 range")
    return counts


def _candidates(costs, demand, supply, unmet, unused, max_candidates):
    """Positions in demand and supply, and cost, of the pairs to use: the
    max_candidates cheapest supplies of each demand, cheapest first"""
    if not isinstance(costs, pd.Series) or costs.index.nlevels != 2:
        raise TypeError("costs must be a Series indexed by (demand, supply)")
    if not costs.index.is_unique:
        raise ValueError("costs index must be unique")
    cost = costs.to_numpy(dtype=np.float64, na_value=np.nan)
    if not (np.isfinite(cost) & (cost >= 0)).all():
        raise ValueError("costs must be finite and non-negative")
    d = demand.index.get_indexer(costs.index.get_level_values(0))
    s = supply.index.get_indexer(costs.index.get_level_values(1))
    if (d < 0).any() or (s < 0).any():
        raise ValueError("costs must be indexed by labels of demand and supply")

    # an empty demand or supply is not a candidate
    used = np.flatnonzero((unmet[d] > 0) & (unused[s] > 0))
    used = used[np.lexsort((s[used], cost[used], d[used]))]
    d, s, cost = d[used], s[used], cost[used]
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]][: len(d)])
    rank = np.arange(len(d)) - np.repeat(starts, np.diff(np.r_[starts, len(d)]))
    keep = rank < max_candidates
    return d[keep], s[keep], cost[keep]


def _allocation_frame(allocations) -> pd.DataFrame:
    if allocations:
        return pd.concat(allocations, ignore_index=True)
    return pd.DataFrame(
        {
            "demand_pos": pd.Series(dtype="int64"),
            "supply_pos": pd.Series(dtype="int64"),
            "cost": pd.Series(dtype="float64"),
            "count": pd.Series(dtype="int64"),
        }
    )


def _proportional_allocations(supply_pos, requested, unused, rng):
    """Randomized systematic rounding of proportional shares within each supply."""
    starts = np.flatnonzero(np.r_[True, supply_pos[1:] != supply_pos[:-1]])
    ends = np.r_[starts[1:] - 1, len(supply_pos) - 1]
    cumulative = np.cumsum(requested, dtype=np.int64)
    before = cumulative - requested
    group = np.cumsum(np.r_[True, supply_pos[1:] != supply_pos[:-1]]) - 1
    offset = before[starts]
    totals = cumulative[ends] - offset
    capacities = unused[supply_pos[starts]]
    contested = capacities < totals
    allocated = requested.copy()
    if not contested.any():
        return allocated

    random_offset = np.zeros(len(starts), dtype=np.int64)
    random_offset[contested] = rng.integers(0, totals[contested])
    mask = contested[group]
    # Object arithmetic is needed only for groups whose products can overflow int64.
    for use_object in (False, True):
        selected = mask & ((totals[group] > 3_000_000_000) == use_object)
        if not selected.any():
            continue
        g = group[selected]
        dtype = object if use_object else np.int64
        cap = capacities[g].astype(dtype)
        total = totals[g].astype(dtype)
        draw = random_offset[g].astype(dtype)
        end = (cumulative[selected] - offset[g]).astype(dtype)
        start = (before[selected] - offset[g]).astype(dtype)
        allocated[selected] = (cap * end + draw) // total - (
            cap * start + draw
        ) // total
    return allocated


@overload
def match_supply_demand(
    demand: pd.Series,
    supply: pd.Series,
    costs: pd.Series,
    *,
    cost_scale: float,
    max_candidates: int = 32,
    seed: int | None = None,
    return_residuals: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def match_supply_demand(
    demand: pd.Series,
    supply: pd.Series,
    costs: pd.Series,
    *,
    cost_scale: float,
    max_candidates: int = 32,
    seed: int | None = None,
    return_residuals: Literal[True],
) -> tuple[pd.DataFrame, dict[str, pd.Series]]: ...


def match_supply_demand(
    demand: pd.Series,
    supply: pd.Series,
    costs: pd.Series,
    *,
    cost_scale: float,
    max_candidates: int = 32,
    seed: int | None = None,
    return_residuals: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Allocate demand probabilistically by cost and remaining capacity.

    Each unit of unmet demand selects among its available candidates with weight
    ``remaining_capacity * exp(-cost / cost_scale)``. Proposals exceeding
    a supply's capacity are allocated proportionally, using randomized systematic
    integer rounding. Rejected demand is resampled against remaining capacity in
    later rounds.

    Parameters
    ----------
    demand : pandas.Series
        Units to allocate, non-negative integers, with a unique index.
    supply : pandas.Series
        Capacities, non-negative integers, with a unique index.
    costs : pandas.Series
        Cost of each pair that can be matched, indexed by the labels of demand,
        then of supply: a distance, a travel time, a price or any other measure,
        finite and non-negative, that makes a pair less likely as it grows. A
        pair that is not given is never matched.
    cost_scale : float
        Increase of the cost that divides the weight by e, positive, in the unit
        of the costs.
    max_candidates : int, default 32
        Number of supplies considered for each demand, the cheapest ones with some
        capacity. It is also the maximum number of rounds.
    seed : int, optional
        For reproducible results.
    return_residuals : bool, default False
        Return the unmet demand and the unused supply too.

    Returns
    -------
    pandas.DataFrame
        One row per pair matched, with columns ``demand_index``, ``supply_index``,
        ``cost`` and ``count``. With ``return_residuals``, a tuple of it and
        of ``{"demand": unmet_demand, "supply": unused_supply}``.

    Notes
    -----
    This heuristic does not guarantee a maximum allocation; the candidate limit
    can leave feasible demand unmet. Demand is not expanded into individual units:
    the weights need O(demand rows with candidates * max_candidates) memory.

    Examples
    --------
    >>> demand = pd.Series([3], index=["home"])
    >>> supply = pd.Series([2, 2], index=["a", "b"])
    >>> costs = pd.Series(
    ...     [0.0, 1.0],
    ...     index=pd.MultiIndex.from_tuples([("home", "a"), ("home", "b")]),
    ... )
    >>> result = match_supply_demand(
    ...     demand, supply, costs, cost_scale=1, seed=42
    ... )
    >>> int(result["count"].sum())
    3
    """
    if (
        isinstance(cost_scale, (bool, np.bool_))
        or not isinstance(cost_scale, Real)
        or not np.isfinite(cost_scale)
        or cost_scale <= 0
    ):
        raise ValueError("cost_scale must be finite and positive")
    if (
        isinstance(max_candidates, (bool, np.bool_))
        or not isinstance(max_candidates, Integral)
        or max_candidates < 1
    ):
        raise ValueError("max_candidates must be a positive integer")
    if not isinstance(return_residuals, (bool, np.bool_)):
        raise TypeError("return_residuals must be a boolean")
    rng = np.random.default_rng(seed)
    unmet, unused = _counts(demand, "demand"), _counts(supply, "supply")
    total_demand, total_supply = int(unmet.sum()), int(unused.sum())
    d, s, cost = _candidates(costs, demand, supply, unmet, unused, max_candidates)
    allocations = []
    if len(d):
        starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
        group = np.cumsum(np.r_[True, d[1:] != d[:-1]]) - 1
        rank = np.arange(len(d)) - starts[group]
        indices_by_rank = [np.flatnonzero(rank == i) for i in range(rank.max() + 1)]
        demand_rows = d[starts]
        for _ in range(max_candidates):
            eligible = (unmet[d] > 0) & (unused[s] > 0)
            if not eligible.any():
                break
            cheapest = np.minimum.reduceat(np.where(eligible, cost, np.inf), starts)
            weights = np.zeros((len(starts), len(indices_by_rank)), dtype=np.float64)
            with np.errstate(over="ignore", under="ignore"):
                weights[group[eligible], rank[eligible]] = (
                    np.exp(-(cost[eligible] - cheapest[group[eligible]]) / cost_scale)
                    * unused[s[eligible]]
                )
            tail = np.cumsum(weights[:, ::-1], axis=1)[:, ::-1]
            remaining = unmet[demand_rows].copy()
            proposals = np.zeros(len(d), dtype=np.int64)
            for col, indices in enumerate(indices_by_rank):
                rows = group[indices]
                positive = (weights[rows, col] > 0) & (remaining[rows] > 0)
                indices, rows = indices[positive], rows[positive]
                if len(indices):
                    probability = np.clip(weights[rows, col] / tail[rows, col], 0, 1)
                    draw = rng.binomial(remaining[rows], probability)
                    proposals[indices] = draw
                    remaining[rows] -= draw

            chosen = np.flatnonzero(proposals)
            order = np.lexsort((d[chosen], s[chosen]))
            chosen = chosen[order]
            chosen_d, chosen_s = d[chosen], s[chosen]
            allocated = _proportional_allocations(
                chosen_s, proposals[chosen], unused, rng
            )
            positive = allocated > 0
            allocations.append(
                pd.DataFrame(
                    {
                        "demand_pos": chosen_d[positive],
                        "supply_pos": chosen_s[positive],
                        "cost": cost[chosen][positive],
                        "count": allocated[positive],
                    }
                )
            )
            np.add.at(unmet, chosen_d, -allocated)
            np.add.at(unused, chosen_s, -allocated)

    result = _allocation_frame(allocations)
    if len(result):
        result = result.groupby(
            ["demand_pos", "supply_pos", "cost"], sort=False, as_index=False
        )["count"].sum()
    result = pd.DataFrame(result)
    allocated_count = int(result.loc[:, "count"].sum()) if len(result) else 0
    unmet_count = int(unmet.sum())
    unused_count = int(unused.sum())
    if allocated_count != total_demand - unmet_count:
        raise RuntimeError("internal allocation accounting lost demand units")
    if allocated_count != total_supply - unused_count:
        raise RuntimeError("internal allocation accounting lost supply units")
    result["demand_pos"] = demand.index.take(result["demand_pos"].to_numpy())
    result["supply_pos"] = supply.index.take(result["supply_pos"].to_numpy())
    result = result.rename(
        columns={"demand_pos": "demand_index", "supply_pos": "supply_index"}
    )
    if return_residuals:
        # Return the allocator's own accounting arrays. This is the source of truth
        # and avoids reconstructing residuals by subtracting possibly duplicated rows.
        unmet_demand = pd.Series(unmet, index=demand.index, name=demand.name)
        unmet_demand = unmet_demand.astype("int64")
        unused_supply = pd.Series(unused, index=supply.index, name=supply.name)
        unused_supply = unused_supply.astype("int64")
        return result, {"demand": unmet_demand, "supply": unused_supply}
    return result
