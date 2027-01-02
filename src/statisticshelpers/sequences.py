"""Most likely sequences of states, as in a hidden Markov model."""

import numpy as np
import pandas as pd
import pyarrow as pa


def best_sequences(states: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
    """Cheapest sequence of states of each group, one state by step (Viterbi).

    Costs are added: for probabilities, give their negative logarithm. Every
    sequence moves forward at once, with one vectorized pass by step, so many
    short sequences are solved faster than a few long ones.

    Parameters
    ----------
    states : pandas.DataFrame
        The possible states, with a unique index and columns ``sequence``,
        ``step`` (0, 1, 2... without a gap in a sequence) and ``cost`` (of being
        in the state, inf if impossible).
    transitions : pandas.DataFrame
        The possible moves, with a unique index and columns ``source`` and
        ``target`` (labels of states, at successive steps of a sequence) and
        ``cost`` (inf if impossible). A move that is not given is impossible.

    Returns
    -------
    pandas.DataFrame
        The states kept, by sequence and step, with the columns of ``states``
        and ``previous`` (label of the state before) and ``transition`` (label of
        the move from it), missing at the first step. Both are Arrow-backed. A
        sequence that can not reach its last step is left out. On equal costs,
        the first state or transition given.

    Raises
    ------
    ValueError
        If a column is missing, an index has duplicates, a cost is NaN or -inf,
        a sequence has a gap in its steps, or a transition does not join
        successive steps of a sequence.

    Examples
    --------
    The state "b" is the cheapest of the first step, but leads to a costly one:

    >>> states = pd.DataFrame(
    ...     {"sequence": 0, "step": [0, 0, 1], "cost": [1.0, 0.0, 0.0]},
    ...     index=["a", "b", "c"],
    ... )
    >>> transitions = pd.DataFrame(
    ...     {"source": ["a", "b"], "target": ["c", "c"], "cost": [1.0, 5.0]}
    ... )
    >>> best_sequences(states, transitions).index.tolist()
    ['a', 'c']
    """
    sequence, step, own = _check_states(states)
    source, target, cost = _check_transitions(transitions, states, sequence, step)

    # transitions by step, then by target: a step is a slice, a target a run of it
    order = np.lexsort((target, step[target]))
    source, target, cost = source[order], target[order], cost[order]
    last_step = step.max(initial=0)
    bounds = np.searchsorted(step[target], np.arange(1, last_step + 2))

    total = np.where(step == 0, own, np.inf)
    chosen = np.full(len(states), -1)
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        if start == stop:
            continue
        value = total[source[start:stop]] + cost[start:stop]
        group = target[start:stop]
        first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
        low = np.minimum.reduceat(value, first)
        # first transition of each target at its lowest cost
        run = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(group)]))
        at = np.flatnonzero(value == low[run])
        at = at[np.r_[True, run[at][1:] != run[at][:-1]]]
        reached = np.isfinite(low)
        node = group[first][reached]
        total[node] = low[reached] + own[node]
        chosen[node] = start + at[reached]

    # from the cheapest last state of each sequence, back to its first step
    ends = np.full(sequence.max(initial=-1) + 1, 0)
    np.maximum.at(ends, sequence, step)
    last = np.flatnonzero((step == ends[sequence]) & np.isfinite(total))
    last = last[np.lexsort((last, total[last], sequence[last]))]
    now = last[np.r_[True, sequence[last][1:] != sequence[last][:-1]][: len(last)]]
    kept = [now]
    while len(now):
        before = chosen[now]
        now = source[before[before >= 0]]
        kept.append(now)
    kept = np.concatenate(kept)
    kept = kept[np.lexsort((step[kept], sequence[kept]))]

    move = chosen[kept]
    first_step = move < 0
    result = states.iloc[kept].copy()
    if len(transitions):
        previous, moved = source[move], order[move]
    else:
        previous = moved = np.zeros(len(kept), dtype=np.int64)
    result["previous"] = _labels(states.index, previous, first_step)
    result["transition"] = _labels(transitions.index, moved, first_step)
    return result


def _labels(index: pd.Index, positions: np.ndarray, missing: np.ndarray):
    """Labels at positions, Arrow-backed: an integer label is never a float."""
    taken = pa.array(index).take(pa.array(positions, mask=missing))
    return pd.arrays.ArrowExtensionArray(taken)


def _costs(frame: pd.DataFrame, name: str) -> np.ndarray:
    cost = frame["cost"].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isnan(cost).any() or (cost == -np.inf).any():
        raise ValueError(f"costs of {name} must not be missing or -inf")
    return cost


def _check_columns(frame: pd.DataFrame, name: str, columns: list[str]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} needs columns {missing}")
    if isinstance(frame.index, pd.MultiIndex) or not frame.index.is_unique:
        raise ValueError(f"the index of {name} must be unique, with one level")


def _check_states(states: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number of the sequence, step and cost of each state."""
    _check_columns(states, "states", ["sequence", "step", "cost"])
    if states[["sequence", "step"]].isna().to_numpy().any():
        raise ValueError("sequence and step must not be missing")
    sequence, _ = pd.factorize(states["sequence"], sort=True)
    step = states["step"].to_numpy(dtype=np.int64)
    if (step < 0).any():
        raise ValueError("step must not be negative")
    # as many distinct steps as the last one says
    known = pd.DataFrame({"sequence": sequence, "step": step}).drop_duplicates()
    steps = known.groupby("sequence")["step"].agg(["size", "max"])
    if (steps["size"] != steps["max"] + 1).any():
        raise ValueError("the steps of a sequence must be 0, 1, 2... without a gap")
    return sequence, step, _costs(states, "states")


def _check_transitions(
    transitions: pd.DataFrame,
    states: pd.DataFrame,
    sequence: np.ndarray,
    step: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions of the source and target states, and cost of each transition."""
    _check_columns(transitions, "transitions", ["source", "target", "cost"])
    source = states.index.get_indexer(transitions["source"])
    target = states.index.get_indexer(transitions["target"])
    if (source < 0).any() or (target < 0).any():
        raise ValueError("source and target must be labels of the index of states")
    if (sequence[source] != sequence[target]).any() or (
        step[source] + 1 != step[target]
    ).any():
        raise ValueError("a transition must join successive steps of a sequence")
    return source, target, _costs(transitions, "transitions")
