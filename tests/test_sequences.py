import itertools

import numpy as np
import pandas as pd
import pytest

from statisticshelpers import best_sequences


def frames(states, transitions):
    return (
        pd.DataFrame(states, columns=["id", "sequence", "step", "cost"]).set_index(
            "id"
        ),
        pd.DataFrame(transitions, columns=["source", "target", "cost"]),
    )


def total(result, transitions):
    """Total cost of each sequence of a result"""
    moves = transitions["cost"].reindex(result["transition"].to_numpy())
    cost = result["cost"].to_numpy() + moves.fillna(0).to_numpy()
    return pd.Series(cost).groupby(result["sequence"].to_numpy()).sum()


def random_case(seed, groups=200):
    """Random sequences, with the lowest cost of each from every combination"""
    rng = np.random.default_rng(seed)
    states, transitions, best = [], [], {}
    for group in range(groups):
        layers = []
        for step in range(rng.integers(1, 6)):
            ids = range(len(states), len(states) + rng.integers(1, 4))
            states += [(i, group, step, rng.random()) for i in ids]
            layers.append(ids)
        moves = {
            pair: rng.random()
            for a, b in itertools.pairwise(layers)
            for pair in itertools.product(a, b)
            if rng.random() < 0.8
        }
        transitions += [(*pair, cost) for pair, cost in moves.items()]
        best[group] = min(
            sum(states[i][3] for i in path)
            + sum(moves.get(pair, np.inf) for pair in itertools.pairwise(path))
            for path in itertools.product(*layers)
        )
    return *frames(states, transitions), pd.Series(best)


@pytest.mark.parametrize("seed", range(3))
def test_same_cost_as_every_combination(seed):
    states, transitions, best = random_case(seed)
    # the order of the rows does not matter
    states = states.sample(frac=1, random_state=seed)
    transitions = transitions.sample(frac=1, random_state=seed)
    result = best_sequences(states, transitions)

    possible = best[np.isfinite(best)]
    assert 0 < len(possible) < len(best)
    found = total(result, transitions)
    assert found.index.tolist() == possible.index.tolist()
    np.testing.assert_allclose(found, possible)


def test_states_follow_their_transitions():
    states, transitions, _ = random_case(5)
    result = best_sequences(states, transitions)
    assert not result.duplicated(["sequence", "step"]).any()
    moved = result[result["transition"].notna()]
    followed = transitions.loc[moved["transition"].to_numpy()]
    assert followed["source"].tolist() == moved["previous"].tolist()
    assert followed["target"].tolist() == moved.index.tolist()
    assert (result["previous"].isna() == (result["step"] == 0)).all()


def test_large_integer_labels_are_kept():
    big = 2**62 + 1
    states, transitions = frames([(big, 0, 0, 0.0), (big + 1, 0, 1, 0.0)], [])
    transitions = pd.DataFrame({"source": [big], "target": [big + 1], "cost": [1.0]})
    result = best_sequences(states, transitions)
    assert result["previous"].dtype == "int64[pyarrow]"
    assert result["previous"].iloc[1] == big


def test_first_one_on_equal_costs():
    states, transitions = frames(
        [("a", 0, 0, 0.0), ("b", 0, 0, 0.0), ("c", 0, 1, 0.0)],
        [("b", "c", 1.0), ("a", "c", 1.0)],
    )
    assert best_sequences(states, transitions).index.tolist() == ["b", "c"]


def test_impossible_sequence_is_left_out():
    states, transitions = frames(
        [("a", 0, 0, 0.0), ("b", 0, 1, 0.0), ("c", 1, 0, 0.0), ("d", 1, 1, 0.0)],
        [("a", "b", np.inf), ("c", "d", 2.0)],
    )
    assert best_sequences(states, transitions)["sequence"].unique().tolist() == [1]


def test_single_steps_and_empty():
    states, transitions = frames([("a", 0, 0, 2.0), ("b", 0, 0, 1.0)], [])
    result = best_sequences(states, transitions)
    assert result.index.tolist() == ["b"]
    assert result["transition"].isna().all()
    assert best_sequences(states.iloc[:0], transitions).empty


@pytest.mark.parametrize(
    "states, transitions, message",
    [
        ([("a", 0, 0, 0.0), ("b", 0, 2, 0.0)], [], "gap"),
        ([("a", 0, 1, 0.0)], [], "gap"),
        ([("a", 0, 0, np.nan)], [], "missing"),
        ([("a", 0, 0, 0.0), ("a", 0, 1, 0.0)], [], "unique"),
        ([("a", 0, 0, 0.0)], [("a", "z", 1.0)], "labels"),
        (
            [("a", 0, 0, 0.0), ("b", 1, 0, 0.0), ("c", 1, 1, 0.0)],
            [("a", "c", 1.0)],
            "successive",
        ),
        (
            [("a", 0, 0, 0.0), ("b", 0, 1, 0.0)],
            [("a", "b", -np.inf)],
            "-inf",
        ),
    ],
)
def test_wrong_input(states, transitions, message):
    with pytest.raises(ValueError, match=message):
        best_sequences(*frames(states, transitions))


def test_missing_column():
    states, transitions = frames([("a", 0, 0, 0.0)], [])
    with pytest.raises(ValueError, match="step"):
        best_sequences(states.drop(columns="step"), transitions)
