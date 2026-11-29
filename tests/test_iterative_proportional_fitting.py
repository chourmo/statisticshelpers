import pandas as pd
import pytest

from statisticshelpers import iterative_proportional_fitting, random_choice


def ipf_inputs():
    values = pd.Series(
        [25, 25, 25, 25],
        index=pd.MultiIndex.from_tuples(
            [
                ("g", "a", "x"),
                ("g", "a", "y"),
                ("g", "b", "x"),
                ("g", "b", "y"),
            ],
            names=["group", "row", "column"],
        ),
        name="count",
    )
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
    return values, marginals_1, marginals_2


def test_iterative_proportional_fitting_marginals():
    values, marginals_1, marginals_2 = ipf_inputs()

    result = iterative_proportional_fitting(
        values, marginals_1, marginals_2, "group"
    )

    assert result.sum(axis=1).tolist() == [60, 40]
    assert result.sum(axis=0).tolist() == [50, 50]


def test_iterative_proportional_fitting_diagnostics():
    values, marginals_1, marginals_2 = ipf_inputs()

    result, diagnostics = iterative_proportional_fitting(
        values,
        marginals_1,
        marginals_2,
        "group",
        return_diagnostics=True,
    )

    assert len(result) == 2
    assert diagnostics["iterations"] >= 1
    assert diagnostics["error"] >= 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"error": 0}, "error must be finite"),
        ({"max_iter": 0}, "max_iter must be"),
    ],
)
def test_iterative_proportional_fitting_invalid_controls(kwargs, message):
    values, marginals_1, marginals_2 = ipf_inputs()

    with pytest.raises(ValueError, match=message):
        iterative_proportional_fitting(
            values, marginals_1, marginals_2, "group", **kwargs
        )


def test_random_choice_is_reproducible_and_normalizes_ratios():
    df = pd.DataFrame(
        {"draws": [20, 10]},
        index=pd.Index(["one", "two"], name="id"),
    )
    ratio = pd.DataFrame(
        {"A": [7, 1], "B": [3, 9]},
        index=pd.Index(["one", "two"], name="id"),
    )

    first = random_choice(df, ratio, "draws", seed=42)
    second = random_choice(df, ratio, "draws", seed=42)

    pd.testing.assert_frame_equal(first, second)
    assert (first[["A", "B"]].sum(axis=1) == first["draws"]).all()


@pytest.mark.parametrize(
    "ratio",
    [
        pd.DataFrame(
            {"A": [-1, 1], "B": [2, 1]},
            index=pd.Index(["one", "two"], name="id"),
        ),
        pd.DataFrame(
            {"A": [0, 0], "B": [0, 0]},
            index=pd.Index(["one", "two"], name="id"),
        ),
    ],
)
def test_random_choice_rejects_invalid_ratios(ratio):
    df = pd.DataFrame(
        {"draws": [1, 1]},
        index=pd.Index(["one", "two"], name="id"),
    )

    with pytest.raises(ValueError):
        random_choice(df, ratio, "draws")


def test_random_choice_rejects_missing_ratio_rows():
    df = pd.DataFrame(
        {"draws": [1, 1]},
        index=pd.Index(["one", "two"], name="id"),
    )
    ratio = pd.DataFrame(
        {"A": [1.0], "B": [1.0]},
        index=pd.Index(["one"], name="id"),
    )

    with pytest.raises(ValueError, match="ratio is missing"):
        random_choice(df, ratio, "draws")


def test_random_choice_rejects_boolean_and_fractional_counts():
    ratio = pd.DataFrame(
        {"A": [1.0], "B": [1.0]},
        index=pd.Index(["one"], name="id"),
    )

    for counts in ([True], [1.5]):
        df = pd.DataFrame(
            {"draws": counts},
            index=pd.Index(["one"], name="id"),
        )
        with pytest.raises(ValueError):
            random_choice(df, ratio, "draws")


def test_iterative_proportional_fitting_rejects_string_values():
    values, marginals_1, marginals_2 = ipf_inputs()
    values = values.astype(str)

    with pytest.raises(TypeError, match="numeric"):
        iterative_proportional_fitting(
            values, marginals_1, marginals_2, "group"
        )


def test_iterative_proportional_fitting_rejects_duplicate_marginal_index():
    values, marginals_1, marginals_2 = ipf_inputs()
    marginals_1 = pd.concat([marginals_1, marginals_1.iloc[:1]])

    with pytest.raises(ValueError, match="unique"):
        iterative_proportional_fitting(
            values, marginals_1, marginals_2, "group"
        )


def test_iterative_proportional_fitting_reports_nonconvergence():
    values, marginals_1, marginals_2 = ipf_inputs()

    _, diagnostics = iterative_proportional_fitting(
        values,
        marginals_1,
        marginals_2,
        "group",
        max_iter=1,
        return_diagnostics=True,
    )

    assert diagnostics["iterations"] == 1
    assert "row_error" in diagnostics
    assert "column_error" in diagnostics
