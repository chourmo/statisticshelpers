import logging
from typing import Literal, overload

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype

logger = logging.getLogger(__name__)


def _validate_input(values, marginals_1, marginals_2, group_column, error, max_iter):
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a pandas Series")
    for name, marginal in (("marginals_1", marginals_1), ("marginals_2", marginals_2)):
        if not isinstance(marginal, pd.Series):
            raise TypeError(f"{name} must be a pandas Series")
        if marginal.empty:
            raise ValueError(f"{name} must not be empty")
    if not isinstance(values.index, pd.MultiIndex):
        raise TypeError("values must have a MultiIndex")
    for name, marginal in (("marginals_1", marginals_1), ("marginals_2", marginals_2)):
        if not isinstance(marginal.index, pd.MultiIndex):
            raise TypeError(f"{name} must have a MultiIndex")
    if (
        isinstance(error, (bool, np.bool_))
        or not isinstance(error, (int, float, np.integer, np.floating))
        or not np.isfinite(error)
        or error <= 0
    ):
        raise ValueError("error must be finite and positive")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
    ):
        raise ValueError("max_iter must be a positive integer")
    for name, series in (
        ("values", values),
        ("marginals_1", marginals_1),
        ("marginals_2", marginals_2),
    ):
        if is_bool_dtype(series.dtype) or not (
            is_integer_dtype(series.dtype) or is_float_dtype(series.dtype)
        ):
            raise TypeError(f"{name} must contain numeric, non-boolean values")
        try:
            numeric = series.to_numpy(dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError(f"{name} must contain numeric values") from None
        if not np.isfinite(numeric).all() or (numeric < 0).any():
            raise ValueError(f"{name} must contain finite non-negative values")
    for name, marginal in (("marginals_1", marginals_1), ("marginals_2", marginals_2)):
        if group_column not in marginal.index.names:
            raise ValueError(f"{name} must contain {group_column!r} in its index")
    if group_column not in values.index.names:
        raise ValueError(f"values must contain {group_column!r} in its index")
    for name, marginal in (("marginals_1", marginals_1), ("marginals_2", marginals_2)):
        totals = marginal.groupby(level=group_column).sum()
        if (totals <= 0).any():
            raise ValueError(f"{name} must have a positive total in every group")
    groups_1 = marginals_1.groupby(level=group_column).sum().index
    groups_2 = marginals_2.groupby(level=group_column).sum().index
    if not groups_1.equals(groups_2):
        raise ValueError("marginals_1 and marginals_2 must contain the same groups")
    if values.index.has_duplicates:
        raise ValueError("values index must be unique")
    if marginals_1.index.has_duplicates:
        raise ValueError("marginals_1 index must be unique")
    if marginals_2.index.has_duplicates:
        raise ValueError("marginals_2 index must be unique")
    if len(marginals_1.index.names) != 2 or len(marginals_2.index.names) != 2:
        raise ValueError(
            "marginals_1 and marginals_2 must each contain only "
            "the group level and one marginal level"
        )
    if len(values.index.names) != 3:
        raise ValueError("values must contain group, row, and column levels")
    row_names = [name for name in marginals_1.index.names if name != group_column]
    column_names = [name for name in marginals_2.index.names if name != group_column]
    if len(row_names) != 1 or len(column_names) != 1:
        raise ValueError(
            "iterative proportional fitting requires one row level and one column level"
        )
    row_name, column_name = row_names[0], column_names[0]
    if set(values.index.names) != {group_column, row_name, column_name}:
        raise ValueError(
            "values index names must contain the group, row, and column levels"
        )


@overload
def iterative_proportional_fitting(
    values: pd.Series,
    marginals_1: pd.Series,
    marginals_2: pd.Series,
    group_column: str,
    error: float = 0.001,
    max_iter: int = 100,
    *,
    return_diagnostics: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def iterative_proportional_fitting(
    values: pd.Series,
    marginals_1: pd.Series,
    marginals_2: pd.Series,
    group_column: str,
    error: float = 0.001,
    max_iter: int = 100,
    *,
    return_diagnostics: Literal[True],
) -> tuple[pd.DataFrame, dict[str, bool | int | float]]: ...


def iterative_proportional_fitting(
    values,
    marginals_1,
    marginals_2,
    group_column,
    error=0.001,
    max_iter=100,
    *,
    return_diagnostics=False,
):
    """
    Fit a two-dimensional contingency table to two sets of group marginals.

    Parameters
    ----------
    values : pandas.Series
        A MultiIndex Series with exactly ``group_column``, one row level, and
        one column level. Positive values may be sparse; missing combinations
        receive a small positive minimum. Series values must be finite and
        non-negative.
    marginals_1 : pandas.Series
        Row totals indexed by ``group_column`` and one row level.
    marginals_2 : pandas.Series
        Column totals indexed by ``group_column`` and one column level.
    group_column : str
        Name shared by the three indexes.
    error : float, default=0.001
        Maximum relative marginal residual allowed for convergence.
    max_iter : int, default=100
        Maximum number of alternating row/column scaling passes.
    return_diagnostics : bool, default=False
        When true, return ``(result, diagnostics)`` instead of only ``result``.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, dict]
        The fitted table, optionally accompanied by convergence diagnostics.

    Notes
    -----
    The two marginal totals are averaged independently in every group. Missing
    and explicit zero marginals are replaced by ``minimum``; explicit zero
    cells retain iterative proportional fitting's standard scale-zero behavior.
    The function checks
    marginal residuals directly rather than relying only on iteration stability.
    """

    _validate_input(values, marginals_1, marginals_2, group_column, error, max_iter)

    row_name = next(name for name in marginals_1.index.names if name != group_column)
    column_name = next(name for name in marginals_2.index.names if name != group_column)

    # Work on float copies; this prevents caller mutation and object/string arithmetic.
    values = values.astype("float64")
    marginals_1 = marginals_1.astype("float64")
    marginals_2 = marginals_2.astype("float64")
    values_lookup = values.copy()
    values_lookup.index = values_lookup.index.reorder_levels(
        [group_column, row_name, column_name]
    )

    positive_marginals = np.concatenate(
        (
            marginals_1[marginals_1 > 0].to_numpy(),
            marginals_2[marginals_2 > 0].to_numpy(),
        )
    )
    minimum = float(positive_marginals.min() / 100.0)

    groups = marginals_1.groupby(level=group_column).sum().index
    rows = marginals_1.index.get_level_values(row_name).drop_duplicates()
    columns = marginals_2.index.get_level_values(column_name).drop_duplicates()

    # Build a matrix for each group. Sparse combinations are initialized to the
    # The documented small positive value lets fitting scale sparse zero rows.
    fitted_groups = []
    row_targets_by_group = {}
    column_targets_by_group = {}

    for group in groups:
        group_rows = marginals_1.xs(group, level=group_column).reindex(rows).fillna(0.0)
        group_columns = (
            marginals_2.xs(group, level=group_column).reindex(columns).fillna(0.0)
        )
        row_total_1 = float(group_rows.sum())
        column_total_2 = float(group_columns.sum())
        target_total = (row_total_1 + column_total_2) / 2.0

        row_targets = group_rows * (target_total / row_total_1)
        column_targets = group_columns * (target_total / column_total_2)
        row_targets = row_targets.where(row_targets >= minimum, minimum)
        column_targets = column_targets.where(column_targets >= minimum, minimum)

        # Re-normalize targets if zeros or values below minimum were replaced.
        row_targets = row_targets * (target_total / row_targets.sum())
        column_targets = column_targets * (target_total / column_targets.sum())
        row_targets_by_group[group] = row_targets
        column_targets_by_group[group] = column_targets

        matrix = np.full((len(rows), len(columns)), minimum, dtype=np.float64)
        for row_position, row in enumerate(rows):
            for column_position, column in enumerate(columns):
                key = (group, row, column)
                if key in values_lookup.index:
                    value = float(values_lookup.loc[key])
                    matrix[row_position, column_position] = (
                        0.0 if value == 0.0 else max(value, minimum)
                    )
        fitted_groups.append((group, matrix))

    iterations = 0
    converged = False
    row_error = float("inf")
    column_error = float("inf")

    for iterations in range(1, max_iter + 1):  # noqa: B007 (read after the loop)
        for group, matrix in fitted_groups:
            row_targets = row_targets_by_group[group].to_numpy(dtype=np.float64)
            column_targets = column_targets_by_group[group].to_numpy(dtype=np.float64)

            row_sums = matrix.sum(axis=1)
            positive_rows = row_sums > 0
            matrix[positive_rows] *= (
                row_targets[positive_rows] / row_sums[positive_rows]
            )[:, None]

            column_sums = matrix.sum(axis=0)
            positive_columns = column_sums > 0
            matrix[:, positive_columns] *= (
                column_targets[positive_columns] / column_sums[positive_columns]
            )

        row_error = 0.0
        column_error = 0.0
        for group, matrix in fitted_groups:
            row_targets = row_targets_by_group[group].to_numpy(dtype=np.float64)
            column_targets = column_targets_by_group[group].to_numpy(dtype=np.float64)
            row_sums = matrix.sum(axis=1)
            column_sums = matrix.sum(axis=0)
            row_error = max(
                row_error,
                float(
                    np.max(
                        np.abs(row_sums - row_targets)
                        / np.maximum(row_targets, minimum)
                    )
                ),
            )
            column_error = max(
                column_error,
                float(
                    np.max(
                        np.abs(column_sums - column_targets)
                        / np.maximum(column_targets, minimum)
                    )
                ),
            )

        if max(row_error, column_error) <= error:
            converged = True
            break

    # Rebuild the same public shape: MultiIndex rows and marginal column labels.
    index_tuples = []
    result_matrices = []
    for group, matrix in fitted_groups:
        for row_position, row in enumerate(rows):
            index_tuples.append((group, row))
            result_matrices.append(matrix[row_position])
    result_index = pd.MultiIndex.from_tuples(
        index_tuples, names=[group_column, row_name]
    )
    result = pd.DataFrame(
        np.asarray(result_matrices),
        index=result_index,
        columns=pd.Index(columns, name=column_name),
    )

    if converged:
        logger.info(
            "Iterative proportional fitting solved on marginal residual "
            "criterion at iteration %d",
            iterations,
        )
    else:
        logger.warning(
            "Iterative proportional fitting reached max iteration %d; "
            "row error=%s, column error=%s",
            max_iter,
            row_error,
            column_error,
        )

    if return_diagnostics:
        diagnostics = {
            "converged": converged,
            "iterations": iterations,
            "error": float(max(row_error, column_error)),
            "row_error": float(row_error),
            "column_error": float(column_error),
        }
        return result, diagnostics
    return result


def _to_probabilities(df):
    results = df.reset_index()
    columns = list(df.columns.values)
    if not columns:
        raise ValueError("ratio must contain at least one outcome column")
    numeric = results[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError("ratio values must be finite and non-negative")
    sums = numeric.sum(axis=1)
    if (sums <= 0).any():
        raise ValueError("each ratio row must have a positive total")
    probabilities = numeric / sums[:, None]
    # The final renormalization removes only floating-point accumulation drift.
    probabilities[:, -1] += 1.0 - probabilities.sum(axis=1)
    for position, name in enumerate(columns):
        results[name] = probabilities[:, position]
    return results.set_index(df.index.names)


def random_choice(
    df: pd.DataFrame,
    ratio: pd.DataFrame,
    size_column: str,
    *,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Draw outcome counts from per-row probability ratios.

    ``df`` may contain multiple draws through ``size_column``. Every data index
    label must have one ratio row. The function uses a multinomial draw per
    unique data row, avoiding the memory cost of expanding every unit into a
    separate dataframe row. Use ``seed`` for reproducible integer assignments.
    """
    if not isinstance(df, pd.DataFrame) or not isinstance(ratio, pd.DataFrame):
        raise TypeError("df and ratio must be pandas DataFrames")
    if size_column not in df.columns:
        raise ValueError(f"{size_column!r} must be a column in df")
    if not df.index.is_unique:
        raise ValueError("df index must be unique")
    if not ratio.index.is_unique:
        raise ValueError("ratio index must be unique")
    if df.index.names != ratio.index.names:
        raise ValueError("df and ratio must have matching index names")
    missing = df.index.difference(ratio.index)
    if len(missing):
        raise ValueError(f"ratio is missing rows for df index labels: {list(missing)}")
    if is_bool_dtype(df[size_column].dtype):
        raise ValueError(f"{size_column!r} must contain non-negative integer counts")
    try:
        sizes = df[size_column].to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"{size_column!r} must contain non-negative integer counts"
        ) from None
    if (
        pd.isna(sizes).any()
        or not np.isfinite(sizes).all()
        or (sizes < 0).any()
        or (sizes != np.floor(sizes)).any()
        or (sizes > np.iinfo(np.int64).max).any()
    ):
        raise ValueError(f"{size_column!r} must contain non-negative integer counts")

    corrected_ratios = _to_probabilities(ratio)
    rng = np.random.default_rng(seed)

    # Copying once avoids a merge and preserves every original df column and index.
    results = df.copy()
    outcome_columns = list(ratio.columns)
    for column in outcome_columns:
        results[column] = pd.Series(0, index=results.index, dtype="int64")

    probabilities = corrected_ratios.reindex(results.index)
    for position in range(len(results)):
        count = int(sizes[position])
        if count == 0:
            continue
        row_probabilities = probabilities.iloc[position].to_numpy(dtype=np.float64)
        # Multinomial draws preserve the exact requested count without unit expansion.
        draws = rng.multinomial(count, row_probabilities)
        outcome_positions = results.columns.get_indexer(pd.Index(outcome_columns))
        results.iloc[position, outcome_positions] = draws

    return results
