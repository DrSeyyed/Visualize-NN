"""Deterministic, exact balanced minibatch OT through a full assignment.

For a squared-Euclidean cost matrix, consuming every returned edge once gives
the exact equal-mass, one-to-one minibatch coupling. Rows and columns identify
*occurrences*: repeated image identities still occupy separate indices. The
objective and its dual certificate are sums, not means; divide by N for the
uniform probability transport cost.

This deliberately departs from TorchCFM replacement plan sampling. No sampling,
training, data access, tensor framework, or random-number generator is used.
The same solver supports training N=100 and one global validation N=565,
independently of subsequent inference chunking; there are no fixed partitions.
"""

from __future__ import annotations

import math

import numpy as np


def solve_assignment(cost: np.ndarray) -> dict:
    """Minimize ``sum(cost[i, permutation[i]])`` over all permutations.

    ``cost`` must be a nonempty, finite, square NumPy float64 array. Negative
    costs are supported. A private C-order copy protects the input, including
    read-only arrays and noncontiguous views. There is no batch-size limit.

    The shortest-augmenting-path Hungarian algorithm uses O(N**3) time and
    O(N**2) memory, with vectorized column relaxation and potential updates.
    Rows are inserted in ascending order. Equal slacks select the lowest
    column, and equal alternative predecessors retain the earlier path. In
    particular, an all-equal matrix returns the identity permutation.

    Returned float64 potentials satisfy ``row_u[i] + column_v[j] <= cost[i,j]``
    and equality on matched edges, up to float64 roundoff. Check these with a
    scale-aware tolerance such as ``1e-8 * max(1, abs(cost).max())``. The returned
    ``max_dual_violation`` measures the positive violation in input cost units.
    Power-of-two normalization protects augmenting-path arithmetic from large
    finite costs; objectives exceeding float64 range can still be infinite.

    Raises TypeError for a non-array or non-float64 dtype, and ValueError for
    an empty, nonsquare, non-2D, or nonfinite matrix.
    """
    if not isinstance(cost, np.ndarray):
        raise TypeError("cost must be a NumPy ndarray")
    if cost.dtype != np.dtype(np.float64):
        raise TypeError("cost must have dtype float64")
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or cost.shape[0] == 0:
        raise ValueError("cost must be a nonempty square 2D matrix")
    if not np.isfinite(cost).all():
        raise ValueError("cost must contain only finite values")

    original = np.array(cost, dtype=np.float64, order="C", copy=True)
    n = original.shape[0]
    # Binary scaling is exact except at the subnormal boundary. In normalized
    # units, even opposite-sign finite extremes can be subtracted safely.
    exponent = int(np.frexp(np.max(np.abs(original)))[1])
    with np.errstate(under="ignore"):
        reduced = np.ldexp(original, -exponent)
    row_offset = reduced.min(axis=1)
    reduced -= row_offset[:, None]
    column_offset = reduced.min(axis=0)
    reduced -= column_offset[None, :]

    # Column 0 is the temporary root; real rows and columns are 1-based here.
    row_u = np.zeros(n + 1, dtype=np.float64)
    column_v = np.zeros(n + 1, dtype=np.float64)
    matched_row = np.zeros(n + 1, dtype=np.int64)
    predecessor = np.zeros(n + 1, dtype=np.int64)

    for row in range(1, n + 1):
        matched_row[0] = row
        slack = np.full(n, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=np.bool_)
        column = 0

        while True:
            used[column] = True
            active_row = matched_row[column]
            available = ~used[1:]
            candidate = reduced[active_row - 1] - row_u[active_row] - column_v[1:]
            improved = available & (candidate < slack)
            slack[improved] = candidate[improved]
            predecessor[1:][improved] = column

            # np.argmin returns the first minimum, hence the lowest column.
            next_column = int(np.argmin(np.where(available, slack, np.inf))) + 1
            delta = slack[next_column - 1]
            row_u[matched_row[used]] += delta
            column_v[used] -= delta
            slack[available] -= delta
            column = next_column
            if matched_row[column] == 0:
                break

        while column:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous

    permutation = np.empty(n, dtype=np.int64)
    permutation[matched_row[1:] - 1] = np.arange(n, dtype=np.int64)
    normalized_row = row_u[1:] + row_offset
    normalized_column = column_v[1:] + column_offset
    with np.errstate(over="ignore", under="ignore"):
        row_potential = np.ldexp(normalized_row, exponent)
        column_potential = np.ldexp(normalized_column, exponent)

    # fsum avoids cancellation from separately summing the two dual vectors.
    # Sum normalized values first so representable totals survive large terms.
    with np.errstate(over="ignore", under="ignore"):
        primal_cost = float(np.ldexp(
            math.fsum(np.ldexp(original[np.arange(n), permutation], -exponent)),
            exponent,
        ))
        dual_cost = float(np.ldexp(
            math.fsum(np.concatenate((normalized_row, normalized_column))),
            exponent,
        ))
        violation = row_potential[:, None] + column_potential[None, :] - original
    max_dual_violation = float(max(0.0, np.max(violation)))

    return {
        "permutation": permutation,
        "row_potential": row_potential,
        "column_potential": column_potential,
        "primal_cost": primal_cost,
        "dual_cost": dual_cost,
        "max_dual_violation": max_dual_violation,
    }
