"""CPU-only synthetic tests; private RNG fixtures are not a generation bank.

Run with the original workspace virtual environment and bytecode disabled:
    .venv/Scripts/python.exe -B -m unittest discover \
        -s episode-08-mnist-diffusion -p test_four_ot_assignment.py -v
"""

from __future__ import annotations

import copy
import itertools
import math
import unittest

import numpy as np

from four_ot_assignment import solve_assignment


class AssignmentTests(unittest.TestCase):
    def assert_certificate(self, cost: np.ndarray, result: dict) -> None:
        n = len(cost)
        self.assertEqual(set(result), {
            "permutation", "row_potential", "column_potential", "primal_cost",
            "dual_cost", "max_dual_violation",
        })
        permutation = result["permutation"]
        row_u = result["row_potential"]
        column_v = result["column_potential"]
        self.assertEqual(permutation.dtype, np.dtype(np.int64))
        self.assertEqual(permutation.shape, (n,))
        np.testing.assert_array_equal(np.sort(permutation), np.arange(n))
        for potential in (row_u, column_v):
            self.assertEqual(potential.dtype, np.dtype(np.float64))
            self.assertEqual(potential.shape, (n,))
            self.assertTrue(np.isfinite(potential).all())
        for key in ("primal_cost", "dual_cost", "max_dual_violation"):
            self.assertIs(type(result[key]), float)
            self.assertTrue(math.isfinite(result[key]))

        scale = max(1.0, float(np.max(np.abs(cost))))
        tolerance = 1e-8 * scale
        residual = row_u[:, None] + column_v[None, :] - cost
        self.assertLessEqual(float(np.max(residual)), tolerance)
        np.testing.assert_allclose(
            row_u + column_v[permutation], cost[np.arange(n), permutation],
            rtol=0.0, atol=tolerance,
        )
        primal = math.fsum(cost[np.arange(n), permutation])
        dual = math.fsum(itertools.chain(row_u, column_v))
        self.assertAlmostEqual(result["primal_cost"], primal, delta=n * tolerance)
        self.assertAlmostEqual(result["dual_cost"], dual, delta=n * tolerance)
        # Feasibility + tightness + equal primal/dual totals certify optimality.
        self.assertAlmostEqual(primal, dual, delta=n * tolerance)
        violation = max(0.0, float(np.max(residual)))
        self.assertEqual(result["max_dual_violation"], violation)

    def assert_brute_force(self, cost: np.ndarray) -> dict:
        result = solve_assignment(cost)
        self.assert_certificate(cost, result)
        optimum = min(
            math.fsum(cost[np.arange(len(cost)), permutation])
            for permutation in itertools.permutations(range(len(cost)))
        )
        tolerance = 1e-10 * max(1.0, abs(optimum), float(np.max(np.abs(cost))))
        self.assertAlmostEqual(result["primal_cost"], optimum, delta=tolerance)
        return result

    def test_brute_force_sizes_one_through_six(self) -> None:
        rng = np.random.default_rng(901)
        for n in range(1, 7):
            for fixture in range(8):
                with self.subTest(n=n, fixture=fixture):
                    if fixture % 2:
                        cost = rng.integers(-8, 9, size=(n, n)).astype(np.float64)
                    else:
                        cost = rng.normal(size=(n, n))
                    self.assert_brute_force(cost)

    def test_all_zero_and_constant_ties_choose_identity(self) -> None:
        for n in (1, 2, 6, 100):
            for value in (0.0, -7.0, 11.0):
                with self.subTest(n=n, value=value):
                    result = solve_assignment(np.full((n, n), value, dtype=np.float64))
                    np.testing.assert_array_equal(result["permutation"], np.arange(n))
                    self.assert_certificate(np.full((n, n), value), result)

    def test_partial_ties_are_stable(self) -> None:
        cost = np.array([[0., 0., 5.], [0., 0., 5.], [5., 5., 0.]])
        for _ in range(3):
            result = self.assert_brute_force(cost)
            np.testing.assert_array_equal(result["permutation"], [0, 1, 2])

    def test_explicit_greedy_failure(self) -> None:
        cost = np.array([[1., 2., 50.], [2., 100., 100.], [100., 1., 2.]])
        available = list(range(3))
        greedy = []
        for row in range(3):
            column = min(available, key=lambda j: cost[row, j])
            greedy.append(column)
            available.remove(column)
        self.assertEqual(float(cost[np.arange(3), greedy].sum()), 103.0)
        result = self.assert_brute_force(cost)
        np.testing.assert_array_equal(result["permutation"], [1, 0, 2])
        self.assertEqual(result["primal_cost"], 6.0)

    def test_negative_costs_and_sum_objective(self) -> None:
        result = self.assert_brute_force(np.array([[-3., -1.], [-2., -8.]]))
        self.assertEqual(result["primal_cost"], -11.0)
        self.assertEqual(result["dual_cost"], -11.0)

    def test_row_and_column_shifts(self) -> None:
        rng = np.random.default_rng(901)
        cost = rng.normal(size=(6, 6))
        row_shift = np.array([-1e6, 2., 300., -17., 81., 9.])
        column_shift = np.array([19., -400., 7., 1e6, -31., -9.])
        baseline = self.assert_brute_force(cost)
        shifted = self.assert_brute_force(cost + row_shift[:, None] + column_shift)
        np.testing.assert_array_equal(shifted["permutation"], baseline["permutation"])
        self.assertAlmostEqual(
            shifted["primal_cost"],
            baseline["primal_cost"] + math.fsum(row_shift) + math.fsum(column_shift),
            delta=1e-8,
        )

    def test_large_and_small_scales(self) -> None:
        base = np.array([[3., -2., 7.], [-4., 5., 1.], [8., 0., -6.]])
        expected = self.assert_brute_force(base)["permutation"]
        for scale in (1e-200, 1e-12, 1e12, 1e200, 1e300):
            with self.subTest(scale=scale):
                cost = base * scale
                result = self.assert_brute_force(cost)
                np.testing.assert_array_equal(result["permutation"], expected)

    def test_n100_uniform_random_certificate(self) -> None:
        rng = np.random.default_rng(901)
        cost = rng.uniform(-4.0, 9.0, size=(100, 100))
        self.assert_certificate(cost, solve_assignment(cost))

    def test_n100_squared_euclidean_certificate(self) -> None:
        rng = np.random.default_rng(901)
        rows = rng.normal(size=(100, 16))
        columns = rng.normal(size=(100, 16))
        cost = np.sum((rows[:, None, :] - columns[None, :, :]) ** 2, axis=2)
        self.assert_certificate(cost, solve_assignment(cost))

    def test_n565_global_uniform_random_certificate(self) -> None:
        rng = np.random.default_rng(901)
        cost = rng.uniform(-4.0, 9.0, size=(565, 565))
        self.assert_certificate(cost, solve_assignment(cost))

    def test_n565_global_distance_certificate_preserves_occurrences(self) -> None:
        rng = np.random.default_rng(901)
        rows = rng.normal(size=(565, 8))
        columns = rng.normal(size=(565, 8))
        # Deliberate duplicate identities remain distinct occurrence indices,
        # including across index 99/100 and at the final occurrence.
        rows[[99, 100, 564]] = rows[0]
        columns[[99, 100, 564]] = columns[0]
        cost = np.sum((rows[:, None, :] - columns[None, :, :]) ** 2, axis=2)
        result = solve_assignment(cost)
        self.assert_certificate(cost, result)
        self.assertEqual(np.unique(result["permutation"]).size, 565)
        for chunk_size in (1, 64, 100, 128, 565):
            consumed = np.concatenate([
                result["permutation"][start:start + chunk_size]
                for start in range(0, 565, chunk_size)
            ])
            np.testing.assert_array_equal(consumed, result["permutation"])

    def test_immutability_determinism_views_and_rng_state(self) -> None:
        rng = np.random.default_rng(901)
        storage = rng.normal(size=(12, 12))
        cost = storage[::2, ::2]
        original = storage.copy()
        generator_state = copy.deepcopy(rng.bit_generator.state)
        global_state = np.random.get_state()
        baseline = solve_assignment(cost)
        cost.setflags(write=False)
        for candidate in (cost, cost.copy(order="F"), cost.copy()):
            for _ in range(3):
                result = solve_assignment(candidate)
                self.assert_certificate(candidate, result)
                for key, value in baseline.items():
                    np.testing.assert_array_equal(result[key], value)
                for key in ("permutation", "row_potential", "column_potential"):
                    self.assertFalse(np.shares_memory(result[key], candidate))
        np.testing.assert_array_equal(storage, original)
        self.assertEqual(rng.bit_generator.state, generator_state)
        after = np.random.get_state()
        self.assertEqual(global_state[0], after[0])
        np.testing.assert_array_equal(global_state[1], after[1])
        self.assertEqual(global_state[2:], after[2:])

    def test_reject_invalid_input(self) -> None:
        for cost in (
            [], [[1.]], np.ones((2, 2), dtype=np.float32),
            np.ones((2, 2), dtype=np.int64), np.ones((2, 2), dtype=bool),
            np.ones((2, 2), dtype=np.complex128), np.array([[1.]], dtype=object),
        ):
            with self.subTest(cost=repr(cost)), self.assertRaises(TypeError):
                solve_assignment(cost)
        for cost in (
            np.empty((0, 0)), np.empty((0, 2)), np.ones((2, 3)),
            np.array(1.), np.ones(2), np.ones((1, 1, 1)),
        ):
            with self.subTest(shape=cost.shape), self.assertRaises(ValueError):
                solve_assignment(cost)
        for value in (np.nan, np.inf, -np.inf):
            cost = np.eye(3, dtype=np.float64)
            cost[1, 2] = value
            before = cost.copy()
            with self.subTest(value=value), self.assertRaises(ValueError):
                solve_assignment(cost)
            np.testing.assert_array_equal(cost, before)


if __name__ == "__main__":
    unittest.main()
