"""Finite-archive reference for same-wall orders and deterministic QC."""

from collections import defaultdict
from math import comb

import numpy as np


def validated_matrix(values):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1] or len(array) < 2:
        raise ValueError("At least two vertices and a square score matrix are required")
    upper = np.triu_indices(len(array), 1)
    if not np.isfinite(array[upper]).all() or not np.array_equal(array[upper], array.T[upper]):
        raise ValueError("Pair scores must be finite and symmetric")
    return array


def pair_mean(matrix):
    return float(matrix[np.triu_indices(len(matrix), 1)].mean())


def path_mean(matrix, order):
    order = np.asarray(order)
    return matrix[order[..., :-1], order[..., 1:]].mean(axis=-1)


def wall_delta(values, order=None):
    matrix = validated_matrix(values)
    order = np.arange(len(matrix)) if order is None else np.asarray(order)
    if not np.issubdtype(order.dtype, np.integer) or not np.array_equal(np.sort(order), np.arange(len(matrix))):
        raise ValueError("Order must be a bijection from vertices to slots")
    return float(path_mean(matrix, order) - pair_mean(matrix))


def draw_orders(rng, n, draws, blocks=None):
    if blocks is None:
        return np.array([rng.permutation(n) for _ in range(draws)])
    if len(blocks) != n:
        raise ValueError("Permutation blocks must cover all slots")
    orders = np.tile(np.arange(n), (draws, 1))
    for label in dict.fromkeys(blocks):
        indices = [i for i, value in enumerate(blocks) if value == label]
        orders[:, indices] = np.array([rng.permutation(indices) for _ in range(draws)])
    return orders


def adjacent_path_variance(values):
    matrix = validated_matrix(values)
    n = len(matrix)
    if n == 2:
        return 0.0
    offdiag = matrix.copy()
    np.fill_diagonal(offdiag, 0.0)
    edges = offdiag[np.triu_indices(n, 1)]
    total_squared = float(edges @ edges)
    total_adjacent = (float(np.sum(offdiag.sum(axis=1) ** 2)) - 2 * total_squared) / 2
    total_disjoint = ((float(edges.sum()) ** 2 - total_squared) / 2) - total_adjacent
    expected_square = (2 * total_squared / n
                       + (4 * total_adjacent + 8 * total_disjoint) / (n * (n - 1)))
    return max(0.0, expected_square / (n - 1) ** 2 - pair_mean(matrix) ** 2)


def reference_test(walls, *, seed, draws=9999):
    if draws < 1:
        raise ValueError("At least one Monte Carlo draw is required")
    rng = np.random.default_rng(seed)
    grouped = defaultdict(list)
    excluded = []
    seen = set()
    for wall in sorted(walls, key=lambda row: (row["exhibition_id"], row["wall_id"])):
        identity = (wall["exhibition_id"], wall["wall_id"])
        if identity in seen:
            raise ValueError("Each wall/state can enter the reference once")
        seen.add(identity)
        matrix = validated_matrix(wall["residuals"])
        if adjacent_path_variance(matrix) <= np.finfo(float).eps * max(
            np.max(np.abs(matrix[np.triu_indices(len(matrix), 1)])) ** 2, np.finfo(float).tiny
        ) * 16:
            excluded.append(wall["wall_id"])
            continue
        expected = pair_mean(matrix)
        draws_by_wall = path_mean(matrix, draw_orders(rng, len(matrix), draws)) - expected
        grouped[wall["exhibition_id"]].append((wall_delta(matrix), draws_by_wall))
    if not grouped:
        return dict(status="no_valid_contrast", delta=None, p=None, excluded=excluded)
    observed_exhibitions = {key: float(np.mean([wall[0] for wall in batch]))
                            for key, batch in grouped.items()}
    observed = float(np.mean(list(observed_exhibitions.values())))
    reference = np.mean([np.mean([wall[1] for wall in batch], axis=0)
                         for batch in grouped.values()], axis=0)
    exceedances = int(np.count_nonzero(np.abs(reference) >= abs(observed) - 1e-15))
    p_value = (exceedances + 1) / (draws + 1)
    return dict(status="computed", delta=observed, p=p_value, b=exceedances, draws=draws,
                reference_interval=np.quantile(reference, [0.025, 0.975]).tolist(),
                mc_standard_error=float(np.sqrt(p_value * (1 - p_value) / (draws + 1))),
                by_exhibition=observed_exhibitions, excluded=excluded)


def pair_fit_weights(exhibitions, wall_sizes):
    counts = {key: len(walls) for key, walls in exhibitions.items()}
    return {(exhibition, wall): 1 / (counts[exhibition] * comb(wall_sizes[wall], 2))
            for exhibition, walls in exhibitions.items() for wall in walls}
