"""Unit test PAM tự cài đặt bằng ví dụ tính tay ở mục 1.3.6 của báo cáo."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pam import build, pam, swap_deltas  # noqa: E402

# x1..x6 ở mục 1.3.6; chỉ số 0-based nên x3 là 2, x4 là 3.
X = np.array([[1, 1], [1, 2], [4, 2], [8, 5], [8, 8], [10, 1]], dtype=float)
D = np.abs(X[:, None, :] - X[None, :, :]).sum(axis=2)


def test_distance_matrix_matches_table_1_1() -> None:
    assert D.sum(axis=1).tolist() == [39, 37, 31, 37, 49, 41]


def test_build_gives_x3_x4_with_J_16() -> None:
    m = build(D, 2)
    assert m.tolist() == [2, 3]
    assert D[m].min(axis=0).sum() == 16


def test_first_swap_deltas_match_table_1_2() -> None:
    deltas = swap_deltas(D, np.array([2, 3]))
    others = [0, 1, 4, 5]                     # x1, x2, x5, x6
    assert deltas[0, others].tolist() == [-2, -3, 18, 13]   # thay x3
    assert deltas[1, others].tolist() == [9, 9, 1, 6]       # thay x4


def test_swap_ends_at_x2_x4_with_J_13() -> None:
    r = pam(D, 2)
    assert sorted(r.medoids.tolist()) == [1, 3]
    assert r.history == [16.0, 13.0]
    assert r.n_swap == 1 and r.converged
    assert r.labels[[0, 1, 2]].tolist() == [r.labels[0]] * 3
    assert r.labels[[3, 4, 5]].tolist() == [r.labels[3]] * 3


def test_second_round_has_no_improving_swap() -> None:
    deltas = swap_deltas(D, np.array([1, 3]))
    assert deltas.min() == 1


def test_matches_brute_force_optimum() -> None:
    from itertools import combinations
    best = min(D[list(c)].min(axis=0).sum() for c in combinations(range(6), 2))
    assert pam(D, 2).loss == best == 13


def test_matches_kmedoids_library_on_random_data() -> None:
    kmedoids = pytest.importorskip("kmedoids")
    rng = np.random.default_rng(42)
    Y = rng.normal(size=(150, 4))
    DY = np.abs(Y[:, None, :] - Y[None, :, :]).sum(axis=2)
    for k in (2, 3, 5):
        ours = pam(DY, k)
        lib = kmedoids.pam(DY, k, max_iter=100, init="build")
        assert set(ours.medoids.tolist()) == set(np.asarray(lib.medoids).tolist())
        assert ours.loss == pytest.approx(lib.loss, abs=1e-6)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        pam(D, 6)
    with pytest.raises(ValueError):
        pam(D[:, :5], 2)
