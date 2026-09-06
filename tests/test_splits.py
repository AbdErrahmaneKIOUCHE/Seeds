"""Split construction: stratification, disjointness, determinism, caching."""

from __future__ import annotations

import numpy as np

from seeds.splits import inner_folds, make_splits


def test_outer_folds_partition_the_dataset():
    y = np.repeat(np.arange(3), 40)
    plan = make_splits(y, "unit_test_A", "v", n_outer=5, n_inner=3, repeats=2, cache=False)
    for rep in range(2):
        seen = []
        for _, _, tr, te in [(r, k, np.asarray(f["train"]), np.asarray(f["test"]))
                             for r, folds in enumerate(plan.outer) if r == rep
                             for k, f in enumerate(folds)]:
            assert set(tr.tolist()) & set(te.tolist()) == set()
            assert len(tr) + len(te) == len(y)
            seen.extend(te.tolist())
        assert sorted(seen) == list(range(len(y)))


def test_stratification_is_approximately_preserved():
    y = np.array([0] * 100 + [1] * 50)
    plan = make_splits(y, "unit_test_B", "v", n_outer=5, n_inner=3, repeats=1, cache=False)
    for _, _, _, te in plan.iter_outer():
        frac = (y[te] == 1).mean()
        assert abs(frac - 1 / 3) < 0.1


def test_determinism_same_seed_same_folds():
    y = np.repeat(np.arange(2), 50)
    a = make_splits(y, "unit_test_C", "v", repeats=1, cache=False)
    b = make_splits(y, "unit_test_C", "v", repeats=1, cache=False)
    assert a.outer == b.outer


def test_rare_class_is_recorded_not_hidden():
    y = np.array([0] * 60 + [1] * 30 + [2])       # class 2 has a single member
    plan = make_splits(y, "unit_test_D", "v", n_outer=10, repeats=1, cache=False)
    assert "cannot preserve class proportions" in plan.note
    assert plan.n_outer == 10                      # kept for comparability


def test_inner_folds_are_inside_the_training_block():
    y = np.repeat(np.arange(2), 40)
    plan = make_splits(y, "unit_test_E", "v", n_outer=4, n_inner=3, repeats=1, cache=False)
    _, _, tr, te = next(plan.iter_outer())
    for itr, ite in inner_folds(y[tr], plan.n_inner, seed=0):
        assert set(tr[itr]).isdisjoint(set(te.tolist()))
        assert set(tr[ite]).isdisjoint(set(te.tolist()))
