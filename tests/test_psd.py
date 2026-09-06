"""PSD diagnostics and spectral corrections."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.psd import center_gram, correct_gram, normalize_gram, psd_report


def indefinite(n=12, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    w = np.linspace(-1.0, 3.0, n)
    return (q * w) @ q.T, w


def test_psd_report_detects_negative_eigenvalues():
    k, w = indefinite()
    r = psd_report(k)
    assert not r.psd_within_tolerance
    assert r.n_negative == int((w < 0).sum())
    assert r.min_eigenvalue == pytest.approx(w.min(), abs=1e-9)
    assert 0 < r.negative_mass_ratio < 1


def test_psd_report_accepts_psd_matrix():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(10, 6))
    r = psd_report(a @ a.T)
    assert r.psd_within_tolerance and r.n_negative == 0


def test_clip_and_flip_make_training_block_psd():
    k, _ = indefinite(14, seed=2)
    tr = np.arange(9)
    for method in ("clip", "flip", "shift"):
        kc, info = correct_gram(k, tr, method)
        w = np.linalg.eigvalsh(0.5 * (kc[np.ix_(tr, tr)] + kc[np.ix_(tr, tr)].T))
        assert w.min() > -1e-8, f"{method}: {w.min()}"
        assert np.allclose(kc, kc.T, atol=1e-10)
        assert "relative_change" in info


def test_correction_is_fitted_on_training_rows_only():
    """Changing held-out rows must not change the corrected training block."""
    k, _ = indefinite(14, seed=4)
    tr = np.arange(9)
    te = np.arange(9, 14)
    k2 = k.copy()
    k2[np.ix_(te, te)] += 5.0 * np.eye(te.size)
    a, _ = correct_gram(k, tr, "clip")
    b, _ = correct_gram(k2, tr, "clip")
    assert np.allclose(a[np.ix_(tr, tr)], b[np.ix_(tr, tr)], atol=1e-10)


def test_none_correction_is_identity():
    k, _ = indefinite()
    out, info = correct_gram(k, np.arange(6), "none")
    assert np.allclose(out, k) and info["method"] == "none"


def test_center_gram_uses_training_means():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(10, 4))
    k = a @ a.T
    tr = np.arange(6)
    kc = center_gram(k, tr)
    assert np.allclose(kc, kc.T, atol=1e-10)
    assert abs(kc[np.ix_(tr, tr)].mean()) < 1e-9
