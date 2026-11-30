"""
tests/test_scan_svj.py
======================
Unit tests for the pure-Python functions in src/run_regression/scan_svj.py.

Covers:
  - read_scan_cfg(): correctly parses [scan] (linear and log spacing),
    [fixed], [derived], and [simulation] sections from an INI config file.
  - resolve_point(): simple and chain-derived expressions; circular dependency
    raises ValueError.  (This is the scan_svj.py copy; identical behaviour
    to the _val_utils.py copy is verified independently here.)
  - fit_mvn_corr(): R_upper has the correct length K*(K-1)//2; values lie in
    [-1, 1]; uncorrelated data yields near-zero off-diagonals; correlated data
    recovers the embedded correlation.
  - point_seed_offset() / pythia_seed() / write_point_cfg(): the default scheme
    is unchanged (same seeds at every grid point, same cfg text); the opt-in
    per-point scheme gives every (point, attempt, thread) its own PYTHIA seed
    and refuses seeds PYTHIA would reject.

No PYTHIA binary is required.
"""

import tempfile
import textwrap
import numpy as np
import pytest

from scan_svj import (read_scan_cfg, resolve_point, fit_mvn_corr,
                      point_seed_offset, pythia_seed, write_point_cfg)


# ── read_scan_cfg ──────────────────────────────────────────────────────────────

def _write_cfg(content):
    f = tempfile.NamedTemporaryFile(mode='w', suffix='.cfg', delete=False)
    f.write(textwrap.dedent(content))
    f.close()
    return f.name


class TestReadScanCfg:

    def test_linear_scan_axis(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 4
        """)
        cfg = read_scan_cfg(fname)
        vals = cfg.scan_axes['mZ']
        assert len(vals) == 4
        assert vals[0] == pytest.approx(500.0)
        assert vals[-1] == pytest.approx(2000.0)
        # Linear spacing
        np.testing.assert_allclose(vals, np.linspace(500, 2000, 4))

    def test_log_scan_axis(self):
        fname = _write_cfg("""
            [scan]
            mZ = 100, 1000, 3, log
        """)
        cfg = read_scan_cfg(fname)
        vals = cfg.scan_axes['mZ']
        assert len(vals) == 3
        assert vals[0] == pytest.approx(100.0)
        assert vals[-1] == pytest.approx(1000.0)
        np.testing.assert_allclose(vals, np.logspace(2, 3, 3))

    def test_multiple_scan_axes(self):
        fname = _write_cfg("""
            [scan]
            mZ   = 500, 2000, 3
            rinv = 0.1, 0.7, 4
        """)
        cfg = read_scan_cfg(fname)
        assert 'mZ' in cfg.scan_axes
        assert 'rinv' in cfg.scan_axes
        assert len(cfg.scan_axes['mZ']) == 3
        assert len(cfg.scan_axes['rinv']) == 4

    def test_fixed_params(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 2
            [fixed]
            alphaD = 0.4
            mRho   = 20.0
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.fixed_params['alphaD'] == pytest.approx(0.4)
        assert cfg.fixed_params['mRho'] == pytest.approx(20.0)

    def test_derived_exprs(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 2
            [derived]
            mPi = mRho * 2
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.derived_exprs['mPi'] == 'mRho * 2'

    def test_simulation_params_int(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 2
            [simulation]
            nEvent   = 5000
            nWorkers = 8
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.sim_params['nEvent'] == 5000
        assert cfg.sim_params['nWorkers'] == 8

    def test_simulation_params_float(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 2
            [simulation]
            some_float = 3.14
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.sim_params['some_float'] == pytest.approx(3.14)

    def test_empty_scan_gives_empty_axes(self):
        fname = _write_cfg("""
            [fixed]
            alphaD = 0.4
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.scan_axes == {}

    def test_axis_preserves_case(self):
        fname = _write_cfg("""
            [scan]
            mRho = 10, 30, 3
        """)
        cfg = read_scan_cfg(fname)
        assert 'mRho' in cfg.scan_axes  # not 'mrho'

    def test_missing_section_gives_empty_dict(self):
        fname = _write_cfg("""
            [scan]
            mZ = 500, 2000, 2
        """)
        cfg = read_scan_cfg(fname)
        assert cfg.fixed_params == {}
        assert cfg.derived_exprs == {}
        assert cfg.sim_params == {}


# ── resolve_point (scan_svj.py copy) ──────────────────────────────────────────

class TestResolvePoint:

    def test_scan_point_in_result(self):
        result = resolve_point({'mZ': 1500.0}, {}, {})
        assert result['mZ'] == pytest.approx(1500.0)

    def test_fixed_in_result(self):
        result = resolve_point({}, {'alphaD': 0.4}, {})
        assert result['alphaD'] == pytest.approx(0.4)

    def test_scan_overrides_fixed(self):
        result = resolve_point({'mRho': 25.0}, {'mRho': 20.0}, {})
        assert result['mRho'] == pytest.approx(25.0)

    def test_derived_computed(self):
        result = resolve_point({'mRho': 20.0}, {}, {'mPi': 'mRho * 2'})
        assert result['mPi'] == pytest.approx(40.0)

    def test_chain_derived(self):
        result = resolve_point(
            {'mRho': 10.0}, {},
            {'mPi': 'mRho * 2', 'mDark': 'mPi + mRho'})
        assert result['mPi'] == pytest.approx(20.0)
        assert result['mDark'] == pytest.approx(30.0)

    def test_circular_raises(self):
        with pytest.raises(ValueError):
            resolve_point({}, {}, {'a': 'b + 1', 'b': 'a + 1'})

    def test_undefined_raises(self):
        with pytest.raises(ValueError):
            resolve_point({}, {}, {'x': 'ghost_variable * 2'})

    def test_parentheses_in_expression(self):
        result = resolve_point({'a': 3.0, 'b': 4.0}, {}, {'c': '(a + b) * 2'})
        assert result['c'] == pytest.approx(14.0)


# ── fit_mvn_corr ───────────────────────────────────────────────────────────────

def _sample_mvn(R, N, rng):
    """Draw N samples from MVN(0, R)."""
    K = R.shape[0]
    L = np.linalg.cholesky(R)
    return rng.standard_normal((N, K)) @ L.T


class TestFitMvnCorr:

    def test_r_upper_length_k2(self):
        rng = np.random.default_rng(50)
        X = rng.standard_normal((500, 2))
        R_upper = fit_mvn_corr(X)
        assert len(R_upper) == 1

    def test_r_upper_length_k3(self):
        rng = np.random.default_rng(51)
        X = rng.standard_normal((500, 3))
        R_upper = fit_mvn_corr(X)
        assert len(R_upper) == 3

    def test_r_upper_length_k5(self):
        rng = np.random.default_rng(52)
        X = rng.standard_normal((500, 5))
        R_upper = fit_mvn_corr(X)
        assert len(R_upper) == 10

    def test_r_upper_values_in_neg1_pos1(self):
        rng = np.random.default_rng(53)
        X = rng.standard_normal((1000, 4))
        R_upper = fit_mvn_corr(X)
        assert np.all(R_upper >= -1.0)
        assert np.all(R_upper <= 1.0)

    def test_uncorrelated_data_small_off_diagonal(self):
        rng = np.random.default_rng(54)
        X = _sample_mvn(np.eye(3), 4000, rng)
        R_upper = fit_mvn_corr(X)
        assert np.all(np.abs(R_upper) < 0.15), (
            f"Off-diagonal entries too large for uncorrelated data: {R_upper}")

    def test_positive_correlation_recovered(self):
        rho_true = 0.7
        R_true = np.array([[1.0, rho_true], [rho_true, 1.0]])
        rng = np.random.default_rng(55)
        X = _sample_mvn(R_true, 6000, rng)
        R_upper = fit_mvn_corr(X)
        assert R_upper[0] > 0.60, (
            f"Expected correlation > 0.60, got {R_upper[0]:.3f}")
        assert R_upper[0] < 0.85, (
            f"Expected correlation < 0.85, got {R_upper[0]:.3f}")

    def test_negative_correlation_recovered(self):
        rho_true = -0.6
        R_true = np.array([[1.0, rho_true], [rho_true, 1.0]])
        rng = np.random.default_rng(56)
        X = _sample_mvn(R_true, 6000, rng)
        R_upper = fit_mvn_corr(X)
        assert R_upper[0] < -0.45, (
            f"Expected negative correlation, got {R_upper[0]:.3f}")

    def test_identity_input_near_zero_off_diagonal(self):
        # Independent standard normals → corrcoef ≈ I
        rng = np.random.default_rng(57)
        X = rng.standard_normal((5000, 4))
        R_upper = fit_mvn_corr(X)
        assert np.all(np.abs(R_upper) < 0.10), (
            f"Expected near-zero off-diagonals for independent data: {R_upper}")

    def test_returns_1d_array(self):
        rng = np.random.default_rng(58)
        X = rng.standard_normal((200, 3))
        R_upper = fit_mvn_corr(X)
        assert R_upper.ndim == 1

    def test_k1_returns_empty(self):
        rng = np.random.default_rng(59)
        X = rng.standard_normal((200, 1))
        R_upper = fit_mvn_corr(X)
        assert len(R_upper) == 0


# ── PYTHIA seeds per grid point ────────────────────────────────────────────────

class TestPointSeeds:
    """
    The numbers below are hand calculations from the two rules
        seed        = worker_index + 1 + seed_offset * n_workers   (svj_regression.cc)
        seed_offset = point_index * 4 + attempt                    (per-point scheme,
                                                                    1 run + 3 retries)
    and never come from calling the code under test.
    """

    def test_per_point_seeds_are_pairwise_distinct(self):
        """Property: with per-point seeds, no two (point, attempt, thread)
        triples share a PYTHIA seed.  Integers, so the comparison is exact.
        Catches seed_offset = point_index + attempt, where point 0 retry 1
        would replay point 1's first run."""
        n_workers = 3
        seeds = [pythia_seed(worker_index,
                             point_seed_offset(point_index, attempt, n_workers,
                                               per_point_seeds=True),
                             n_workers)
                 for point_index in range(200)
                 for attempt in range(4)
                 for worker_index in range(n_workers)]
        assert len(set(seeds)) == 200 * 4 * 3

    def test_anchor_hand_computed_seed(self):
        """Anchor: point 5, attempt 2, 3 threads, thread 2.
        seed_offset = 5*4 + 2 = 22; seed = 2 + 1 + 22*3 = 69."""
        seed_offset = point_seed_offset(5, 2, 3, per_point_seeds=True)
        assert seed_offset == 22
        assert pythia_seed(2, seed_offset, 3) == 69

    def test_first_point_first_attempt_keeps_seed_one(self):
        """Edge: point 0, attempt 0 has seed 1 in both schemes, so a one-point
        scan (the smoke test) generates the same events with the option on."""
        for per_point_seeds in (False, True):
            seed_offset = point_seed_offset(0, 0, 1, per_point_seeds=per_point_seeds)
            assert seed_offset == 0
            assert pythia_seed(0, seed_offset, 1) == 1

    def test_default_scheme_ignores_the_point(self):
        """Anchor for the default: the offset is attempt * 7919 at every grid
        point (0, 7919, 15838, 23757), as before the option existed.  Catches
        the per-point formula leaking into the default."""
        for point_index in (0, 1, 17, 16383):
            offsets = [point_seed_offset(point_index, attempt, 1)
                       for attempt in range(4)]
            assert offsets == [0, 7919, 15838, 23757]

    def test_default_cfg_text_unchanged(self, tmp_path):
        """Anchor: the cfg written for a first attempt in the default scheme is
        byte-identical to the historical one -- in particular it has no
        seed_offset line -- so the generator's TSV is too."""
        cfg_path = tmp_path / 'point.cfg'
        write_point_cfg(cfg_path, {'mZ': 1500.0, 'rinv_pion': 0.3}, 2000, 1,
                        '/scratch/point.tsv',
                        seed_offset=point_seed_offset(17, 0, 1))
        assert cfg_path.read_text() == (
            "# auto-generated per-point config\n"
            "mZ = 1500.0\n"
            "rinv_pion = 0.3\n"
            "nEvent     = 2000\n"
            "nWorkers   = 1\n"
            "save_tsv   = 1\n"
            "tsv_file   = /scratch/point.tsv\n")

    def test_production_grid_stays_in_range(self):
        """Anchor: the last point of the shipped 16,384-point grid, last retry,
        16 threads.  seed_offset = 16383*4 + 3 = 65535; largest seed =
        15 + 1 + 65535*16 = 1,048,576, far below 900,000,000."""
        seed_offset = point_seed_offset(16383, 3, 16, per_point_seeds=True)
        assert pythia_seed(15, seed_offset, 16) == 1_048_576

    def test_edge_largest_accepted_seed(self):
        """Edge, exactly on PYTHIA's limit: point 224,999,999, attempt 3, one
        thread gives seed_offset 899,999,999 and seed 900,000,000, which PYTHIA
        accepts.  Catches a `>=` in the range check."""
        seed_offset = point_seed_offset(224_999_999, 3, 1, per_point_seeds=True)
        assert pythia_seed(0, seed_offset, 1) == 900_000_000

    def test_edge_first_rejected_seed_raises(self):
        """Edge, one past the limit: point 225,000,000, attempt 0 would need
        seed 900,000,001.  PYTHIA rejects such a seed and keeps its default
        (measured: seed_offset 900000005 and 900000010 give the same TSV), so
        the scan must stop instead."""
        with pytest.raises(ValueError, match='exceeds the maximum'):
            point_seed_offset(225_000_000, 0, 1, per_point_seeds=True)
