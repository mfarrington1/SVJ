"""
tests/test_fit_raw.py
=====================
Tests for the column mapping of src/run_regression/fit_raw.py: which stored
column each selected observable is fitted from, including registry entries
that fit a column stored under another name (HTLog fits the HT column).

Each test names the anchor or edge it checks and the bug it catches.  Expected
values are hand calculations.

No PYTHIA binary required.
"""

import sys

import numpy as np
import pytest

import fit_raw
import raw_store
from fit_raw import stored_column_indices


class TestStoredColumnIndices:

    def test_anchor_entry_without_its_own_column_uses_its_registry_column(self):
        """Anchor: the store holds [MET, HT]; HTLog has no column of its own name and its
        registry column is HT, so the selection [HTLog, MET] maps to columns [1, 0].
        Catches falling back to column 0 (which gives [0, 0]) and returning the columns in
        stored order instead of selection order (which gives [0, 1])."""
        assert stored_column_indices(['HTLog', 'MET'], ['MET', 'HT']) == [1, 0]

    def test_edge_a_column_of_the_entrys_own_name_wins(self):
        """Edge: a store that holds both HT and HTLog (written by a scan that selected HTLog)
        gives HTLog its own column, and HT its own.  Catches always following the registry
        column, which would point both at HT."""
        assert stored_column_indices(['HTLog', 'HT'], ['HT', 'MET', 'HTLog']) == [2, 0]

    def test_edge_no_column_under_either_name_raises_with_the_missing_names(self):
        """Edge: a store with neither HTLog nor HT cannot serve HTLog; the error lists exactly the
        observables without a column.  Catches a silent fit of some other column."""
        with pytest.raises(KeyError) as raised:
            stored_column_indices(['MET', 'HTLog', 'MeffLog'], ['MET', 'leadVisPt'])
        assert raised.value.args[0] == ['HTLog', 'MeffLog']


# ln(HT) of the hand-made samples: symmetric about the centre, so the location of the fitted
# symmetric distribution is the centre, which is also the mean.
LN_HT_HALF_OFFSETS = 0.02 * np.arange(1, 21)
LN_HT_CENTRES = (7.0, 6.0)


def write_two_point_store(directory):
    """A raw store with the columns [MET, HT] at two grid points of one axis, and its axes file.
    HT = exp(centre +- 0.02 k), k = 1..20, so mean(ln HT) = centre: 7 at the first point, 6 at
    the second.  MET is a fixed set of positive values unrelated to HT."""
    met = np.concatenate([np.linspace(20.0, 400.0, 20), np.linspace(35.0, 250.0, 20)])
    writer = raw_store.RawWriter(directory / 'svj_scan', ['MET', 'HT'], ['mZ'], append=False)
    for point, centre in enumerate(LN_HT_CENTRES):
        ht = np.exp(np.concatenate([centre + LN_HT_HALF_OFFSETS, centre - LN_HT_HALF_OFFSETS]))
        writer.append((point,), np.column_stack([met, ht]))
    writer.close()
    np.savez(directory / 'svj_scan_axes.npz', axis_names=np.array(['mZ'], dtype=object),
             mZ_vals=np.array([1000.0, 2000.0]), scan_params=np.array([[1000.0], [2000.0]]),
             scan_param_names=np.array(['mZ'], dtype=object))


def run_fit_raw(monkeypatch, directory, fitted_observables):
    monkeypatch.setattr(sys, 'argv', ['fit_raw.py', str(directory / 'svj_scan_raw.idx.npz'),
                                      '--scan-npz', str(directory / 'svj_scan_axes.npz'),
                                      '--obs', fitted_observables,
                                      '--out-npz', str(directory / 'svj_scan.npz'), '--n-workers', '1'])
    fit_raw.main()


class TestFitFromAColumnStoredUnderAnotherName:

    def test_anchor_htlog_is_fitted_from_the_logarithm_of_the_ht_column(self, tmp_path, monkeypatch):
        """Anchor: HTLog,MET fitted from a store whose columns are [MET, HT].  HTLog has no
        fitted transform, so its parameters are (shape, location, scale) of a generalised
        normal in ln(HT); the sample is symmetric about 7 (first point) and 6 (second), so the
        fitted location is the mean of ln(HT): 7 and 6.  Catches fitting column 0 (MET, whose
        logarithm is centred near 5) and fitting HT without the logarithm (location near 1100)."""
        write_two_point_store(tmp_path)

        run_fit_raw(monkeypatch, tmp_path, 'HTLog,MET')

        scan = np.load(tmp_path / 'svj_scan.npz', allow_pickle=True)
        assert [str(name) for name in scan['obs_names']] == ['HTLog', 'MET']
        assert int(scan['param_offsets'][1]) == 3
        fitted_location = scan['param_flat'][:, 1]
        np.testing.assert_allclose(fitted_location, LN_HT_CENTRES, rtol=0, atol=1e-6)

    def test_edge_missing_column_exits_with_the_existing_error(self, tmp_path, monkeypatch, capsys):
        """Edge: asking for MeffLog from a store without Meff or MeffLog stops the tool with the
        error that names the missing observable, before anything is fitted or written."""
        write_two_point_store(tmp_path)
        with pytest.raises(SystemExit) as raised:
            run_fit_raw(monkeypatch, tmp_path, 'MeffLog,MET')
        assert raised.value.code == 1
        assert "raw store has no column for: ['MeffLog']" in capsys.readouterr().out
        assert not (tmp_path / 'svj_scan.npz').exists()
