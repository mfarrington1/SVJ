"""
tests/test_join_classifier_scores.py
====================================
Tests for src/run_regression/join_classifier_scores.py: the manifest reader,
the join of one grid point, and the command-line tool end to end.

Each test names the property, anchor or edge it checks and the bug it catches.
Anchors are hand-written expected values; no expected value is computed by the
code under test.  Random inputs come from fixed-seed numpy Generators.

No PYTHIA binary required.
"""

import json
import sys

import numpy as np
import pytest

import join_classifier_scores
import raw_store
from join_classifier_scores import join_point, read_manifest

TSV_COLUMN_NAMES = ['MET', 'HT']
TSV_COLUMN_INDEX = {'MET': 0, 'HT': 1}
FITTED_OBSERVABLES = ['clfLogit', 'MET']     # MET is Box-Cox fitted: values <= 0 are outside its range


def write_manifest(manifest_path, column_names, lines):
    """Write a manifest with the given header columns and one tab-joined line per entry of `lines`."""
    text = '\t'.join(column_names) + '\n' + ''.join('\t'.join(str(field) for field in line) + '\n' for line in lines)
    manifest_path.write_text(text)
    return manifest_path


class ConstantGenerator:
    """Stands in for a numpy Generator whose random() returns one fixed value for every draw."""

    def __init__(self, drawn_value):
        self.drawn_value = drawn_value

    def random(self, n_draws):
        return np.full(n_draws, self.drawn_value)


def scores_for(tsv_row, event_logit=None, jet_logit=None, selection_probability=None):
    """A score mapping in the score-file layout; logits default to distinct finite values per event."""
    tsv_row = np.asarray(tsv_row)
    scores = {'tsv_row': tsv_row,
              'event_logit': np.arange(len(tsv_row), dtype=float) if event_logit is None else np.asarray(event_logit),
              'jet_logit': (np.zeros((len(tsv_row), 2)) if jet_logit is None else np.asarray(jet_logit))}
    if selection_probability is not None:
        scores['selection_probability'] = np.asarray(selection_probability)
    return scores


def positive_observables(n_rows):
    """(n_rows, 2) table whose MET column is row number + 1, so a row can be recognised by its MET."""
    return np.column_stack([np.arange(n_rows) + 1.0, 100.0 + 10.0 * np.arange(n_rows)])


# ── read_manifest ──────────────────────────────────────────────────────────────

class TestReadManifest:

    def test_anchor_grid_index_follows_sorted_axis_values(self, tmp_path):
        """Anchor: a 2 x 3 manifest listed unsorted (mZ 1500 then 750; rinv 0.3, 0.1, 0.5).
        The axis values are sorted, so the line (1500, 0.1) has grid index (1, 0).
        Catches indexing by order of appearance, which gives (0, 1)."""
        lines = [(f'mz{m_zprime}_r{r_inv}.tsv', f'mz{m_zprime}_r{r_inv}.npz', m_zprime, r_inv)
                 for m_zprime in (1500, 750) for r_inv in (0.3, 0.1, 0.5)]
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['tsv_path', 'score_path', 'mZ', 'rinv'], lines)

        axis_names, axis_values, points = read_manifest(manifest_path)

        assert axis_names == ['mZ', 'rinv']
        np.testing.assert_array_equal(axis_values['mZ'], [750.0, 1500.0])
        np.testing.assert_array_equal(axis_values['rinv'], [0.1, 0.3, 0.5])
        grid_index_of_tsv = {tsv_path.name: grid_index for grid_index, tsv_path, _ in points}
        assert grid_index_of_tsv['mz1500_r0.1.tsv'] == (1, 0)
        assert grid_index_of_tsv['mz750_r0.5.tsv'] == (0, 2)
        score_name_of_tsv = {tsv_path.name: score_path.name for _, tsv_path, score_path in points}
        assert score_name_of_tsv['mz1500_r0.1.tsv'] == 'mz1500_r0.1.npz'

    def test_property_line_order_does_not_matter_and_index_maps_back(self, tmp_path):
        """Properties (exact): the result does not depend on the order of the manifest lines, and
        axis_values[axis][grid_index] of every point is the value written on its own line.
        Catches an index that depends on where a line sits in the file."""
        rng = np.random.default_rng(20261207)
        lines = [(f'mz{m_zprime}_r{r_inv}.tsv', f'mz{m_zprime}_r{r_inv}.npz', m_zprime, r_inv)
                 for m_zprime in (750.0, 1500.0, 3000.0) for r_inv in (0.1, 0.3, 0.5, 0.7)]
        value_of_tsv = {line[0]: (line[2], line[3]) for line in lines}
        reference_points = None
        for trial in range(5):
            shuffled = [lines[position] for position in rng.permutation(len(lines))]
            manifest_path = write_manifest(tmp_path / f'manifest_{trial}.tsv',
                                           ['tsv_path', 'score_path', 'mZ', 'rinv'], shuffled)
            axis_names, axis_values, points = read_manifest(manifest_path)
            assert axis_names == ['mZ', 'rinv']
            assert len(points) == 12
            for grid_index, tsv_path, _ in points:
                m_zprime, r_inv = value_of_tsv[tsv_path.name]
                assert axis_values['mZ'][grid_index[0]] == m_zprime
                assert axis_values['rinv'][grid_index[1]] == r_inv
            points_by_grid_index = {grid_index: (tsv_path, score_path) for grid_index, tsv_path, score_path in points}
            if reference_points is None:
                reference_points = points_by_grid_index
            assert points_by_grid_index == reference_points

    def test_edge_path_columns_need_not_come_first(self, tmp_path):
        """Edge: the two path columns are found by name, wherever they stand in the header.
        Catches reading the axes from fixed column positions."""
        lines = [(m_zprime, f'mz{m_zprime}.tsv', r_inv, f'mz{m_zprime}.npz')
                 for m_zprime, r_inv in ((750, 0.3), (1500, 0.3))]
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['mZ', 'tsv_path', 'rinv', 'score_path'], lines)
        axis_names, axis_values, points = read_manifest(manifest_path)
        assert axis_names == ['mZ', 'rinv']
        np.testing.assert_array_equal(axis_values['rinv'], [0.3])
        assert {tsv_path.name: grid_index for grid_index, tsv_path, _ in points} == {'mz750.tsv': (0, 0),
                                                                                    'mz1500.tsv': (1, 0)}

    @pytest.mark.parametrize('column_names', [['score_path', 'mZ'], ['tsv_path', 'mZ']])
    def test_edge_missing_path_column_raises(self, tmp_path, column_names):
        """Edge: a header without tsv_path or without score_path is refused."""
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', column_names, [('a', 750)])
        with pytest.raises(ValueError, match='lacks the column'):
            read_manifest(manifest_path)

    def test_edge_no_axis_column_raises(self, tmp_path):
        """Edge: a manifest with the two path columns and no scan axis is refused."""
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['tsv_path', 'score_path'], [('a.tsv', 'a.npz')])
        with pytest.raises(ValueError, match='no scan-axis column'):
            read_manifest(manifest_path)

    def test_edge_header_only_manifest_raises(self, tmp_path):
        """Edge: a manifest with a header and no grid point is refused with a message, before any
        output file is opened."""
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['tsv_path', 'score_path', 'mZ'], [])
        with pytest.raises(ValueError, match='no grid point'):
            read_manifest(manifest_path)

    def test_edge_duplicate_point_raises(self, tmp_path):
        """Edge: the same axis values on two lines are refused, not silently overwritten."""
        lines = [('a.tsv', 'a.npz', 750, 0.3), ('b.tsv', 'b.npz', 750, 0.3)]
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['tsv_path', 'score_path', 'mZ', 'rinv'], lines)
        with pytest.raises(ValueError, match='listed twice'):
            read_manifest(manifest_path)

    def test_edge_incomplete_grid_raises(self, tmp_path):
        """Edge: a 2 x 2 grid with one point missing is refused; the fit needs every grid point."""
        lines = [('a.tsv', 'a.npz', 750, 0.3), ('b.tsv', 'b.npz', 750, 0.5), ('c.tsv', 'c.npz', 1500, 0.3)]
        manifest_path = write_manifest(tmp_path / 'manifest.tsv', ['tsv_path', 'score_path', 'mZ', 'rinv'], lines)
        with pytest.raises(ValueError, match='span a grid of 4'):
            read_manifest(manifest_path)


# ── join_point ─────────────────────────────────────────────────────────────────

class TestJoinPoint:

    def test_anchor_rows_are_joined_by_tsv_row(self):
        """Anchor: a 5-row table with scores for TSV rows 3 and 0, in that order; the joined
        array is written out by hand.  Catches joining by position (score i to TSV row i)."""
        observables = np.array([[10.0, 100.0], [11.0, 110.0], [12.0, 120.0], [13.0, 130.0], [14.0, 140.0]])
        scores = scores_for(tsv_row=[3, 0], event_logit=[2.5, -1.0], jet_logit=[[1.5, 1.0], [-0.25, -0.75]])

        joined, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      np.random.default_rng(1))

        np.testing.assert_array_equal(joined, [[13.0, 130.0, 2.5, 1.5, 1.0],
                                               [10.0, 100.0, -1.0, -0.25, -0.75]])
        assert counters == {'n_scored': 2, 'selection_probability_sum': 2.0, 'n_selected': 2, 'n_kept': 2}

    def test_property_kept_rows_carry_their_own_observables_and_scores(self):
        """Properties (exact copies): every kept row holds the observables of its TSV row followed
        by that event's own scores, in the order of the score file, and
        n_kept <= n_selected <= n_scored.  Catches a join that pairs scores with the wrong rows
        once the accept-reject has removed events."""
        rng = np.random.default_rng(7)
        n_tsv_rows, n_scored = 300, 120
        observables = positive_observables(n_tsv_rows)
        tsv_row = rng.permutation(n_tsv_rows)[:n_scored]
        event_logit = rng.normal(0.0, 4.0, n_scored)
        jet_logit = rng.normal(0.0, 2.0, (n_scored, 2))
        scores = scores_for(tsv_row, event_logit, jet_logit, selection_probability=rng.uniform(0.0, 1.0, n_scored))

        joined, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      np.random.default_rng(11))

        assert counters['n_scored'] == n_scored
        assert counters['n_kept'] == len(joined)
        assert 0 < counters['n_kept'] <= counters['n_selected'] < counters['n_scored']
        kept_tsv_row = (joined[:, 0] - 1.0).astype(int)          # MET is row number + 1
        position_in_score_file = np.array([int(np.flatnonzero(tsv_row == row)[0]) for row in kept_tsv_row])
        assert np.all(np.diff(position_in_score_file) > 0)
        np.testing.assert_array_equal(joined[:, :2], observables[kept_tsv_row])
        np.testing.assert_array_equal(joined[:, 2], event_logit[position_in_score_file])
        np.testing.assert_array_equal(joined[:, 3:], jet_logit[position_in_score_file])

    def test_property_same_seed_keeps_the_same_rows(self):
        """Property: two generators with the same seed keep identical rows, so a re-run of the
        tool reproduces its store.  Catches a draw from numpy's unseeded global state."""
        observables = positive_observables(400)
        scores = scores_for(np.arange(400), selection_probability=np.full(400, 0.5))
        first, _ = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES, np.random.default_rng(5))
        second, _ = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES, np.random.default_rng(5))
        np.testing.assert_array_equal(first, second)
        assert 0 < len(first) < 400

    def test_anchor_accept_reject_keeps_the_stated_fraction(self):
        """Anchor: probability 0.25 on 40,000 events.  The probability sum is exactly 10,000 and
        the number selected is binomial with standard deviation sqrt(40000 * 0.25 * 0.75) = 86.6,
        so it lies within 5 sigma = 433 of 10,000.  Catches keeping with probability 1 - p (30,000)."""
        n_events = 40_000
        observables = positive_observables(n_events)
        scores = scores_for(np.arange(n_events), selection_probability=np.full(n_events, 0.25))
        _, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                 np.random.default_rng(3))
        assert counters['selection_probability_sum'] == 10_000.0
        assert abs(counters['n_selected'] - 10_000) <= 433
        assert counters['n_kept'] == counters['n_selected']

    def test_edge_probability_zero_is_never_kept_and_one_always(self):
        """Edges: random() lies in [0, 1).  At its lowest value, 0, an event of probability 0 must
        still be dropped; at its highest value below 1 an event of probability 1 must still be
        kept.  Catches `<=` in the accept-reject, which keeps a probability-0 event when the
        draw is 0."""
        observables = positive_observables(2)
        scores = scores_for([0, 1], selection_probability=[0.0, 1.0])

        joined, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      ConstantGenerator(0.0))
        assert counters['n_selected'] == 1
        np.testing.assert_array_equal(joined[:, 0], [2.0])      # only TSV row 1, whose MET is 2

        joined, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      ConstantGenerator(np.nextafter(1.0, 0.0)))
        assert counters['n_selected'] == 1
        np.testing.assert_array_equal(joined[:, 0], [2.0])

    def test_edge_tsv_row_at_the_row_count_raises_and_one_below_is_accepted(self):
        """Edge: TSV rows are numbered from 0, so the row count itself is out of range and the
        row count minus one is the last row.  Catches a 1-based row number."""
        observables = positive_observables(5)
        with pytest.raises(ValueError, match='tsv_row runs to 5'):
            join_point(observables, TSV_COLUMN_INDEX, scores_for([5]), FITTED_OBSERVABLES, np.random.default_rng(1))
        with pytest.raises(ValueError, match='tsv_row'):
            join_point(observables, TSV_COLUMN_INDEX, scores_for([-1]), FITTED_OBSERVABLES, np.random.default_rng(1))
        joined, _ = join_point(observables, TSV_COLUMN_INDEX, scores_for([4]), FITTED_OBSERVABLES,
                               np.random.default_rng(1))
        np.testing.assert_array_equal(joined[:, :2], [[5.0, 140.0]])

    def test_edge_duplicate_tsv_row_raises(self):
        """Edge: one TSV row scored twice is refused; it would enter the fit twice."""
        with pytest.raises(ValueError, match='more than once'):
            join_point(positive_observables(5), TSV_COLUMN_INDEX, scores_for([2, 2]), FITTED_OBSERVABLES,
                       np.random.default_rng(1))

    @pytest.mark.parametrize('bad_probability', [1.0 + 1e-7, -1e-9, np.nan])
    def test_edge_probability_outside_unit_interval_raises(self, bad_probability):
        """Edges: a probability just above 1, just below 0, or NaN is refused.  Catches clipping
        or ignoring it: NaN would never be kept, yet would turn the stored acceptance into NaN."""
        scores = scores_for([0, 1], selection_probability=[0.5, bad_probability])
        with pytest.raises(ValueError, match='selection_probability'):
            join_point(positive_observables(5), TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                       np.random.default_rng(1))

    def test_edge_score_arrays_of_different_length_raise(self):
        """Edge: an event score per event and two jet scores per event, or the file is refused."""
        scores = scores_for([0, 1], event_logit=[0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match='disagree in length'):
            join_point(positive_observables(5), TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                       np.random.default_rng(1))

    def test_edge_unfittable_events_lower_n_kept_only(self):
        """Edges: an event with a NaN score and an event with MET = 0 (outside the Box-Cox range
        of the fitted MET) are dropped from the store, but both passed the selection, so
        n_selected and the probability sum still count them.  Catches computing the acceptance
        from the stored rows."""
        observables = positive_observables(4)
        observables[2, 0] = 0.0                                  # MET of TSV row 2
        scores = scores_for([0, 1, 2, 3], event_logit=[0.5, np.nan, 1.5, 2.5])

        joined, counters = join_point(observables, TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      np.random.default_rng(1))

        assert counters == {'n_scored': 4, 'selection_probability_sum': 4.0, 'n_selected': 4, 'n_kept': 2}
        np.testing.assert_array_equal(joined[:, 2], [0.5, 2.5])

    def test_edge_no_scored_event_gives_an_empty_join(self):
        """Edge: a grid point where no event could be scored joins to zero rows of the full width."""
        scores = scores_for(np.zeros(0, dtype=int), jet_logit=np.zeros((0, 2)))
        joined, counters = join_point(positive_observables(5), TSV_COLUMN_INDEX, scores, FITTED_OBSERVABLES,
                                      np.random.default_rng(1))
        assert joined.shape == (0, 5)
        assert counters == {'n_scored': 0, 'selection_probability_sum': 0.0, 'n_selected': 0, 'n_kept': 0}


# ── main, end to end ───────────────────────────────────────────────────────────

M_ZPRIME_VALUES = (1000.0, 2000.0)
R_INV_VALUES = (0.2, 0.4)
N_GENERATED = 10
# Scored TSV rows, event logits and selection probabilities of each grid point, written by hand.
# Point (0, 0) is the acceptance anchor; the other points have probabilities of 0 and 1 only,
# so what the store holds for them does not depend on the random draws.
GRID_POINT_INPUTS = {
    (0, 0): {'tsv_row': [4, 1, 2], 'event_logit': [3.0, -2.0, 0.5], 'selection_probability': [0.5, 1.0, 0.25]},
    (0, 1): {'tsv_row': [0, 5], 'event_logit': [1.0, 6.0], 'selection_probability': [1.0, 1.0]},
    (1, 0): {'tsv_row': [3, 2, 1, 0], 'event_logit': [-4.0, 4.0, 0.0, 7.5], 'selection_probability': None},
    (1, 1): {'tsv_row': [5, 0, 3], 'event_logit': [2.0, -1.0, 8.0], 'selection_probability': [1.0, 0.0, 1.0]},
}
# Rows the store must hold where the selection is deterministic: MET, HT of the TSV row (see
# grid_point_observables), then the event logit and the two jet logits (event logit +- 1).
EXPECTED_STORED_ROWS = {
    (0, 1): [[101.0, 1010.0, 1.0, 2.0, 0.0], [106.0, 1060.0, 6.0, 7.0, 5.0]],
    (1, 0): [[1004.0, 10040.0, -4.0, -3.0, -5.0], [1003.0, 10030.0, 4.0, 5.0, 3.0],
             [1002.0, 10020.0, 0.0, 1.0, -1.0], [1001.0, 10010.0, 7.5, 8.5, 6.5]],
    (1, 1): [[1106.0, 11060.0, 2.0, 3.0, 1.0], [1104.0, 11040.0, 8.0, 9.0, 7.0]],
}


def grid_point_observables(grid_index, n_tsv_rows=6):
    """(n_tsv_rows, 2) TSV table of grid point (i, j): MET = 1000 i + 100 j + row number + 1, HT = 10 MET."""
    met = 1000.0 * grid_index[0] + 100.0 * grid_index[1] + np.arange(float(n_tsv_rows)) + 1.0
    return np.column_stack([met, 10.0 * met])


def write_grid_inputs(directory, line_order=((0, 0), (0, 1), (1, 0), (1, 1)), grid_point_inputs=None, n_tsv_rows=6):
    """Write the four TSVs, the four score files and a manifest listing the points in line_order.
    grid_point_inputs has the layout of GRID_POINT_INPUTS, which is the default."""
    grid_point_inputs = GRID_POINT_INPUTS if grid_point_inputs is None else grid_point_inputs
    lines = []
    for grid_index in line_order:
        point_name = f'point_{grid_index[0]}{grid_index[1]}'
        tsv_path, score_path = directory / f'{point_name}.tsv', directory / f'{point_name}.npz'
        np.savetxt(tsv_path, grid_point_observables(grid_index, n_tsv_rows), delimiter='\t',
                   header='\t'.join(TSV_COLUMN_NAMES), comments='# ')
        inputs = grid_point_inputs[grid_index]
        event_logit = np.array(inputs['event_logit'])
        score_arrays = {'tsv_row': np.array(inputs['tsv_row']), 'event_logit': event_logit,
                        'jet_logit': np.column_stack([event_logit + 1.0, event_logit - 1.0]),
                        'n_generated': N_GENERATED}
        if inputs['selection_probability'] is not None:
            score_arrays['selection_probability'] = np.array(inputs['selection_probability'])
        np.savez(score_path, **score_arrays)
        lines.append((tsv_path, score_path, M_ZPRIME_VALUES[grid_index[0]], R_INV_VALUES[grid_index[1]]))
    return write_manifest(directory / 'manifest.tsv', ['tsv_path', 'score_path', 'mZ', 'rinv'], lines)


def run_join(monkeypatch, manifest_path, out_dir, seed=1):
    monkeypatch.setattr(sys, 'argv', ['join_classifier_scores.py', str(manifest_path), '--out-dir', str(out_dir),
                                      '--obs', ','.join(FITTED_OBSERVABLES), '--seed', str(seed),
                                      '--description', 'hand-made grid'])
    join_classifier_scores.main()


def stored_events_by_grid_index(out_dir):
    reader = raw_store.RawReader([out_dir / 'svj_scan_raw.idx.npz'])
    return list(reader.obs_names), {tuple(int(index) for index in grid_index): np.array(events)
                                    for grid_index, events in reader.iter_points()}


class TestMainEndToEnd:

    def test_anchor_acceptance_is_the_probability_sum_over_generated(self, tmp_path, monkeypatch):
        """Anchor: probabilities 0.5, 1.0, 0.25 on 10 generated events give the acceptance
        (0.5 + 1.0 + 0.25) / 10 = 0.175; four scored events without a probability give 4 / 10;
        probabilities 1, 0, 1 give 2 / 10.  Catches the acceptance taken as kept events over
        generated events, which can only be a multiple of 0.1 here."""
        (tmp_path / 'inputs').mkdir()
        run_join(monkeypatch, write_grid_inputs(tmp_path / 'inputs'), tmp_path / 'out')

        meta = json.loads((tmp_path / 'out' / 'svj_scan_meta.json').read_text())

        assert meta['scan_axes'] == {'mZ': [1000.0, 2000.0], 'rinv': [0.2, 0.4]}
        np.testing.assert_allclose(meta['selection_acceptance'], [[0.175, 0.2], [0.4, 0.2]], rtol=0, atol=1e-12)
        assert meta['external_events']['n_generated'] == [[10.0, 10.0], [10.0, 10.0]]
        assert meta['external_events']['n_scored'] == [[3.0, 2.0], [4.0, 3.0]]
        assert meta['external_events']['description'] == 'hand-made grid'

    def test_property_store_holds_the_joined_rows_of_each_grid_point(self, tmp_path, monkeypatch):
        """Property: read back per grid index, the store holds the hand-written joined rows
        (float32 storage; every value here is exact in float32), and the axes file holds the
        grid.  Anchor for the axes: scan_params[1, 0] = (2000, 0.2).  Catches rows filed under
        another grid point."""
        (tmp_path / 'inputs').mkdir()
        run_join(monkeypatch, write_grid_inputs(tmp_path / 'inputs'), tmp_path / 'out')

        stored_names, stored_events = stored_events_by_grid_index(tmp_path / 'out')

        assert stored_names == ['MET', 'HT', 'clfLogit', 'clfLogitJet1', 'clfLogitJet2']
        assert set(stored_events) == set(GRID_POINT_INPUTS)
        for grid_index, expected_rows in EXPECTED_STORED_ROWS.items():
            np.testing.assert_array_equal(stored_events[grid_index], np.array(expected_rows, dtype=np.float32))
        # point (0, 0) is subject to the accept-reject; its probability-1 event (TSV row 1, MET 2) is always stored
        met_at_anchor_point = stored_events[(0, 0)][:, 0].tolist()
        assert 2.0 in met_at_anchor_point and set(met_at_anchor_point) <= {5.0, 2.0, 3.0}

        axes = np.load(tmp_path / 'out' / 'svj_scan_axes.npz', allow_pickle=True)
        assert list(axes['axis_names']) == ['mZ', 'rinv'] and list(axes['scan_param_names']) == ['mZ', 'rinv']
        np.testing.assert_array_equal(axes['mZ_vals'], [1000.0, 2000.0])
        np.testing.assert_array_equal(axes['rinv_vals'], [0.2, 0.4])
        assert axes['scan_params'].shape == (2, 2, 2)
        np.testing.assert_array_equal(axes['scan_params'][1, 0], [2000.0, 0.2])

    def test_property_rerun_is_identical_and_line_order_changes_nothing(self, tmp_path, monkeypatch):
        """Properties: a second run writes a byte-identical event file and meta file, and a
        manifest with its lines in another order gives the same events and counters at every
        grid point.  Every point has 60 events of probability 0.5 here, so that two different
        random streams cannot keep the same events by chance (probability 2^-60 per point).
        Catches an accept-reject seeded by the position of a point in the manifest."""
        (tmp_path / 'inputs').mkdir()
        n_tsv_rows = 60
        coin_flip_inputs = {grid_index: {'tsv_row': list(range(n_tsv_rows)),
                                         'event_logit': list(np.linspace(-5.0, 5.0, n_tsv_rows)),
                                         'selection_probability': [0.5] * n_tsv_rows}
                            for grid_index in GRID_POINT_INPUTS}
        manifest_path = write_grid_inputs(tmp_path / 'inputs', grid_point_inputs=coin_flip_inputs,
                                          n_tsv_rows=n_tsv_rows)
        run_join(monkeypatch, manifest_path, tmp_path / 'first')
        run_join(monkeypatch, manifest_path, tmp_path / 'second')
        assert (tmp_path / 'first' / 'svj_scan_raw.f32').read_bytes() == \
            (tmp_path / 'second' / 'svj_scan_raw.f32').read_bytes()
        assert (tmp_path / 'first' / 'svj_scan_meta.json').read_text() == \
            (tmp_path / 'second' / 'svj_scan_meta.json').read_text()

        run_join(monkeypatch, write_grid_inputs(tmp_path / 'inputs', line_order=((1, 1), (0, 0), (1, 0), (0, 1)),
                                                grid_point_inputs=coin_flip_inputs, n_tsv_rows=n_tsv_rows),
                 tmp_path / 'reordered')
        _, first_events = stored_events_by_grid_index(tmp_path / 'first')
        _, reordered_events = stored_events_by_grid_index(tmp_path / 'reordered')
        assert set(first_events) == set(reordered_events)
        for grid_index in first_events:
            assert 0 < len(first_events[grid_index]) < n_tsv_rows
            np.testing.assert_array_equal(first_events[grid_index], reordered_events[grid_index])
        first_meta = json.loads((tmp_path / 'first' / 'svj_scan_meta.json').read_text())
        reordered_meta = json.loads((tmp_path / 'reordered' / 'svj_scan_meta.json').read_text())
        assert first_meta == reordered_meta
