#!/usr/bin/env python3
"""
join_classifier_scores.py
=========================
Build a raw event store that carries an external per-event classifier score
next to the generator's observables, so that `fit_raw.py` can fit the score
like any other observable and the GUI can show it and cut on it.

The score is not computed here.  It comes from outside (a neural network run
on the constituent dump), one file per grid point, and is matched to the
generator's TSV rows by row number.

Inputs
------
A manifest: a tab-separated text file whose first line names the columns

    tsv_path    score_path    <axis 1>    <axis 2>  ...

and whose other lines give one grid point each.  Every column other than
`tsv_path` and `score_path` is a scan axis; the points must fill the regular
grid spanned by the axis values exactly once.

Each score file is an NPZ with

    tsv_row                (n,)   int    0-based data row of the TSV for each scored event
    event_logit            (n,)   float  event score
    jet_logit              (n, 2) float  score of the leading and subleading jet
    n_generated            ()     int    events generated at this point
    selection_probability  (n,)   float  optional, in [0, 1]: probability that the
                                         event passes an event selection applied
                                         as a weight (e.g. a trigger turn-on)

Outputs, in --out-dir
---------------------
    svj_scan_raw.f32, svj_scan_raw.idx.npz   the raw store (raw_store.py): the TSV's
                                             columns plus clfLogit, clfLogitJet1,
                                             clfLogitJet2, for the kept events
    svj_scan_axes.npz                        the grid axes, in the form fit_raw.py
                                             reads through --scan-npz
    svj_scan_meta.json                       scan_axes, the per-point counters and
                                             the selection acceptance on the grid

The fits and the copula are unweighted, so a selection probability cannot be
carried as a weight.  It is applied by accept-reject instead: an event is kept
with its probability, from a generator seeded by --seed and the point's grid
index, so a re-run keeps the same events.  The acceptance stored for the GUI is
sum(selection_probability) / n_generated, which has no accept-reject noise.

Then fit and view:

    python fit_raw.py OUT/svj_scan_raw.idx.npz --scan-npz OUT/svj_scan_axes.npz \\
        --obs clfLogit,leadVisPt,MET,... --out-npz OUT/svj_scan.npz
    show(scan_dir='OUT')
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import raw_store  # noqa: E402
from observables import OBSERVABLES, event_valid_mask, load_tsv, validate_scan_selection  # noqa: E402

SCORE_COLUMNS = ('clfLogit', 'clfLogitJet1', 'clfLogitJet2')
MANIFEST_PATH_COLUMNS = ('tsv_path', 'score_path')
RAW_STORE_STEM = 'svj_scan'
AXES_NPZ_NAME = 'svj_scan_axes.npz'
META_JSON_NAME = 'svj_scan_meta.json'


def read_manifest(manifest_path):
    """Read the manifest of grid points.

    manifest_path : path of the tab-separated manifest (see the module docstring).

    Returns (axis_names, axis_values, points):
      axis_names  : list of str, the scan axes in manifest column order
      axis_values : dict axis name -> sorted 1-D float array of its grid values
      points      : list of (grid_index, tsv_path, score_path), grid_index a tuple of
                    ints indexing axis_values, one entry per manifest line

    Raises ValueError if the two path columns are missing, if there is no axis
    column, if no grid point is listed, or if the points do not fill the regular
    grid exactly once.
    """
    lines = [line for line in Path(manifest_path).read_text().splitlines() if line.strip()]
    column_names = lines[0].split('\t')
    missing_columns = [name for name in MANIFEST_PATH_COLUMNS if name not in column_names]
    if missing_columns:
        raise ValueError(f'manifest header lacks the column(s) {missing_columns}')
    axis_names = [name for name in column_names if name not in MANIFEST_PATH_COLUMNS]
    if not axis_names:
        raise ValueError('manifest has no scan-axis column')

    rows = [dict(zip(column_names, line.split('\t'))) for line in lines[1:]]
    if not rows:
        raise ValueError('manifest lists no grid point')
    axis_values = {name: np.array(sorted({float(row[name]) for row in rows})) for name in axis_names}
    points, seen_grid_indices = [], set()
    for row in rows:
        grid_index = tuple(int(np.flatnonzero(axis_values[name] == float(row[name]))[0]) for name in axis_names)
        if grid_index in seen_grid_indices:
            raise ValueError(f'grid point {dict((name, row[name]) for name in axis_names)} is listed twice')
        seen_grid_indices.add(grid_index)
        points.append((grid_index, Path(row['tsv_path']), Path(row['score_path'])))
    n_grid_points = int(np.prod([len(axis_values[name]) for name in axis_names]))
    if len(points) != n_grid_points:
        raise ValueError(f'manifest lists {len(points)} points but the axis values span a grid of {n_grid_points}')
    return axis_names, axis_values, points


def join_point(observables, column_index, scores, obs_selection, rng):
    """Join one grid point's scores to its TSV rows and apply the selection.

    observables   : (n_tsv_rows, n_columns) float array, the TSV data rows
    column_index  : dict column name -> column of `observables`
    scores        : mapping with the score-file arrays (see the module docstring)
    obs_selection : list of registry names that will be fitted; events outside
                    the input range of any of their transforms are dropped, as
                    scan_svj.py does before it writes a raw store
    rng           : numpy Generator for the accept-reject of selection_probability

    Returns (joined, counters):
      joined   : (n_kept, n_columns + 3) float array, the TSV columns followed by
                 clfLogit, clfLogitJet1, clfLogitJet2
      counters : dict with n_scored, selection_probability_sum, n_selected (kept
                 by accept-reject) and n_kept (also finite and inside the fit ranges)
    """
    tsv_row = np.asarray(scores['tsv_row'], dtype=np.int64)
    event_logit = np.asarray(scores['event_logit'], dtype=np.float64)
    jet_logit = np.asarray(scores['jet_logit'], dtype=np.float64)
    if jet_logit.shape != (len(tsv_row), 2) or event_logit.shape != (len(tsv_row),):
        raise ValueError(f'score arrays disagree in length: tsv_row {tsv_row.shape}, '
                         f'event_logit {event_logit.shape}, jet_logit {jet_logit.shape}')
    if len(tsv_row) and (tsv_row.min() < 0 or tsv_row.max() >= len(observables)):
        raise ValueError(f'tsv_row runs to {tsv_row.max()} but the TSV has {len(observables)} data rows')
    if len(np.unique(tsv_row)) != len(tsv_row):
        raise ValueError('tsv_row lists a TSV row more than once')

    if 'selection_probability' in scores:
        selection_probability = np.asarray(scores['selection_probability'], dtype=np.float64)
        # written as "not all inside" so that a NaN probability is refused too: NaN fails every
        # comparison, and would otherwise pass a check for values below 0 or above 1
        if selection_probability.shape != tsv_row.shape \
                or not np.all((selection_probability >= 0) & (selection_probability <= 1)):
            raise ValueError('selection_probability must have one value in [0, 1] per scored event')
    else:
        selection_probability = np.ones(len(tsv_row))
    # '<' so that probability 0 is never kept and probability 1 always is (random() is in [0, 1))
    is_selected = rng.random(len(tsv_row)) < selection_probability

    joined = np.column_stack([observables[tsv_row], event_logit, jet_logit])
    joined_column_index = {**column_index,
                           **{name: observables.shape[1] + offset for offset, name in enumerate(SCORE_COLUMNS)}}
    is_in_fit_range, _ = event_valid_mask(joined, obs_selection, joined_column_index)
    fitted_columns = [joined_column_index[OBSERVABLES[name]['col']] for name in obs_selection]
    is_kept = is_selected & is_in_fit_range & np.isfinite(joined[:, fitted_columns]).all(axis=1)
    counters = {'n_scored': int(len(tsv_row)),
                'selection_probability_sum': float(selection_probability.sum()),
                'n_selected': int(is_selected.sum()),
                'n_kept': int(is_kept.sum())}
    return joined[is_kept], counters


def main():
    parser = argparse.ArgumentParser(description='Join external classifier scores to generator TSVs as a raw store.')
    parser.add_argument('manifest', help='tab-separated manifest of grid points (see the module docstring)')
    parser.add_argument('--out-dir', required=True, help='directory for the raw store, the axes NPZ and the meta JSON')
    parser.add_argument('--obs', required=True,
                        help='comma-separated registry names that will be fitted; events outside their fit ranges are dropped')
    parser.add_argument('--seed', type=int, default=1, help='seed of the accept-reject of selection_probability')
    parser.add_argument('--description', default='',
                        help='one line on the model and selection behind these events, shown by the GUI')
    args = parser.parse_args()

    obs_selection = [name.strip() for name in args.obs.split(',')]
    validate_scan_selection(obs_selection)
    axis_names, axis_values, points = read_manifest(args.manifest)
    grid_shape = tuple(len(axis_values[name]) for name in axis_names)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_counters = {name: np.zeros(grid_shape) for name in
                     ('n_generated', 'n_scored', 'selection_probability_sum', 'n_selected', 'n_kept')}
    writer = None
    for grid_index, tsv_path, score_path in points:
        observables, column_index = load_tsv(tsv_path)
        observables = np.atleast_2d(observables)
        scores = np.load(score_path)
        # the seed sequence takes the grid index, so each point's draws do not depend on manifest order
        rng = np.random.default_rng([args.seed, *grid_index])
        joined, counters = join_point(observables, column_index, scores, obs_selection, rng)
        if writer is None:
            tsv_column_names = sorted(column_index, key=column_index.get)
            writer = raw_store.RawWriter(out_dir / RAW_STORE_STEM, tsv_column_names + list(SCORE_COLUMNS),
                                         axis_names, append=False)
        writer.append(grid_index, joined)
        grid_counters['n_generated'][grid_index] = int(scores['n_generated'])
        for name, value in counters.items():
            grid_counters[name][grid_index] = value
    writer.close()

    scan_params = np.stack(np.meshgrid(*(axis_values[name] for name in axis_names), indexing='ij'), axis=-1)
    np.savez(out_dir / AXES_NPZ_NAME,
             axis_names=np.array(axis_names, dtype=object),
             scan_params=scan_params,
             scan_param_names=np.array(axis_names, dtype=object),
             **{f'{name}_vals': axis_values[name] for name in axis_names})
    meta = {
        'scan_axes': {name: [float(value) for value in axis_values[name]] for name in axis_names},
        'fixed_params': {},
        'derived_exprs': {},
        'external_events': {
            'description': args.description,
            'manifest': str(Path(args.manifest).resolve()),
            'accept_reject_seed': args.seed,
            'range_checked_observables': obs_selection,
            **{name: values.tolist() for name, values in grid_counters.items()},
        },
        # fraction of generated events that pass the selection: what the GUI multiplies the rate by
        'selection_acceptance': (grid_counters['selection_probability_sum'] / grid_counters['n_generated']).tolist(),
    }
    (out_dir / META_JSON_NAME).write_text(json.dumps(meta, indent=1))
    print(f'{len(points)} grid points, {int(grid_counters["n_kept"].sum())} events kept of '
          f'{int(grid_counters["n_scored"].sum())} scored; fewest kept at one point: {int(grid_counters["n_kept"].min())}')
    print(f'Saved -> {out_dir}')


if __name__ == '__main__':
    main()
