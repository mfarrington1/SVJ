# An external classifier score as an observable

The generator computes its 28 observables itself. A neural-network score is
different: it is computed outside this repository, from the
[constituent dump](constituent-dump.md), and exists only for the events the
network could be run on. `src/run_regression/join_classifier_scores.py` brings
such a score back in, as three more columns of a raw store, so that it is
fitted, interpolated, plotted and cut on like any other observable.

| Registry name | Meaning |
|---|---|
| `clfLogit` | event score (the sum of the two jet logits) |
| `clfLogitJet1`, `clfLogitJet2` | logit of the leading and of the subleading jet |

All three use the `identity` pipeline with a `gennorm` distribution: a logit
takes either sign, which rules out Box-Cox. None is in `DEFAULT_SCAN`, so the
committed scans and an ordinary `scan_svj.py` run are unaffected.

## Steps

1. Generate each grid point with the constituent dump on, keeping its TSV.
2. Outside this repository, score the dumped events and write one **score file**
   per grid point (layout in the module docstring of
   `join_classifier_scores.py`): the TSV row of every scored event, its event
   and jet logits, the number of generated events, and optionally a selection
   probability per event.
3. Write a **manifest**, one line per grid point: the TSV, the score file and
   the value of every scan axis.
4. Join, fit, view:

```bash
python src/run_regression/join_classifier_scores.py manifest.tsv --out-dir OUT \
    --obs clfLogit,leadVisPtLog,MET,HTLog --description "what these events are"
python src/run_regression/fit_raw.py OUT/svj_scan_raw.idx.npz \
    --scan-npz OUT/svj_scan_axes.npz --obs clfLogit,leadVisPtLog,MET,HTLog \
    --out-npz OUT/svj_scan.npz --n-workers 1
```

```python
show(scan_dir='OUT')
```

The scan axes are whatever the manifest names; the GUI builds its sliders from
them. The grid must be complete: every combination of axis values exactly once.

## What differs from an ordinary scan

**Only scored, selected events are stored.** A score exists only for events the
network accepts, and a selection given as a probability (a trigger turn-on) is
applied by accept-reject, because the fits and the copula are unweighted. The
draw is seeded by `--seed` and the grid index, so a re-run keeps the same
events.

**The acceptance is kept.** The fraction of generated events that pass,
`sum(selection_probability) / n_generated`, is written per grid point to
`svj_scan_meta.json` as `selection_acceptance`. The GUI interpolates it and
multiplies the signal rate by it, and shows it in the rate line. Without it the
signal yield would be too large by one over the acceptance, since every model
sample of such a scan is a selected event.

**VALIDATE is off.** The button runs this repository's generator from the
scan's own configuration keys. A scan built from external events has neither,
so the GUI refuses instead of overlaying a different model.

**The background panel needs a background with the same columns.** The
committed background cache has no score, so the panel reports the missing
observable and the significance line shows the signal yield only.

**Use the fixed-log variants of thresholded observables.** `leadVisPt`, `HT`
and `Meff` are fitted after a Box-Cox transform whose exponent is fitted per
grid point. For events selected by a jet-pT or trigger threshold that exponent
changes sign across the grid (about -1.2 where the spectrum piles up against
the threshold, +0.9 where it does not), and the linearly interpolated
parameters then describe no distribution: every model sample of these three
observables is NaN between such grid points, and the GUI shows nothing for
them. `leadVisPtLog`, `HTLog` and `MeffLog` fit the same columns in their
logarithm, which has no fitted exponent, and interpolate. Pass them to `--obs`
in place of the Box-Cox names.

## How well a single peak describes a score

`gennorm` has one peak. Check the fitted survival fractions against the events
before trusting a cut on the tail: the fit is by maximum likelihood over the
whole distribution, and the region above a tight cut carries little of its
weight.
