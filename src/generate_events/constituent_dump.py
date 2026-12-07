"""
constituent_dump.py
===================
Reader for the constituent dump that svj_regression writes when the cfg key
`dump_prefix` is set (docs/constituent-dump.md).
"""

import os

import numpy as np

# Suffix of each file -> (dtype, number of columns; 0 for a 1-D array).
_ARRAYS = {
    'event':              ('<i4', 3),
    'jet':                ('<f4', 4),
    'jet_n_constituents': ('<i4', 0),
    'constituent':        ('<f4', 5),
    'constituent_id':     ('<i4', 2),
    'muon':               ('<f4', 4),
    'muon_charge':        ('<i4', 0),
    'counters':           ('<i8', 0),
}


def read_constituent_dump(prefix):
    """
    Load the dump written as `<prefix>_<array>.npy`.

    Returns a dict of arrays (E dumped events, J jets, C constituents, M muons):

      event_tsv_row         (E,)   row of the event in the observables TSV
      event_n_jets          (E,)   jets of the event; they are consecutive in `jet`
      event_n_muons         (E,)   muons of the event; consecutive in `muon`
      jet                   (J, 4) groomed jet pT [GeV], eta, phi, mass [GeV],
                                   by descending pT within an event
      jet_n_constituents    (J,)   constituents of the jet; consecutive in
                                   `constituent`, by descending pT
      constituent           (C, 5) pT [GeV], eta, phi, E [GeV], d0 [mm]
                                   (d0 is 0 for neutral particles)
      constituent_pdg_id    (C,)
      constituent_charge3   (C,)   three times the electric charge
      muon                  (M, 4) pT [GeV], eta, phi, d0 [mm]
      muon_charge           (M,)   +1 or -1
      n_requested, n_generated, n_tsv_rows, n_dumped   Python ints
      cross_section_pb, cross_section_error_pb
                            cross section of the generated process and its
                            statistical error [pb], as PYTHIA estimates them
                            (open decay channels included); None for a dump
                            written without `<prefix>_cross_section.npy`.  One
                            unweighted event stands for
                            cross_section_pb / n_generated.

    Raises ValueError if the files disagree with each other: a dump cut short
    by a killed job must not be read as a smaller, valid one.
    """
    raw = {}
    for name, (dtype, n_columns) in _ARRAYS.items():
        array = np.load(f"{prefix}_{name}.npy")
        expected_ndim = 1 if n_columns == 0 else 2
        if (array.dtype != np.dtype(dtype) or array.ndim != expected_ndim
                or (n_columns and array.shape[1] != n_columns)):
            raise ValueError(
                f"{prefix}_{name}.npy: dtype {array.dtype}, shape {array.shape}; "
                f"expected {dtype} with {n_columns or 'no'} columns")
        raw[name] = array

    if raw['counters'].shape != (4,):
        raise ValueError(f"{prefix}_counters.npy: expected 4 counters")
    n_requested, n_generated, n_tsv_rows, n_dumped = (int(c) for c in raw['counters'])

    event_n_jets = raw['event'][:, 1]
    event_n_muons = raw['event'][:, 2]
    counts = [
        ('dumped events', len(raw['event']), n_dumped),
        ('jets', len(raw['jet']), int(event_n_jets.sum())),
        ('jet constituent counts', len(raw['jet_n_constituents']), len(raw['jet'])),
        ('constituents', len(raw['constituent']), int(raw['jet_n_constituents'].sum())),
        ('constituent ids', len(raw['constituent_id']), len(raw['constituent'])),
        ('muons', len(raw['muon']), int(event_n_muons.sum())),
        ('muon charges', len(raw['muon_charge']), len(raw['muon'])),
    ]
    for what, found, expected in counts:
        if found != expected:
            raise ValueError(f"{prefix}: {found} {what}, expected {expected}")

    cross_section_pb = cross_section_error_pb = None
    cross_section_path = f"{prefix}_cross_section.npy"
    if os.path.exists(cross_section_path):
        cross_section = np.load(cross_section_path)
        if cross_section.dtype != np.dtype('<f8') or cross_section.shape != (2,):
            raise ValueError(
                f"{cross_section_path}: dtype {cross_section.dtype}, shape "
                f"{cross_section.shape}; expected two <f8 values")
        cross_section_pb, cross_section_error_pb = (float(v) for v in cross_section)

    return {
        'cross_section_pb': cross_section_pb,
        'cross_section_error_pb': cross_section_error_pb,
        'event_tsv_row': raw['event'][:, 0],
        'event_n_jets': event_n_jets,
        'event_n_muons': event_n_muons,
        'jet': raw['jet'],
        'jet_n_constituents': raw['jet_n_constituents'],
        'constituent': raw['constituent'],
        'constituent_pdg_id': raw['constituent_id'][:, 0],
        'constituent_charge3': raw['constituent_id'][:, 1],
        'muon': raw['muon'],
        'muon_charge': raw['muon_charge'],
        'n_requested': n_requested,
        'n_generated': n_generated,
        'n_tsv_rows': n_tsv_rows,
        'n_dumped': n_dumped,
    }
