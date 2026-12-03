"""
tests/test_constituent_dump.py
==============================
Tests for the constituent dump (src/generate_events/svj_constituent_dump.h),
run through the driver `svj_constituent_dump_test` on hand-built events, and
for its reader (constituent_dump.py).

The driver needs FastJet only.  Build it with `make svj_constituent_dump_test`;
without it every test here is skipped.  Expected values are hand calculations
written out in the docstrings, or numpy sums of the inputs -- never output of
the code under test.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / 'src' / 'generate_events'))
from constituent_dump import read_constituent_dump

_DRIVER = _REPO / 'src' / 'generate_events' / 'svj_constituent_dump_test'


def _driver_runs():
    """True if the driver exists and loads its libraries (it exits with 2 on
    a missing argument; a loader failure gives another code or an OSError)."""
    try:
        return subprocess.run([str(_DRIVER)], capture_output=True).returncode == 2
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _driver_runs(), reason="needs `make svj_constituent_dump_test`")

PION, KAON_SHORT, PHOTON, MUON, NEUTRINO, DARK = 211, 310, 22, 13, 12, 51


def _particle(pdg_id, charge3, pt, eta, phi, mass=0.0, vertex_mm=(0.0, 0.0),
              decayed_mother=-1, is_final=True):
    """One particle line for the driver, from (pT, eta, phi, mass)."""
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    energy = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    # repr of a Python float round-trips exactly, so thresholds can be hit
    # exactly (numpy scalars print as np.float64(...), hence the conversion).
    numbers = [float(value) for value in (px, py, pz, energy, *vertex_mm)]
    return (f"{pdg_id} {charge3} " + ' '.join(repr(number) for number in numbers)
            + f" {decayed_mother} {int(is_final)}")


def _run(tmp_path, events, **selection):
    """Run the driver on `events` (a list of lists of particle lines)."""
    events_path = tmp_path / 'events.txt'
    events_path.write_text(''.join('event\n' + '\n'.join(event) + '\n'
                                   for event in events))
    prefix = str(tmp_path / 'dump')
    options = [f"{key}={float(value)!r}" for key, value in selection.items()]
    subprocess.run([str(_DRIVER), str(events_path), prefix] + options, check=True)
    return read_constituent_dump(prefix)


# Loose jet selection for one-jet anchors: one jet is enough, from 50 GeV.
_ONE_JET = dict(minJets=1, jetPtMin=50.0)


class TestSoftDrop:
    """Two massless particles at eta = 0, phi = -0.25 and +0.25: DeltaR = 0.5,
    so the Soft-Drop threshold is zcut * (DeltaR / R)^beta = 0.1 * 0.5 = 0.05."""

    def test_anchor_soft_branch_below_threshold_is_dropped(self, tmp_path):
        """Anchor: pT 96 and 4, z = 0.04 < 0.05.  The soft particle is groomed
        away and the jet is the hard one alone: pT 96, one constituent.
        Catches a threshold without the (DeltaR / R) factor (0.04 < 0.1 would
        also drop, so see the next test) and z computed from energies."""
        dump = _run(tmp_path, [[_particle(PHOTON, 0, 96.0, 0.0, -0.25),
                                _particle(PHOTON, 0, 4.0, 0.0, 0.25)]], **_ONE_JET)
        assert dump['jet_n_constituents'].tolist() == [1]
        assert dump['jet'][0, 0] == pytest.approx(96.0, rel=1e-6)
        assert dump['jet'][0, 2] == pytest.approx(-0.25, abs=1e-6)

    def test_anchor_soft_branch_above_threshold_is_kept(self, tmp_path):
        """Anchor: pT 94 and 6, z = 0.06 > 0.05, kept (a threshold of zcut
        alone, 0.1, would drop it).  Jet pT is the vector sum:
        sqrt(94^2 + 6^2 + 2*94*6*cos 0.5) = sqrt(8872 + 1128*0.8775826)
        = 99.3072.  Tolerance 1e-5: float32 storage."""
        dump = _run(tmp_path, [[_particle(PHOTON, 0, 94.0, 0.0, -0.25),
                                _particle(PHOTON, 0, 6.0, 0.0, 0.25)]], **_ONE_JET)
        assert dump['jet_n_constituents'].tolist() == [2]
        assert dump['jet'][0, 0] == pytest.approx(99.3072, rel=1e-5)


class TestImpactParameter:

    def test_anchor_sign_and_value(self, tmp_path):
        """Anchor: production vertex (1 mm, 0), track at phi = 30 degrees.
        d0 = (y_v p_x - x_v p_y) / pT = -1 mm * sin 30 = -0.5 mm.
        Catches the opposite sign convention, which satisfies every symmetry
        and would turn real displaced decays into negative lifetime-signed
        impact parameters downstream."""
        dump = _run(tmp_path, [[_particle(PION, 3, 120.0, 0.0, np.pi / 6,
                                          vertex_mm=(1.0, 0.0))]], **_ONE_JET)
        assert dump['constituent'][0, 4] == pytest.approx(-0.5, abs=1e-6)

    def test_neutral_particle_has_zero(self, tmp_path):
        """A neutral particle leaves no track: d0 is stored as 0 whatever its
        production vertex."""
        dump = _run(tmp_path, [[_particle(PHOTON, 0, 120.0, 0.0, np.pi / 6,
                                          vertex_mm=(1.0, 0.0))]], **_ONE_JET)
        assert dump['constituent'][0, 4] == 0.0


def _kaon_decay_event(pion_vertex_y_mm):
    """A 200 GeV pion along +x, and next to it a K0_S whose two pions fly
    exactly along +x from the vertex (0, pion_vertex_y_mm): each has
    d0 = y_v * p_x / pT = pion_vertex_y_mm exactly."""
    return [
        _particle(PION, 3, 200.0, 0.0, 0.0),
        _particle(KAON_SHORT, 0, 30.0, 0.0, 0.0, mass=0.4976, is_final=False),
        _particle(PION, 3, 20.0, 0.0, 0.0, vertex_mm=(0.0, pion_vertex_y_mm),
                  decayed_mother=1),
        _particle(-PION, -3, 10.0, 0.0, 0.0, vertex_mm=(0.0, pion_vertex_y_mm),
                  decayed_mother=1),
    ]


class TestDisplacedDecays:

    def test_edge_decay_at_exactly_the_limit_is_kept(self, tmp_path):
        """Edge, |d0| exactly 5 mm: the rule undoes decays with |d0| > 5 mm,
        so this one stays and the two decay pions are constituents."""
        dump = _run(tmp_path, [_kaon_decay_event(5.0)], **_ONE_JET)
        assert sorted(dump['constituent_pdg_id'].tolist()) == [-PION, PION, PION]
        assert np.sort(dump['constituent'][:, 4]).tolist() == [0.0, 5.0, 5.0]

    def test_edge_decay_just_beyond_the_limit_is_undone(self, tmp_path):
        """Edge, |d0| = 5.0001 mm: the decay is undone.  The K0_S is written
        as one neutral constituent (pT 30, d0 0) and its pions are gone."""
        dump = _run(tmp_path, [_kaon_decay_event(5.0001)], **_ONE_JET)
        assert sorted(dump['constituent_pdg_id'].tolist()) == [PION, KAON_SHORT]
        kaon = dump['constituent'][dump['constituent_pdg_id'] == KAON_SHORT][0]
        assert kaon[0] == pytest.approx(30.0, rel=1e-6)
        assert kaon[4] == 0.0

    def test_cascade_is_undone_as_far_up_as_needed(self, tmp_path):
        """Omega- -> Xi- K0_L at a vertex where the Xi- has d0 = 8 mm, then
        Xi- -> Lambda pi- with the pion at d0 = 20 mm.  Undoing the Xi- decay
        makes the Xi- final, and it is itself displaced, so the Omega- decay
        is undone as well: the constituents are the prompt pion and the
        Omega- (PDG 3334) at d0 = 0, and the K0_L is gone with it.  The Xi-
        comes before its daughters in the record, so only a second pass sees
        it: catches a single pass over the particles."""
        event = [
            _particle(PION, 3, 200.0, 0.0, 0.0),
            _particle(3334, -3, 60.0, 0.0, 0.0, mass=1.6725, is_final=False),
            _particle(3312, -3, 40.0, 0.0, 0.0, mass=1.3217, vertex_mm=(0.0, 8.0),
                      decayed_mother=1, is_final=False),
            _particle(130, 0, 20.0, 0.0, 0.0, mass=0.4976, vertex_mm=(0.0, 8.0),
                      decayed_mother=1),
            _particle(3122, 0, 30.0, 0.0, 0.0, mass=1.1157, vertex_mm=(0.0, 20.0),
                      decayed_mother=2),
            _particle(-PION, -3, 10.0, 0.0, 0.0, vertex_mm=(0.0, 20.0),
                      decayed_mother=2),
        ]
        dump = _run(tmp_path, [event], **_ONE_JET)
        assert sorted(dump['constituent_pdg_id'].tolist()) == [PION, 3334]
        assert dump['constituent'][:, 4].tolist() == [0.0, 0.0]


class TestSelectionEdges:

    def test_edge_muon_at_exactly_the_threshold_leaves_the_jet(self, tmp_path):
        """Edge, muon pT exactly 7 GeV (>= 7): listed as a muon, not a
        constituent, and not part of the jet (jet pT 200, not 207)."""
        dump = _run(tmp_path, [[_particle(PION, 3, 200.0, 0.0, 0.0),
                                _particle(MUON, -3, 7.0, 0.0, 0.0)]], **_ONE_JET)
        assert dump['constituent_pdg_id'].tolist() == [PION]
        assert dump['muon'][:, 0].tolist() == [7.0]
        assert dump['muon_charge'].tolist() == [-1]
        assert dump['jet'][0, 0] == pytest.approx(200.0, rel=1e-6)

    def test_edge_muon_just_below_the_threshold_stays_in_the_jet(self, tmp_path):
        """Edge, muon pT 6.9999 GeV: an ordinary charged constituent."""
        dump = _run(tmp_path, [[_particle(PION, 3, 200.0, 0.0, 0.0),
                                _particle(MUON, -3, 6.9999, 0.0, 0.0)]], **_ONE_JET)
        assert sorted(dump['constituent_pdg_id'].tolist()) == [MUON, PION]
        assert len(dump['muon']) == 0
        assert dump['jet'][0, 0] == pytest.approx(206.9999, rel=1e-6)

    def test_edge_constituent_pt_threshold(self, tmp_path):
        """Edge, constituent pT exactly 0.5 GeV (> 0.5 required): dropped from
        the constituents; 0.5001 GeV is kept.  The jet itself keeps both."""
        dump = _run(tmp_path, [[_particle(PION, 3, 200.0, 0.0, 0.0),
                                _particle(PHOTON, 0, 0.5, 0.0, 0.01),
                                _particle(PHOTON, 0, 0.5001, 0.0, -0.01)]], **_ONE_JET)
        assert dump['jet_n_constituents'].tolist() == [2]
        assert np.sort(dump['constituent'][:, 0]) == pytest.approx([0.5001, 200.0], rel=1e-6)

    def test_edge_jet_pt_and_jet_count(self, tmp_path):
        """Edges of the event selection, with the default cuts (two jets above
        100 GeV).  Event 0: jets at 300 and exactly 100 GeV -- the second fails
        pT > 100, one jet left, not dumped.  Event 1: 300 and 100.01 GeV --
        exactly two jets, dumped.  Event 2: one jet -- not dumped.
        Also the row mapping: the dumped event carries row 1."""
        def two_jets(second_jet_pt):
            return [_particle(PION, 3, 300.0, 0.0, 0.0),
                    _particle(PION, 3, second_jet_pt, 0.0, np.pi)]
        dump = _run(tmp_path, [two_jets(100.0), two_jets(100.01),
                               [_particle(PION, 3, 300.0, 0.0, 0.0)]])
        assert dump['n_dumped'] == 1 and dump['n_generated'] == 3
        assert dump['event_tsv_row'].tolist() == [1]
        assert dump['event_n_jets'].tolist() == [2]
        assert dump['jet'][:, 0] == pytest.approx([300.0, 100.01], rel=1e-6)


def _random_events(n_events):
    """Events of two back-to-back sprays of 30 particles each, drawn from a
    fixed seed: charged and neutral hadrons, photons, muons, neutrinos and
    dark particles, a tenth of the charged ones from a displaced vertex."""
    rng = np.random.default_rng(20261130)
    species = [(PION, 3), (-PION, -3), (PHOTON, 0), (130, 0), (MUON, -3),
               (-MUON, 3), (NEUTRINO, 0), (DARK, 0)]
    events = []
    for _ in range(n_events):
        axis_eta, axis_phi = rng.uniform(-1.5, 1.5), rng.uniform(-np.pi, np.pi)
        event = []
        for side in (0.0, np.pi):
            for _ in range(30):
                pdg_id, charge3 = species[rng.integers(len(species))]
                vertex_mm = ((rng.uniform(-3, 3), rng.uniform(-3, 3))
                             if rng.random() < 0.1 else (0.0, 0.0))
                event.append(_particle(
                    pdg_id, charge3, rng.exponential(12.0),
                    (1 if side == 0.0 else -1) * axis_eta + rng.normal(0, 0.25),
                    axis_phi + side + rng.normal(0, 0.25), vertex_mm=vertex_mm))
        events.append(event)
    return events


def _cartesian(pt, eta, phi, energy):
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), energy], axis=-1)


class TestProperties:

    def test_selection_holds_for_every_dumped_object(self, tmp_path):
        """Properties over 40 random events, default cuts: constituents have
        pT > 0.5 and |eta| < 2.5; none is a muon with pT >= 7, a neutrino or a
        dark particle; listed muons have pT >= 7 and |eta| < 2.5; jets have
        pT > 100, |eta| < 2.5 and descend in pT within an event; neutral
        constituents have d0 = 0.  Exact comparisons on stored float32
        values, except the jet ordering."""
        dump = _run(tmp_path, _random_events(40))
        assert dump['n_dumped'] >= 30, "the random events should mostly pass"
        constituent_pt, constituent_eta = dump['constituent'][:, 0], dump['constituent'][:, 1]
        constituent_abs_id = np.abs(dump['constituent_pdg_id'])
        assert np.all(constituent_pt > 0.5) and np.all(np.abs(constituent_eta) < 2.5)
        assert not np.any((constituent_abs_id == MUON) & (constituent_pt >= 7.0))
        assert not np.any(np.isin(constituent_abs_id, [NEUTRINO, DARK]))
        assert np.all(dump['constituent'][dump['constituent_charge3'] == 0, 4] == 0.0)
        assert np.all(dump['muon'][:, 0] >= 7.0) and np.all(np.abs(dump['muon'][:, 1]) < 2.5)
        assert np.all(np.abs(dump['muon_charge']) == 1)
        assert np.all(dump['jet'][:, 0] > 100.0) and np.all(np.abs(dump['jet'][:, 1]) < 2.5)
        first_jet = 0
        for n_jets in dump['event_n_jets']:
            assert n_jets >= 2
            assert np.all(np.diff(dump['jet'][first_jet:first_jet + n_jets, 0]) <= 0)
            first_jet += n_jets

    def test_constituents_sum_to_the_groomed_jet(self, tmp_path):
        """Property: with the constituent cuts off, the constituents of each
        jet sum to the groomed jet's four-momentum.  Tolerance 1e-5 of the jet
        energy per component: both sides are stored as float32 (pT, eta, phi)
        triples, each good to ~1e-7 relative, and a jet has up to ~30
        constituents.  Catches constituents taken from the ungroomed jet."""
        dump = _run(tmp_path, _random_events(40),
                    constituentPtMin=0.0, constituentAbsEtaMax=1e9)
        constituent_p4 = _cartesian(*dump['constituent'][:, :4].astype(np.float64).T)
        jet_pt, jet_eta, jet_phi, jet_mass = dump['jet'].astype(np.float64).T
        jet_energy = np.sqrt((jet_pt * np.cosh(jet_eta)) ** 2 + jet_mass ** 2)
        jet_p4 = _cartesian(jet_pt, jet_eta, jet_phi, jet_energy)
        first_constituent = 0
        for jet_index, n_constituents in enumerate(dump['jet_n_constituents']):
            summed = constituent_p4[first_constituent:first_constituent + n_constituents].sum(axis=0)
            assert summed == pytest.approx(jet_p4[jet_index], abs=1e-5 * jet_energy[jet_index])
            first_constituent += n_constituents


class TestReader:

    def test_truncated_dump_is_refused(self, tmp_path):
        """A dump whose constituent file lost its last row (a job killed while
        writing) raises instead of loading as a smaller dump."""
        _run(tmp_path, _random_events(3))
        prefix = str(tmp_path / 'dump')
        constituents = np.load(prefix + '_constituent.npy')
        np.save(prefix + '_constituent.npy', constituents[:-1])
        with pytest.raises(ValueError, match='constituents'):
            read_constituent_dump(prefix)
