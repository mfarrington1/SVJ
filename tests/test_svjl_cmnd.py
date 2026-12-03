"""
tests/test_svjl_cmnd.py
=======================
Tests for src/generate_events/svjl_cmnd.py, the PYTHIA command file of the
ATLAS leptonic semi-visible-jet model.

Anchors come from the ATLAS job options, transcribed in
tests/atlas_svjl_job_options.py and, where /cvmfs is mounted, read from the
job-option files themselves.  Hand-computed numbers are spelled out in each
docstring.  No PYTHIA binary is required.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src' / 'generate_events'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from svjl_cmnd import (ATLAS_BENCHMARKS, ATLAS_DARK_RHO_VISIBLE_FRACTIONS,
                       dark_rho_branching_ratios, dark_pion_decay_quark,
                       snowmass_dark_quark_mass,
                       svjl_process_commands, atlas_run_commands, write_cmnd, main)
from atlas_svjl_job_options import COMMANDS_BEFORE_DECAY_TABLES_1500, DECAY_TABLES

_JOB_OPTION_DIR = Path('/cvmfs/atlas.cern.ch/repo/sw/Generators/MCJobOptions/802xxx')
_ATLAS_DARK_RHO_MASS = 15.4919   # GeV, as printed in the job options


def _job_option_commands(job_option_text):
    """The strings of `genSeq.Pythia8.Commands += [...]`, in order, skipping
    the lines the job options comment out."""
    command_block = job_option_text.split('genSeq.Pythia8.Commands += [', 1)[1].split(']', 1)[0]
    return [command
            for line in command_block.splitlines() if not line.lstrip().startswith('#')
            for command in re.findall(r'"([^"]*)"', line)]


def _transcribed_job_options(m_zprime, r_inv):
    """The job options' command list for one sample, from the transcription."""
    commands = list(COMMANDS_BEFORE_DECAY_TABLES_1500)
    for key, value in (('m0', m_zprime), ('mMin', m_zprime - 1), ('mMax', m_zprime + 1)):
        (position,) = [i for i, command in enumerate(commands)
                       if command.startswith(f"4900023:{key} = ")]
        commands[position] = f"4900023:{key} = {value:.0f}"
    return commands + DECAY_TABLES[r_inv]


def _written_branching_ratios(commands, particle):
    """Branching ratios printed in the decay-table lines of `particle`."""
    return [float(command.split('=')[1].split()[1]) for command in commands
            if re.match(rf"{particle}:(one|add)Channel", command)]


class TestBenchmarksMatchJobOptions:

    @pytest.mark.parametrize('dsid', sorted(ATLAS_BENCHMARKS))
    def test_commands_equal_transcribed_job_options(self, dsid):
        """Anchor: with set_lambda=False the generated list equals the job
        options line by line, for all six samples.  Catches any transcription
        slip: alphaOrder = 0, a missing channel, a wrong mass window, a
        visible fraction that does not reproduce the printed six digits."""
        m_zprime, r_inv = ATLAS_BENCHMARKS[dsid]
        assert (svjl_process_commands(m_zprime, r_inv, set_lambda=False)
                == _transcribed_job_options(m_zprime, r_inv))

    @pytest.mark.skipif(not _JOB_OPTION_DIR.is_dir(), reason="needs /cvmfs/atlas.cern.ch")
    @pytest.mark.parametrize('dsid', sorted(ATLAS_BENCHMARKS))
    def test_commands_equal_job_option_file(self, dsid):
        """Anchor, against the source itself: the same comparison with the
        command strings read from the job-option file on /cvmfs, which also
        guards the transcription."""
        (job_option_path,) = (_JOB_OPTION_DIR / str(dsid)).glob('mc.*.py')
        job_option_commands = _job_option_commands(job_option_path.read_text())
        m_zprime, r_inv = ATLAS_BENCHMARKS[dsid]
        assert svjl_process_commands(m_zprime, r_inv, set_lambda=False) == job_option_commands

    def test_set_lambda_adds_exactly_one_line(self):
        """The default (set_lambda=True) differs from the job options by the
        single line `HiddenValley:setLambda = on`, placed where the job
        options have it commented out: straight after alphaOrder."""
        with_flag = svjl_process_commands(1500.0, 0.3)
        position = with_flag.index("HiddenValley:setLambda = on")
        assert with_flag[position - 1] == "HiddenValley:alphaOrder = 1"
        assert (with_flag[:position] + with_flag[position + 1:]
                == _transcribed_job_options(1500.0, 0.3))

    def test_anchor_muon_branching_ratio(self):
        """Anchor: BR(dark rho -> mu mu) at r_inv = 0.3 is 0.105075 in the job
        options.  Tolerance 5e-7: half a unit of the sixth printed digit."""
        branching_ratios = dark_rho_branching_ratios(0.3, _ATLAS_DARK_RHO_MASS)
        assert branching_ratios[13] == pytest.approx(0.105075, abs=5e-7)


class TestDarkRhoBranchingRatios:

    def test_sum_to_one_and_visible_sum(self):
        """Properties, 2000 fixed-seed draws of (r_inv, m_dark_rho, br_mumu):
        the branching ratios sum to 1 and the visible ones to 1 - r_inv.
        Tolerance 1e-12: nine O(1) doubles accumulate ~1e-15 of rounding.
        The second property catches closed channels being renormalised
        together with the invisible one, which would raise r_inv."""
        rng = np.random.default_rng(20261130)
        for _ in range(2000):
            r_inv = rng.uniform(0.0, 1.0)
            m_dark_rho = rng.uniform(0.3, 60.0)
            br_mumu = (None if rng.random() < 0.5
                       else rng.uniform(0.0, 1.0 - r_inv))
            branching_ratios = dark_rho_branching_ratios(r_inv, m_dark_rho, br_mumu)
            visible_sum = sum(value for key, value in branching_ratios.items()
                              if key != 'invisible')
            assert all(value >= 0.0 for value in branching_ratios.values())
            assert branching_ratios['invisible'] == r_inv
            assert visible_sum == pytest.approx(1.0 - r_inv, abs=1e-12)
            assert sum(branching_ratios.values()) == pytest.approx(1.0, abs=1e-12)
            if br_mumu is not None:
                assert branching_ratios[13] == br_mumu

    def test_written_branching_ratios_sum_to_one(self):
        """The six-digit numbers printed into the command file sum to 1 within
        5e-6 (nine channels, each rounded by at most 5e-7).  PYTHIA rescales
        a table to 1, so this bounds the distortion from printing."""
        for r_inv in (0.0, 0.123456, 0.3, 0.5, 0.7, 0.987654, 1.0):
            commands = svjl_process_commands(1500.0, r_inv)
            for particle in (4900111, 4900113, 4900213):
                assert sum(_written_branching_ratios(commands, particle)) == pytest.approx(
                    1.0, abs=5e-6)

    def test_edge_bottom_threshold(self):
        """Edge, exactly on the b bbar threshold 2 * 5.27934 = 10.55868 GeV:
        closed at the threshold (no phase space), open just above.  Catches
        `>=` in the comparison."""
        assert dark_rho_branching_ratios(0.3, 10.55868)[5] == 0.0
        assert dark_rho_branching_ratios(0.3, 10.55869)[5] > 0.0

    def test_edge_tau_threshold(self):
        """Edge, exactly on the tau tau threshold 2 * 1.77686 = 3.55372 GeV."""
        assert dark_rho_branching_ratios(0.3, 3.55372)[15] == 0.0
        assert dark_rho_branching_ratios(0.3, 3.55373)[15] > 0.0

    def test_anchor_closed_bottom_is_shared_out(self):
        """Anchor, hand calculation at r_inv = 0.3, m_dark_rho = 8 GeV (b bbar
        closed).  The open fractions sum to 1 - 0.04729825 = 0.95270175 (of a
        table normalised to 1.00000005), so
        BR(mu mu) = 0.7 * 0.1501074 / 0.95270175 = 0.110291.
        Tolerance 1e-6 covers the 5e-8 normalisation of the fractions."""
        branching_ratios = dark_rho_branching_ratios(0.3, 8.0)
        assert branching_ratios[5] == 0.0
        assert branching_ratios[13] == pytest.approx(0.110291, abs=1e-6)

    def test_anchor_requested_muon_branching_ratio(self):
        """Anchor, hand calculation at r_inv = 0.3, br_mumu = 0.4: the other
        visible channels share 0.3 in proportion to their fractions, which sum
        to 1 - 0.1501074 = 0.8498926.
        BR(e e) = 0.3 * 0.1501074 / 0.8498926 = 0.052986."""
        branching_ratios = dark_rho_branching_ratios(0.3, _ATLAS_DARK_RHO_MASS, br_mumu=0.4)
        assert branching_ratios[13] == 0.4
        assert branching_ratios[11] == pytest.approx(0.052986, abs=1e-6)

    def test_edge_muon_request_limits(self):
        """Edges of br_mumu: 0 switches the channel off, 1 - r_inv leaves
        nothing for the others, anything above raises."""
        assert dark_rho_branching_ratios(0.3, 15.0, br_mumu=0.0)[13] == 0.0
        only_muons = dark_rho_branching_ratios(0.3, 15.0, br_mumu=0.7)
        assert only_muons[13] == 0.7
        assert all(only_muons[pdg_id] == 0.0 for pdg_id in (1, 2, 3, 4, 5, 11, 15))
        with pytest.raises(ValueError, match='br_mumu'):
            dark_rho_branching_ratios(0.3, 15.0, br_mumu=0.7000001)

    def test_no_open_visible_channel_raises(self):
        """Below the e e threshold nothing visible is open: a visible fraction
        cannot be carried, while r_inv = 1 needs none."""
        with pytest.raises(ValueError, match='no open visible'):
            dark_rho_branching_ratios(0.3, 0.0005)
        assert dark_rho_branching_ratios(1.0, 0.0005)['invisible'] == 1.0


class TestCommandEdges:

    def test_edge_r_inv_zero(self):
        """Edge r_inv = 0: no invisible line; the first line of each table is
        still `oneChannel`, which is what discards PYTHIA's default table."""
        commands = svjl_process_commands(1500.0, 0.0)
        assert not any('51 -51' in command or '53 -53' in command for command in commands)
        assert "4900111:oneChannel = 1 1 91 4 -4" in commands
        dark_rho_table = [command for command in commands
                          if command.startswith("4900113:") and "Channel" in command]
        assert dark_rho_table[0].startswith("4900113:oneChannel = 1 ")
        assert all(command.startswith("4900113:addChannel = 1 ")
                   for command in dark_rho_table[1:])

    def test_edge_r_inv_one(self):
        """Edge r_inv = 1: each table is the invisible channel alone."""
        commands = svjl_process_commands(1500.0, 1.0)
        dark_meson_tables = [command for command in commands
                             if 'Channel' in command and not command.startswith('4900023:')]
        assert dark_meson_tables == [
            "4900111:oneChannel = 1 1 0 51 -51",
            "4900211:oneChannel = 1 1 0 51 -51",
            "4900113:oneChannel = 1 1 0 53 -53",
            "4900213:oneChannel = 1 1 0 53 -53",
        ]

    def test_edge_no_muon_line_at_zero(self):
        """Edge br_mumu = 0: the mu mu line is absent, not written with 0."""
        commands = svjl_process_commands(1500.0, 0.3, br_mumu=0.0)
        assert not any(command.endswith('13 -13') for command in commands)

    def test_edge_dark_pion_at_charm_threshold_raises(self):
        """Edge, exactly on 2 * 1.86484 = 3.72968 GeV: the dark pion's only
        visible decay (c cbar) is closed, so the model is undefined; just
        above it is fine, and r_inv = 1 never needs the channel."""
        with pytest.raises(ValueError, match='c cbar'):
            svjl_process_commands(1500.0, 0.3, m_dark_pion=3.72968)
        svjl_process_commands(1500.0, 0.3, m_dark_pion=3.72969)
        svjl_process_commands(1500.0, 1.0, m_dark_pion=3.0)

    def test_masses_scale_with_lambda(self):
        """Anchor, hand calculation at lambda_dark = 10 GeV: twice the ATLAS
        values, m_q = 10.4, m_pi = 16, m_rho = 10 * sqrt(9.6) = 30.9839,
        pTminFSR = 11."""
        commands = svjl_process_commands(1500.0, 0.3, lambda_dark=10.0)
        for expected in ("HiddenValley:Lambda = 10", "HiddenValley:pTminFSR = 11",
                         "4900101:m0 = 10.4", "4900111:m0 = 16", "4900113:m0 = 30.9839"):
            assert expected in commands


class TestLeptophobicDarkRho:

    _QUARKS = (1, 2, 3, 4, 5)
    _LEPTONS = (11, 13, 15)

    def test_properties_sum_leptons_closed_quark_ratios(self):
        """Properties, 2000 fixed-seed draws of (r_inv, m_dark_rho): the
        branching ratios sum to 1 (tolerance 1e-12: nine O(1) doubles), the
        invisible one is r_inv exactly, the three lepton channels are exactly
        0, and any two open quark channels keep the ratio of their ATLAS
        fractions (relative 1e-12).  The sum catches lepton channels zeroed
        without handing their share to the quarks."""
        rng = np.random.default_rng(20261202)
        for _ in range(2000):
            r_inv = rng.uniform(0.0, 0.999)
            m_dark_rho = rng.uniform(0.3, 60.0)
            branching_ratios = dark_rho_branching_ratios(r_inv, m_dark_rho, leptophobic=True)
            assert sum(branching_ratios.values()) == pytest.approx(1.0, abs=1e-12)
            assert branching_ratios['invisible'] == r_inv
            assert all(branching_ratios[lepton] == 0.0 for lepton in self._LEPTONS)
            open_quarks = [quark for quark in self._QUARKS if branching_ratios[quark] > 0.0]
            for quark in open_quarks[1:]:
                assert (branching_ratios[quark] / branching_ratios[open_quarks[0]]
                        == pytest.approx(ATLAS_DARK_RHO_VISIBLE_FRACTIONS[quark]
                                         / ATLAS_DARK_RHO_VISIBLE_FRACTIONS[open_quarks[0]],
                                         rel=1e-12))

    def test_anchor_quark_branching_ratios(self):
        """Anchor, hand calculation at r_inv = 0.3, m_dark_rho = 15.4919 GeV.
        The five quark fractions sum to
        0.2021497 + 0.0490401 + 0.2021497 + 0.0490401 + 0.04729825 = 0.54967785,
        so BR(u ubar) = 0.7 * 0.2021497 / 0.54967785 = 0.25743 and
        BR(b bbar) = 0.7 * 0.04729825 / 0.54967785 = 0.06023.
        Tolerance 5e-6: half a unit of the fifth digit.  Without the
        renormalisation BR(u ubar) would be 0.7 * 0.2021497 = 0.14150."""
        branching_ratios = dark_rho_branching_ratios(0.3, _ATLAS_DARK_RHO_MASS, leptophobic=True)
        assert branching_ratios[2] == pytest.approx(0.25743, abs=5e-6)
        assert branching_ratios[5] == pytest.approx(0.06023, abs=5e-6)

    def test_edge_closed_bottom_is_shared_among_quarks(self):
        """Edge, m_dark_rho = 8 GeV, below the b bbar threshold 10.55868 GeV:
        the channel is closed and the other four quarks share its part.  Hand
        calculation: they sum to 0.54967785 - 0.04729825 = 0.5023796, so
        BR(u ubar) = 0.7 * 0.2021497 / 0.5023796 = 0.281669 (tolerance 1e-6)."""
        branching_ratios = dark_rho_branching_ratios(0.3, 8.0, leptophobic=True)
        assert branching_ratios[5] == 0.0
        assert branching_ratios[2] == pytest.approx(0.281669, abs=1e-6)

    def test_edge_r_inv_zero_and_one(self):
        """Edges of r_inv: at 0 the quarks carry everything; at 1 nothing
        visible is left and no open channel is needed."""
        fully_visible = dark_rho_branching_ratios(0.0, _ATLAS_DARK_RHO_MASS, leptophobic=True)
        assert fully_visible['invisible'] == 0.0
        assert sum(fully_visible[quark] for quark in self._QUARKS) == pytest.approx(1.0, abs=1e-12)
        fully_invisible = dark_rho_branching_ratios(1.0, _ATLAS_DARK_RHO_MASS, leptophobic=True)
        assert fully_invisible['invisible'] == 1.0
        assert all(fully_invisible[pdg_id] == 0.0 for pdg_id in self._QUARKS + self._LEPTONS)

    def test_muon_request_is_refused(self):
        """A muon branching ratio cannot be asked of a leptophobic dark rho."""
        with pytest.raises(ValueError, match='leptophobic'):
            dark_rho_branching_ratios(0.3, _ATLAS_DARK_RHO_MASS, br_mumu=0.1, leptophobic=True)

    def test_no_lepton_lines_in_command_file(self):
        """The written dark-rho tables hold the invisible and five quark
        channels and no lepton pair."""
        commands = svjl_process_commands(1500.0, 0.3, leptophobic=True)
        for dark_rho in (4900113, 4900213):
            daughters = [command.split()[-2] for command in commands
                         if re.match(rf"{dark_rho}:(one|add)Channel", command)]
            assert daughters == ['53', '2', '1', '3', '4', '5']


class TestDarkPionDecayQuark:

    def test_anchor_charm_at_8_bottom_at_11p2(self):
        """Anchor: with the heaviest-open-pair rule the 8 GeV pion of the
        ATLAS samples decays to c cbar (b bbar needs 2 * 5.27934 = 10.55868
        GeV) and an 11.2 GeV pion (Lambda = 7 GeV) to b bbar.  Catches a
        threshold at the quark mass in place of twice the hadron mass, which
        would send the 8 GeV pion to b bbar."""
        assert dark_pion_decay_quark(8.0, heaviest_open_pair=True) == 4
        assert dark_pion_decay_quark(11.2, heaviest_open_pair=True) == 5

    def test_edge_exactly_on_bottom_threshold(self):
        """Edge, exactly on 10.55868 GeV: still c cbar (no phase space for
        two B mesons), b bbar just above.  Catches `>=`."""
        assert dark_pion_decay_quark(10.55868, heaviest_open_pair=True) == 4
        assert dark_pion_decay_quark(10.55869, heaviest_open_pair=True) == 5

    def test_edge_below_charm_threshold(self):
        """Edge, on the c cbar threshold 3.72968 GeV: the rule falls to
        s sbar, while the ATLAS choice (charm always) raises; below two pions
        nothing is open."""
        assert dark_pion_decay_quark(3.72968, heaviest_open_pair=True) == 3
        with pytest.raises(ValueError, match='c cbar'):
            dark_pion_decay_quark(3.72968)
        with pytest.raises(ValueError, match='no visible decay'):
            dark_pion_decay_quark(0.27, heaviest_open_pair=True)

    def test_default_is_charm_whatever_the_mass(self):
        """The default keeps the ATLAS table: c cbar also above the b bbar
        threshold."""
        assert dark_pion_decay_quark(8.0) == 4
        assert dark_pion_decay_quark(24.0) == 4

    @pytest.mark.parametrize('m_dark_pion, quark', [(8.0, 4), (16.0, 5)])
    def test_pion_table_has_one_visible_channel(self, m_dark_pion, quark):
        """Property of the written table: one invisible line and exactly one
        visible line, to the chosen quark pair, with branching ratio
        1 - r_inv."""
        commands = svjl_process_commands(1500.0, 0.3, m_dark_pion=m_dark_pion,
                                         pion_to_heaviest_open_pair=True)
        for dark_pion in (4900111, 4900211):
            table = [command for command in commands
                     if re.match(rf"{dark_pion}:(one|add)Channel", command)]
            assert table == [f"{dark_pion}:oneChannel = 1 0.3 0 51 -51",
                             f"{dark_pion}:addChannel = 1 0.7 91 {quark} -{quark}"]


class TestSnowmassQuarkMassAndProbVector:

    def test_anchor_snowmass_dark_quark_mass(self):
        """Anchor, hand calculation at Lambda = 5 GeV, m_pi = 8 GeV
        (m_pi / Lambda = 1.6): 5 + 5 * 1.6**2 / 30.25 = 5 + 0.42314 = 5.4231
        GeV.  Tolerance 5e-5: half a unit of the fourth decimal.  Catches the
        current mass returned without Lambda (0.4231) and the fit inverted
        with 5.5 in place of 5.5**2 (7.33)."""
        assert snowmass_dark_quark_mass(5.0, 8.0) == pytest.approx(5.4231, abs=5e-5)

    def test_edge_massless_pion_gives_lambda(self):
        """Edge, chiral limit m_pi = 0: the constituent mass is Lambda."""
        assert snowmass_dark_quark_mass(5.0, 0.0) == 5.0
        with pytest.raises(ValueError):
            snowmass_dark_quark_mass(0.0, 8.0)

    def test_prob_vector_line_and_limits(self):
        """The argument is written as `HiddenValley:probVector`; the default
        is the ATLAS 0.75 (also covered by the job-option anchors); values
        outside [0, 1] raise, the two limits do not."""
        assert "HiddenValley:probVector = 0.58" in svjl_process_commands(1500.0, 0.3, prob_vector=0.58)
        assert "HiddenValley:probVector = 0.75" in svjl_process_commands(1500.0, 0.3)
        svjl_process_commands(1500.0, 0.3, prob_vector=0.0)
        svjl_process_commands(1500.0, 0.3, prob_vector=1.0)
        with pytest.raises(ValueError, match='prob_vector'):
            svjl_process_commands(1500.0, 0.3, prob_vector=1.0000001)

    def test_main_passes_the_options(self, tmp_path):
        """The command line reaches all four options: at Lambda = 10 GeV the
        pion is at 16 GeV (b bbar), the Snowmass quark mass is
        10 + 16**2 / 302.5 = 10.8463 GeV, and no lepton line is written."""
        cmnd_path = tmp_path / 'point.cmnd'
        assert main(['--m-zprime', '1500', '--r-inv', '0.3', '--lambda-dark', '10',
                     '--leptophobic', '--pion-to-heaviest-open-pair',
                     '--snowmass-dark-quark-mass', '--prob-vector', '0.58',
                     '-o', str(cmnd_path)]) == 0
        written = cmnd_path.read_text().splitlines()
        assert "4900101:m0 = 10.8463" in written
        assert "HiddenValley:probVector = 0.58" in written
        assert "4900111:addChannel = 1 0.7 91 5 -5" in written
        assert not any(line.endswith(('11 -11', '13 -13', '15 -15')) for line in written)


class TestCommandFile:

    def test_run_commands_energy_and_tune(self):
        """Anchor: 13.6 TeV by default, and the A14 values of ATLAS's
        Pythia8_A14_NNPDF23LO_Common.py (three of them checked literally)."""
        run_commands = atlas_run_commands()
        for expected in ("Beams:eCM = 13600", "Tune:pp = 14",
                         "SpaceShower:alphaSvalue = 0.127",
                         "MultipartonInteractions:pT0Ref = 2.09",
                         "ColourReconnection:range = 1.71"):
            assert expected in run_commands

    def test_main_writes_benchmark_file(self, tmp_path):
        """The command line writes run commands followed by the process
        commands, after two `!` comment lines."""
        cmnd_path = tmp_path / 'svjl.cmnd'
        assert main(['--dsid', '802407', '-o', str(cmnd_path), '--no-set-lambda']) == 0
        written = cmnd_path.read_text().splitlines()
        assert written[0].startswith('! ') and written[1].startswith('! ')
        assert written[2:] == atlas_run_commands() + _transcribed_job_options(3000.0, 0.3)
