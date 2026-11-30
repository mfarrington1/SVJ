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

from svjl_cmnd import (ATLAS_BENCHMARKS, dark_rho_branching_ratios,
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
