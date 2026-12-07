"""
tests/test_sm_background_cmnd.py
================================
Tests for src/generate_events/sm_background_cmnd.py, the PYTHIA command file
of a Standard-Model background sample.

Anchors come from outside the code: the process switches of the command files
shipped in background/cmnd/, and the open decay daughters written out
literally.  No PYTHIA binary is required; that the decay restriction does what
it says is checked by the cross-section ratio quoted in docs/backgrounds.md.
"""

import re
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / 'src' / 'generate_events'))

from sm_background_cmnd import PROCESS_SWITCHES, background_process_commands, main
from svjl_cmnd import atlas_run_commands

# Process -> a shipped command file of the same process.  The diboson file
# uses WeakDoubleBoson:all and is anchored separately below.
_SHIPPED_CMND = {
    'qcd': 'qcd_pt200_400.cmnd',
    'ttbar': 'ttbar.cmnd',
    'single_top': 'singletop.cmnd',
    'w_jets': 'wlnu_pt200_400.cmnd',
    'z_jets': 'znunu_pt200_400.cmnd',
}
_DECAY_COMMANDS = [
    "24:onMode = off",
    "24:onIfAny = 1 2 3 4 5 13 15",
    "23:onMode = off",
    "23:onIfAny = 1 2 3 4 5 12 13 14 16",
]


def _switched_on(commands):
    """The settings a list of command lines turns on."""
    return {match.group(1) for command in commands
            if (match := re.fullmatch(r"(\S+)\s*=\s*on", command.strip()))}


class TestProcessSwitches:

    @pytest.mark.parametrize('process', sorted(_SHIPPED_CMND))
    def test_anchor_switches_equal_the_shipped_command_file(self, process):
        """Anchor: the settings switched on are exactly those of the tool's
        own command file for the process (background/cmnd/).  Catches a
        mistyped or missing sub-process, e.g. W+jets with qqbar2Wg only."""
        shipped_lines = (_REPO / 'background' / 'cmnd' / _SHIPPED_CMND[process]).read_text().splitlines()
        assert _switched_on(background_process_commands(process, 200.0, 400.0)) == _switched_on(shipped_lines)

    def test_anchor_diboson_is_the_three_weak_double_boson_processes(self):
        """Anchor: PYTHIA's WeakDoubleBoson group has three processes,
        ffbar2gmZgmZ, ffbar2ZW and ffbar2WW (manual, "Electroweak processes"),
        which is what the shipped file's WeakDoubleBoson:all switches on.
        Catches a diboson sample without ZZ."""
        assert _switched_on(background_process_commands('diboson', 100.0)) == {
            "WeakDoubleBoson:ffbar2gmZgmZ", "WeakDoubleBoson:ffbar2ZW", "WeakDoubleBoson:ffbar2WW"}


class TestCommandList:

    @pytest.mark.parametrize('process', sorted(PROCESS_SWITCHES))
    def test_property_order_switches_then_slice_then_decays(self, process):
        """Property, for every process: the commands are the process switches,
        then the two pT-hat limits, then the W and Z decay restrictions with
        `onMode = off` before `onIfAny` (PYTHIA applies them in file order; the
        reverse order would close every channel).  The decay lines are the
        literal anchor: W to quarks, mu nu, tau nu (no 11), Z to quarks, mu mu
        and the three neutrinos (no 11, no 15).  Catches electrons left open
        in the W list."""
        commands = background_process_commands(process, 200.0, 400.0)
        n_switches = len(commands) - 6
        assert n_switches >= 1
        assert all(command.endswith(" = on") for command in commands[:n_switches])
        assert commands[n_switches:n_switches + 2] == [
            "PhaseSpace:pTHatMin = 200", "PhaseSpace:pTHatMax = 400"]
        assert commands[n_switches + 2:] == _DECAY_COMMANDS

    def test_edge_open_slice_writes_minus_one(self):
        """Edge: no upper edge is PYTHIA's `pTHatMax = -1` (no limit), not a
        missing line (which would keep a limit set earlier in the file)."""
        commands = background_process_commands('qcd', 1500.0)
        assert "PhaseSpace:pTHatMin = 1500" in commands
        assert "PhaseSpace:pTHatMax = -1" in commands

    def test_edge_lower_edge_zero_is_allowed(self):
        """Edge: a lower edge of exactly 0 (the inclusive top samples) is
        accepted; catches `<=` in the sign check."""
        assert "PhaseSpace:pTHatMin = 0" in background_process_commands('ttbar', 0.0, 150.0)

    def test_edge_negative_lower_edge_raises(self):
        """Edge: a negative lower edge raises."""
        with pytest.raises(ValueError, match='negative'):
            background_process_commands('qcd', -1.0, 100.0)

    def test_edge_upper_edge_equal_to_lower_raises(self):
        """Edge: an empty slice (upper edge equal to the lower one) raises;
        catches `<` in the comparison."""
        with pytest.raises(ValueError, match='not above'):
            background_process_commands('qcd', 200.0, 200.0)

    def test_edge_unknown_process_raises(self):
        """Edge: a process that is not in the table raises (tW is not a
        PYTHIA process)."""
        with pytest.raises(ValueError, match='unknown process'):
            background_process_commands('tw', 0.0)


class TestWrittenFile:

    def test_property_file_is_the_a14_run_commands_then_the_process(self, tmp_path):
        """Property: the written file holds, after its comment lines, the A14
        run commands at the requested energy followed by the process
        commands, nothing else.  Anchor: its first command is literally
        `Beams:eCM = 13600` by default.  Catches the 14 TeV of the shipped
        background files carried over."""
        cmnd_path = tmp_path / 'ttbar.cmnd'
        assert main(['--process', 'ttbar', '--pt-hat-min', '300', '--pt-hat-max', '600',
                     '-o', str(cmnd_path)]) == 0
        written = [line for line in cmnd_path.read_text().splitlines() if not line.startswith('!')]
        assert written[0] == "Beams:eCM = 13600"
        assert written == atlas_run_commands(13600.0) + background_process_commands('ttbar', 300.0, 600.0)

    def test_property_energy_option_reaches_the_file(self, tmp_path):
        """Property: `--ecm 14000` writes `Beams:eCM = 14000` (the tool's own
        background energy), with the open slice below it."""
        cmnd_path = tmp_path / 'qcd.cmnd'
        main(['--process', 'qcd', '--pt-hat-min', '800', '--ecm', '14000', '-o', str(cmnd_path)])
        written = cmnd_path.read_text().splitlines()
        assert "Beams:eCM = 14000" in written
        assert "PhaseSpace:pTHatMax = -1" in written
