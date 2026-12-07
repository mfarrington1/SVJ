#!/usr/bin/env python3
"""
sm_background_cmnd.py
=====================
Write the PYTHIA command file of one Standard-Model background sample, for use
with the generator's `pythia_cmnd` key:

    python src/generate_events/sm_background_cmnd.py --process qcd \\
        --pt-hat-min 200 --pt-hat-max 400 -o qcd_pt200_400.cmnd

Processes (leading-order matrix elements, as in background/cmnd/):

    qcd         HardQCD:all
    ttbar       Top:gg2ttbar, Top:qqbar2ttbar
    single_top  Top:qq2tq(t:W), Top:ffbar2tqbar(s:W)   (no tW in PYTHIA)
    w_jets      WeakBosonAndParton:qqbar2Wg, qg2Wq
    z_jets      WeakBosonAndParton:qqbar2gmZg, qg2gmZq  (gamma*/Z, PYTHIA's
                default mass range, from 10 GeV)
    diboson     WeakDoubleBoson:ffbar2WW, ffbar2ZW, ffbar2gmZgmZ

Differences from background/cmnd/: 13.6 TeV and the A14 tune of the ATLAS
samples (svjl_cmnd.atlas_run_commands) in place of 14 TeV and the default
tune, and the W and Z decay modes below in place of leptons and neutrinos
only.

Every W, including those from top decays, decays to quarks, mu nu or tau nu;
every Z to quarks, mu mu or neutrinos.  PYTHIA reduces the cross section it
reports by the fraction of open channels, so the cross section written with
the constituent dump is that of the sample as generated.
"""

import argparse
import sys

from svjl_cmnd import atlas_run_commands, write_cmnd

PROCESS_SWITCHES = {
    'qcd': ("HardQCD:all",),
    'ttbar': ("Top:gg2ttbar", "Top:qqbar2ttbar"),
    'single_top': ("Top:qq2tq(t:W)", "Top:ffbar2tqbar(s:W)"),
    'w_jets': ("WeakBosonAndParton:qqbar2Wg", "WeakBosonAndParton:qg2Wq"),
    'z_jets': ("WeakBosonAndParton:qqbar2gmZg", "WeakBosonAndParton:qg2gmZq"),
    'diboson': ("WeakDoubleBoson:ffbar2WW", "WeakDoubleBoson:ffbar2ZW",
                "WeakDoubleBoson:ffbar2gmZgmZ"),
}

# A decay channel is open if any of its daughters has one of these PDG ids
# (sign ignored).  W: quark pairs, mu nu, tau nu; e nu is closed.
# Z: quark pairs, mu mu, the three neutrino pairs; e e and tau tau are closed.
W_OPEN_DAUGHTERS = (1, 2, 3, 4, 5, 13, 15)
Z_OPEN_DAUGHTERS = (1, 2, 3, 4, 5, 12, 13, 14, 16)


def background_process_commands(process, pt_hat_min_gev, pt_hat_max_gev=None):
    """
    Process, phase-space and decay commands of one background sample.

    process        : key of PROCESS_SWITCHES
    pt_hat_min_gev : lower edge of the hard-scattering pT slice [GeV], >= 0
    pt_hat_max_gev : upper edge [GeV]; None leaves the slice open (PYTHIA's -1)

    Returns the list of command strings: the process switches, the two pT-hat
    limits, then the W and Z decay restrictions (written for every process, so
    that a W or Z from a top decay or the shower is treated alike).

    Raises ValueError for an unknown process, a negative lower edge, or an
    upper edge not above the lower one.
    """
    if process not in PROCESS_SWITCHES:
        raise ValueError(
            f"unknown process {process!r}; choose from {sorted(PROCESS_SWITCHES)}")
    if pt_hat_min_gev < 0.0:
        raise ValueError(f"pt_hat_min_gev = {pt_hat_min_gev} is negative")
    if pt_hat_max_gev is not None and pt_hat_max_gev <= pt_hat_min_gev:
        raise ValueError(
            f"pt_hat_max_gev = {pt_hat_max_gev} is not above "
            f"pt_hat_min_gev = {pt_hat_min_gev}")

    commands = [f"{switch} = on" for switch in PROCESS_SWITCHES[process]]
    commands += [
        f"PhaseSpace:pTHatMin = {pt_hat_min_gev:g}",
        f"PhaseSpace:pTHatMax = {-1 if pt_hat_max_gev is None else pt_hat_max_gev:g}",
        "24:onMode = off",
        "24:onIfAny = " + " ".join(str(pdg_id) for pdg_id in W_OPEN_DAUGHTERS),
        "23:onMode = off",
        "23:onIfAny = " + " ".join(str(pdg_id) for pdg_id in Z_OPEN_DAUGHTERS),
    ]
    return commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--process', required=True, choices=sorted(PROCESS_SWITCHES))
    parser.add_argument('--pt-hat-min', type=float, required=True,
                        help="lower edge of the pT-hat slice [GeV]")
    parser.add_argument('--pt-hat-max', type=float, default=None,
                        help="upper edge [GeV] (default: open)")
    parser.add_argument('--ecm', type=float, default=13600.0,
                        help="centre-of-mass energy [GeV] (default 13600)")
    parser.add_argument('-o', '--output', required=True)
    args = parser.parse_args(argv)

    process_commands = background_process_commands(
        args.process, args.pt_hat_min, args.pt_hat_max)
    upper_edge = "open" if args.pt_hat_max is None else f"{args.pt_hat_max:g}"
    title = (f"Standard-Model background {args.process}, "
             f"pT-hat {args.pt_hat_min:g} to {upper_edge} GeV")
    write_cmnd(args.output, process_commands, atlas_run_commands(args.ecm), title)
    return 0


if __name__ == '__main__':
    sys.exit(main())
