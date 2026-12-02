#!/usr/bin/env python3
"""
svjl_cmnd.py
============
Write the PYTHIA command file of the ATLAS leptonic semi-visible-jet signal
("SVJL s-channel", samples 802402-802407), for use with the generator's
`pythia_cmnd` key:

    python src/generate_events/svjl_cmnd.py --dsid 802404 -o svjl_802404.cmnd
    # then, in the generator cfg:   pythia_cmnd = svjl_802404.cmnd

or at any other point of the same model:

    python src/generate_events/svjl_cmnd.py --m-zprime 2000 --r-inv 0.4 \\
        --lambda-dark 5 -o point.cmnd

Why a separate model.  `svj_regression.cc` hard-codes a different one: fixed
dark coupling, a 2.5% Z' width, dark rho -> mu mu / b bbar / invisible only,
14 TeV and the default tune.  The ATLAS samples have a running dark coupling,
a narrow Z', a dark-photon-like dark-rho table (u, d, s, c, b, e, mu, tau),
the A14 tune and 13.6 TeV.  The hidden-valley commands written here are the
`genSeq.Pythia8.Commands` of the ATLAS job options, line by line
(/cvmfs/atlas.cern.ch/repo/sw/Generators/MCJobOptions/802xxx/8024xx/).

Not reproduced: EvtGen (PYTHIA decays the heavy flavour here), the LHAPDF copy
of the PDF set (PYTHIA's built-in copy of the same set is used), and ATLAS's
`ParticleDecays:tau0Max = 10` (decays are left to PYTHIA's defaults; anything
downstream decides what counts as stable).
"""

import argparse
import sys

# (Z' mass [GeV], invisible fraction r_inv) of the six ATLAS samples.
ATLAS_BENCHMARKS = {
    802402: (750.0, 0.3),
    802403: (750.0, 0.7),
    802404: (1500.0, 0.3),
    802405: (1500.0, 0.5),
    802406: (1500.0, 0.7),
    802407: (3000.0, 0.3),
}

# The ATLAS dark sector in units of the confinement scale Lambda (5 GeV there):
# dark quark 5.2, dark pion 8, dark rho 15.4919 = 5 * sqrt(9.6), pTminFSR 5.5.
DARK_QUARK_MASS_OVER_LAMBDA = 1.04
DARK_PION_MASS_OVER_LAMBDA = 1.6
DARK_RHO_MASS_OVER_LAMBDA = 9.6 ** 0.5
PT_MIN_FSR_OVER_LAMBDA = 1.1

# Dark-rho decays to Standard-Model fermion pairs, as fractions of its VISIBLE
# decays, in the order of the job options (PDG id of the fermion).  The job
# options print (1 - r_inv) times these to six digits at r_inv = 0.3, 0.5 and
# 0.7; the seven digits here are the ones that reproduce all three printed
# tables (tests/test_svjl_cmnd.py).  They are normalised to sum to exactly 1
# before use.
ATLAS_DARK_RHO_VISIBLE_FRACTIONS = {
    2: 0.2021497,     # u ubar
    1: 0.0490401,     # d dbar
    3: 0.2021497,     # s sbar   (the job options give s the up-type value
    4: 0.0490401,     # c cbar    and c the down-type one; kept as they are)
    5: 0.04729825,    # b bbar
    11: 0.1501074,    # e+ e-
    13: 0.1501074,    # mu+ mu-
    15: 0.1501074,    # tau+ tau-
}

# A decay to a fermion pair is open only above this dark-meson mass [GeV]:
# twice the lightest hadron carrying the quark (pi+, pi+, K+, D0, B+), or twice
# the lepton mass.  PYTHIA cannot hadronise a q qbar system below two hadrons.
PAIR_THRESHOLD_GEV = {
    1: 2 * 0.13957,
    2: 2 * 0.13957,
    3: 2 * 0.49368,
    4: 2 * 1.86484,
    5: 2 * 5.27934,
    11: 2 * 0.000511,
    13: 2 * 0.10566,
    15: 2 * 1.77686,
}

MUON_PDG_ID = 13
CHARM_PDG_ID = 4
LEPTON_PDG_IDS = (11, 13, 15)
# Quarks a dark pion can decay to, heaviest first (the top is out of reach;
# d stands for the lightest pair, u having the same threshold).
PION_DECAY_QUARKS_HEAVIEST_FIRST = (5, 4, 3, 1)
ATLAS_PROB_VECTOR = 0.75


def snowmass_dark_quark_mass(lambda_dark, m_dark_pion):
    """
    Dark quark mass for PYTHIA [GeV] as the Snowmass dark-showers report
    prescribes (arXiv:2203.09503, section 4.1, its Eq. 14): the constituent
    mass  lambda_dark + m_q,  with the current mass m_q fixed by the lattice
    fit  m_pi / Lambda = 5.5 * sqrt(m_q / Lambda),  i.e.

        m_q = m_dark_pion**2 / (30.25 * lambda_dark).

    lambda_dark : confinement scale [GeV], > 0
    m_dark_pion : dark pion mass [GeV], >= 0

    The ATLAS samples do not follow it: 5.2 GeV against 5.4231 GeV at
    Lambda = 5 GeV, m_pi = 8 GeV.
    """
    if lambda_dark <= 0.0 or m_dark_pion < 0.0:
        raise ValueError(
            f"lambda_dark = {lambda_dark} must be positive and "
            f"m_dark_pion = {m_dark_pion} non-negative")
    return lambda_dark + m_dark_pion ** 2 / (30.25 * lambda_dark)


def dark_pion_decay_quark(m_dark_pion, heaviest_open_pair=False):
    """
    PDG id of the quark q in the dark pion's visible decay, pi_D -> q qbar.

    m_dark_pion        : dark pion mass [GeV]
    heaviest_open_pair : False gives charm, as in every ATLAS sample (their
                         pion is at 8 GeV).  True gives the heaviest quark
                         whose pair is open, m_dark_pion >
                         PAIR_THRESHOLD_GEV[quark]: the helicity-suppressed
                         decay through a heavy mediator.  At 8 GeV that is
                         charm too; above 10.55868 GeV it is bottom.

    Raises ValueError if the chosen pair (False) or every pair (True) is
    closed.
    """
    if not heaviest_open_pair:
        if m_dark_pion <= PAIR_THRESHOLD_GEV[CHARM_PDG_ID]:
            raise ValueError(
                f"m_dark_pion = {m_dark_pion} GeV is at or below the c cbar "
                f"threshold {PAIR_THRESHOLD_GEV[CHARM_PDG_ID]} GeV: the dark "
                f"pion's only visible decay is closed")
        return CHARM_PDG_ID
    for quark in PION_DECAY_QUARKS_HEAVIEST_FIRST:
        if m_dark_pion > PAIR_THRESHOLD_GEV[quark]:
            return quark
    raise ValueError(
        f"m_dark_pion = {m_dark_pion} GeV is below every quark-pair "
        f"threshold: the dark pion has no visible decay")


def dark_rho_branching_ratios(r_inv, m_dark_rho, br_mumu=None, leptophobic=False):
    """
    Branching ratios of the dark rho.

    r_inv      : invisible branching ratio (to the stable dark pair 53 -53),
                 in [0, 1]
    m_dark_rho : dark rho mass [GeV]; a fermion pair is open only if
                 m_dark_rho > PAIR_THRESHOLD_GEV[fermion]
    br_mumu    : None keeps the ATLAS table.  Otherwise the branching ratio to
                 mu+ mu- (absolute, not a fraction of the visible decays), in
                 [0, 1 - r_inv]; the other open visible channels share the
                 rest in their ATLAS proportions.
    leptophobic: True closes e+ e-, mu+ mu- and tau+ tau-; the open quark
                 pairs share the whole visible fraction 1 - r_inv in their
                 ATLAS proportions.  Cannot be combined with br_mumu.

    Returns {'invisible': r_inv, pdg_id: branching ratio, ...} over the eight
    fermions of ATLAS_DARK_RHO_VISIBLE_FRACTIONS in that order, closed
    channels at exactly 0.  The values sum to 1: the visible ones always sum
    to 1 - r_inv, so closing a channel never changes the invisible fraction.

    Raises ValueError for arguments out of range, for a visible fraction with
    no open channel to carry it, and for a muon request on a closed channel.
    """
    if not 0.0 <= r_inv <= 1.0:
        raise ValueError(f"r_inv = {r_inv} is outside [0, 1]")
    if leptophobic and br_mumu is not None:
        raise ValueError(
            f"br_mumu = {br_mumu} cannot be requested from a leptophobic dark rho")
    visible_total = 1.0 - r_inv

    open_fractions = {
        pdg_id: (fraction if m_dark_rho > PAIR_THRESHOLD_GEV[pdg_id] else 0.0)
        for pdg_id, fraction in ATLAS_DARK_RHO_VISIBLE_FRACTIONS.items()
    }
    if leptophobic:
        for lepton in LEPTON_PDG_IDS:
            open_fractions[lepton] = 0.0

    if br_mumu is None:
        muon_br = None
        shared_total = visible_total
        shared_fractions = open_fractions
    else:
        if not 0.0 <= br_mumu <= visible_total:
            raise ValueError(
                f"br_mumu = {br_mumu} is outside [0, 1 - r_inv = {visible_total}]")
        if br_mumu > 0.0 and open_fractions[MUON_PDG_ID] == 0.0:
            raise ValueError(
                f"br_mumu = {br_mumu} requested but mu+ mu- is closed at "
                f"m_dark_rho = {m_dark_rho} GeV")
        muon_br = br_mumu
        shared_total = visible_total - br_mumu
        shared_fractions = dict(open_fractions)
        shared_fractions[MUON_PDG_ID] = 0.0

    shared_norm = sum(shared_fractions.values())
    if shared_total > 0.0 and shared_norm == 0.0:
        raise ValueError(
            f"no open visible dark-rho channel at m_dark_rho = {m_dark_rho} GeV "
            f"to carry a branching ratio of {shared_total}")

    branching_ratios = {'invisible': r_inv}
    for pdg_id, fraction in shared_fractions.items():
        branching_ratios[pdg_id] = (shared_total * fraction / shared_norm
                                    if shared_norm > 0.0 else 0.0)
    if muon_br is not None:
        branching_ratios[MUON_PDG_ID] = muon_br
    return branching_ratios


def _decay_table_commands(pdg_id, channels):
    """
    PYTHIA decay-table lines for particle `pdg_id`.

    channels : list of (branching ratio, meMode, 'daughter1 daughter2').
               Channels with branching ratio 0 are left out.  The first line
               written is `oneChannel`, which discards PYTHIA's default table.
    """
    commands = []
    for branching_ratio, me_mode, daughters in channels:
        if branching_ratio == 0.0:
            continue
        keyword = 'oneChannel' if not commands else 'addChannel'
        commands.append(
            f"{pdg_id}:{keyword} = 1 {branching_ratio:g} {me_mode} {daughters}")
    return commands


def svjl_process_commands(m_zprime, r_inv, lambda_dark=5.0,
                          m_dark_quark=None, m_dark_pion=None, m_dark_rho=None,
                          pt_min_fsr=None, br_mumu=None, set_lambda=True,
                          leptophobic=False, pion_to_heaviest_open_pair=False,
                          prob_vector=ATLAS_PROB_VECTOR):
    """
    The hidden-valley commands of the ATLAS leptonic SVJ model, in the order
    of the ATLAS job options.

    m_zprime     : Z' pole mass [GeV]; produced within +-1 GeV of it
    r_inv        : invisible branching ratio of the dark pion and dark rho
    lambda_dark  : confinement scale Lambda of the running dark coupling [GeV]
    m_dark_quark : dark quark mass [GeV];  default 1.04 * lambda_dark
    m_dark_pion  : dark pion mass [GeV];   default 1.6 * lambda_dark
    m_dark_rho   : dark rho mass [GeV];    default sqrt(9.6) * lambda_dark
    pt_min_fsr   : dark-shower cutoff [GeV]; default 1.1 * lambda_dark, the
                   smallest value PYTHIA accepts
    br_mumu      : see dark_rho_branching_ratios
    leptophobic  : dark rho -> quark pairs only, see dark_rho_branching_ratios
    pion_to_heaviest_open_pair :
                   dark pion -> the heaviest open quark pair in place of
                   c cbar, see dark_pion_decay_quark
    prob_vector  : `HiddenValley:probVector`, the fraction of dark mesons
                   produced as vectors, in [0, 1]; 0.75 in the ATLAS samples
    set_lambda   : write `HiddenValley:setLambda = on`.  The job options have
                   that line commented out.  The flag exists from PYTHIA 8.309
                   on (checked in the 8.306-8.317 documentation): up to 8.308
                   `HiddenValley:Lambda` is always used, from 8.309 it is
                   IGNORED unless the flag is on, and Lambda is then derived
                   from the default alphaFSR = 0.1.  True makes Lambda take
                   effect on any version from 8.309; False reproduces the job
                   options literally (and fails before 8.309, where the flag
                   is unknown, if set to True).

    With the defaults and (m_zprime, r_inv) of ATLAS_BENCHMARKS, and
    set_lambda=False, the result equals the job options' command list.

    Raises ValueError if the dark pion's visible decay is closed while
    r_inv < 1 (dark_pion_decay_quark), if prob_vector is outside [0, 1], or
    on the conditions of dark_rho_branching_ratios.
    """
    if m_dark_quark is None:
        m_dark_quark = DARK_QUARK_MASS_OVER_LAMBDA * lambda_dark
    if m_dark_pion is None:
        m_dark_pion = DARK_PION_MASS_OVER_LAMBDA * lambda_dark
    if m_dark_rho is None:
        m_dark_rho = DARK_RHO_MASS_OVER_LAMBDA * lambda_dark
    if pt_min_fsr is None:
        pt_min_fsr = PT_MIN_FSR_OVER_LAMBDA * lambda_dark

    if not 0.0 <= prob_vector <= 1.0:
        raise ValueError(f"prob_vector = {prob_vector} is outside [0, 1]")
    rho_branching_ratios = dark_rho_branching_ratios(
        r_inv, m_dark_rho, br_mumu, leptophobic=leptophobic)
    # At r_inv = 1 the pion's visible channel is not written, so it need not be open.
    pion_decay_quark = (dark_pion_decay_quark(m_dark_pion, pion_to_heaviest_open_pair)
                        if r_inv < 1.0 else CHARM_PDG_ID)

    commands = [
        "HiddenValley:ffbar2Zv = on",
        f"4900023:m0 = {m_zprime:g}",
        f"4900023:mMin = {m_zprime - 1.0:g}",
        f"4900023:mMax = {m_zprime + 1.0:g}",
        "4900023:mWidth = 0.01",
        "4900023:doForceWidth = on",
        "4900023:oneChannel = 1 0.982 102 4900101 -4900101",
    ]
    commands += [f"4900023:addChannel = 1 0.003 102 {quark} -{quark}"
                 for quark in range(1, 7)]
    commands += [
        "4900023:onMode = off",
        "4900023:onIfAny = 4900101",
        "HiddenValley:Ngauge = 3",
        "HiddenValley:nFlav = 2",
        "HiddenValley:spinFv = 0",
        "HiddenValley:FSR = on",
        "HiddenValley:fragment = on",
        "HiddenValley:alphaOrder = 1",
    ]
    if set_lambda:
        commands.append("HiddenValley:setLambda = on")
    commands += [
        f"HiddenValley:Lambda = {lambda_dark:g}",
        f"HiddenValley:pTminFSR = {pt_min_fsr:g}",
        f"HiddenValley:probVector = {prob_vector:g}",
        f"4900101:m0 = {m_dark_quark:g}",
        f"4900111:m0 = {m_dark_pion:g}",
        f"4900211:m0 = {m_dark_pion:g}",
        "51:m0 = 0.0",
        "51:isResonance = false",
        f"4900113:m0 = {m_dark_rho:g}",
        f"4900213:m0 = {m_dark_rho:g}",
        "53:m0 = 0.0",
        "53:isResonance = false",
    ]
    # Heavy mediator-like states, pushed out of reach as in the job options.
    commands += [f"{heavy_state}:m0 = 50000"
                 for heavy_state in (list(range(4900001, 4900007))
                                     + list(range(4900011, 4900017)))]

    for dark_pion in (4900111, 4900211):
        commands += _decay_table_commands(dark_pion, [
            (r_inv, 0, "51 -51"),
            (1.0 - r_inv, 91, f"{pion_decay_quark} -{pion_decay_quark}"),
        ])
    for dark_rho in (4900113, 4900213):
        commands += _decay_table_commands(
            dark_rho,
            [(rho_branching_ratios['invisible'], 0, "53 -53")]
            + [(rho_branching_ratios[pdg_id], 91, f"{pdg_id} -{pdg_id}")
               for pdg_id in ATLAS_DARK_RHO_VISIBLE_FRACTIONS])
    return commands


def atlas_run_commands(ecm_gev=13600.0):
    """
    Beam, tune and printing commands: proton-proton at `ecm_gev` [GeV] with
    the A14 NNPDF2.3LO tune as ATLAS configures it
    (Pythia8_i/Pythia8_A14_NNPDF23LO_Common.py), except that the PDF is
    PYTHIA's built-in NNPDF2.3 QCD+QED LO alpha_s = 0.130 (`PDF:pSet = 13`)
    in place of the LHAPDF copy of the same set.
    """
    return [
        f"Beams:eCM = {ecm_gev:g}",
        "Beams:idA = 2212",
        "Beams:idB = 2212",
        "Tune:ee = 7",
        "Tune:pp = 14",
        "SpaceShower:rapidityOrder = on",
        "SigmaProcess:alphaSvalue = 0.140",
        "SpaceShower:pT0Ref = 1.56",
        "SpaceShower:pTmaxFudge = 0.91",
        "SpaceShower:pTdampFudge = 1.05",
        "SpaceShower:alphaSvalue = 0.127",
        "TimeShower:alphaSvalue = 0.127",
        "BeamRemnants:primordialKThard = 1.88",
        "MultipartonInteractions:pT0Ref = 2.09",
        "MultipartonInteractions:alphaSvalue = 0.126",
        "PDF:pSet = 13",
        "ColourReconnection:range = 1.71",
        "SpaceShower:rapidityOrderMPI = on",
        "Print:quiet = on",
        "Next:numberCount = 0",
    ]


def write_cmnd(path, process_commands, run_commands, title):
    """Write a PYTHIA command file: a `!` comment line, then one command per line."""
    with open(path, 'w') as cmnd_file:
        cmnd_file.write(f"! {title}\n")
        cmnd_file.write("! written by src/generate_events/svjl_cmnd.py\n")
        for command in list(run_commands) + list(process_commands):
            cmnd_file.write(command + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dsid', type=int, choices=sorted(ATLAS_BENCHMARKS),
                        help="ATLAS sample: sets --m-zprime and --r-inv")
    parser.add_argument('--m-zprime', type=float, help="Z' mass [GeV]")
    parser.add_argument('--r-inv', type=float, help="invisible branching ratio")
    parser.add_argument('--lambda-dark', type=float, default=5.0,
                        help="confinement scale [GeV] (default 5)")
    parser.add_argument('--m-dark-quark', type=float, default=None)
    parser.add_argument('--m-dark-pion', type=float, default=None)
    parser.add_argument('--m-dark-rho', type=float, default=None)
    parser.add_argument('--pt-min-fsr', type=float, default=None)
    parser.add_argument('--br-mumu', type=float, default=None,
                        help="dark rho -> mu mu branching ratio (default: ATLAS table)")
    parser.add_argument('--leptophobic', action='store_true',
                        help="dark rho -> quark pairs only")
    parser.add_argument('--pion-to-heaviest-open-pair', action='store_true',
                        help="dark pion -> heaviest open quark pair, not c cbar")
    parser.add_argument('--snowmass-dark-quark-mass', action='store_true',
                        help="dark quark mass from the Snowmass prescription, "
                             "Lambda + m_pi^2 / (30.25 Lambda)")
    parser.add_argument('--prob-vector', type=float, default=ATLAS_PROB_VECTOR,
                        help="HiddenValley:probVector (default 0.75)")
    parser.add_argument('--ecm', type=float, default=13600.0,
                        help="centre-of-mass energy [GeV] (default 13600)")
    parser.add_argument('--no-set-lambda', action='store_true',
                        help="leave HiddenValley:setLambda off, as the job "
                             "options literally do")
    parser.add_argument('-o', '--output', required=True)
    args = parser.parse_args(argv)

    if args.dsid is not None:
        if args.m_zprime is not None or args.r_inv is not None:
            parser.error("--dsid already sets --m-zprime and --r-inv")
        m_zprime, r_inv = ATLAS_BENCHMARKS[args.dsid]
        title = f"ATLAS SVJL s-channel, sample {args.dsid}"
    else:
        if args.m_zprime is None or args.r_inv is None:
            parser.error("give --dsid, or both --m-zprime and --r-inv")
        m_zprime, r_inv = args.m_zprime, args.r_inv
        title = f"ATLAS SVJL s-channel model, m_Z' = {m_zprime:g} GeV, r_inv = {r_inv:g}"

    m_dark_quark = args.m_dark_quark
    if args.snowmass_dark_quark_mass:
        if m_dark_quark is not None:
            parser.error("--snowmass-dark-quark-mass already sets --m-dark-quark")
        m_dark_pion = (args.m_dark_pion if args.m_dark_pion is not None
                       else DARK_PION_MASS_OVER_LAMBDA * args.lambda_dark)
        m_dark_quark = snowmass_dark_quark_mass(args.lambda_dark, m_dark_pion)

    process_commands = svjl_process_commands(
        m_zprime, r_inv, lambda_dark=args.lambda_dark,
        m_dark_quark=m_dark_quark, m_dark_pion=args.m_dark_pion,
        m_dark_rho=args.m_dark_rho, pt_min_fsr=args.pt_min_fsr,
        br_mumu=args.br_mumu, set_lambda=not args.no_set_lambda,
        leptophobic=args.leptophobic,
        pion_to_heaviest_open_pair=args.pion_to_heaviest_open_pair,
        prob_vector=args.prob_vector)
    write_cmnd(args.output, process_commands, atlas_run_commands(args.ecm), title)
    return 0


if __name__ == '__main__':
    sys.exit(main())
