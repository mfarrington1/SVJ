# The ATLAS leptonic SVJ model

`svj_regression.cc` hard-codes one hidden-valley model. The ATLAS leptonic
semi-visible-jet samples (802402 to 802407) use another, and
`src/generate_events/svjl_cmnd.py` writes its PYTHIA command file so that the
unchanged generator can run it through the `pythia_cmnd` key
(see [backgrounds.md](backgrounds.md) for that key).

```bash
python src/generate_events/svjl_cmnd.py --dsid 802404 -o svjl_802404.cmnd
# in the generator cfg:
#   pythia_cmnd = svjl_802404.cmnd
```

Any other point of the same model: `--m-zprime`, `--r-inv`, `--lambda-dark`
(the dark masses scale with it unless given), `--br-mumu`.

Variations of the model, all off by default so that the six ATLAS samples are
reproduced unchanged:

| Option | Effect |
|---|---|
| `--leptophobic` | dark $\rho \to$ quark pairs only; the open quark channels share $1 - r_\mathrm{inv}$ in their ATLAS proportions |
| `--pion-to-heaviest-open-pair` | dark $\pi \to$ the heaviest open quark pair ($b\bar b$ above 10.56 GeV) in place of $c\bar c$ |
| `--snowmass-dark-quark-mass` | dark quark mass $\Lambda + m_\pi^2 / (30.25\,\Lambda)$ (arXiv:2203.09503, Eq. 14): 5.42 GeV where ATLAS has 5.2 |
| `--prob-vector` | `HiddenValley:probVector` (ATLAS: 0.75) |

| | `svj_regression.cc` | ATLAS model |
|---|---|---|
| dark coupling | fixed, `alphaD` | one-loop running, $\Lambda = 5$ GeV |
| $Z'$ width | 2.5% of the mass | 0.01 GeV, mass window $\pm 1$ GeV |
| dark $\rho$ decays | $\mu\mu$, $b\bar b$, invisible | $u, d, s, c, b, e, \mu, \tau$ pairs, invisible |
| beams, tune | 14 TeV, default | 13.6 TeV, A14 NNPDF2.3LO |

The hidden-valley commands equal the ATLAS job options line by line; the tests
compare them with a transcription and, where `/cvmfs` is mounted, with the
job-option files.

**`HiddenValley:setLambda`.** The job options set `HiddenValley:Lambda = 5` but
have `setLambda = on` commented out. That flag exists from PYTHIA 8.309 on: up
to 8.308 `Lambda` is always used, from 8.309 it is ignored unless the flag is
on. The script writes the flag by default, so $\Lambda$ takes effect;
`--no-set-lambda` reproduces the job options literally. Which of the two the
ATLAS production corresponds to depends on the PYTHIA version it ran with. In
300 events at sample 802404 the two differ visibly (median constituent count
69 with the flag, 60 without).

**Thresholds.** A dark-$\rho$ channel is closed below twice the lightest hadron
carrying the quark (or twice the lepton mass), and the remaining visible
channels share $1 - r_\mathrm{inv}$, so the invisible fraction never changes.
The visible fractions themselves are the ATLAS ones at every mass.
