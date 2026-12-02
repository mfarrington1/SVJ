# Constituent dump

The generator normally reduces every event to its observables and discards the
particles. With `dump_prefix` set in the cfg it also writes the jets a detector
would reconstruct, with their constituents and the muons, for tools that need
particles. The TSV is the same with or without the dump (checked byte for
byte).

```
dump_prefix    = simulated/dump/point0     # files are <dump_prefix>_<array>.npy
dump_d0_max_mm = 5.0                       # default
```

Measured at the ATLAS sample 802404 ([atlas-svjl.md](atlas-svjl.md)), one
thread: 10% more CPU time, 2 kB per generated event, 77% of events dumped.

## What is written

| step | rule |
|---|---|
| stable particles | PYTHIA's decays, except that a decay giving a charged particle with $\lvert d_0\rvert > 5$ mm is undone and the decaying particle is written as stable; applied repeatedly up a decay chain |
| invisible | neutrinos and the dark particles 51, 53 are dropped |
| muons | $p_T \ge 7$ GeV: taken out of the jets; those with $\lvert\eta\rvert < 2.5$ are listed. Softer muons are ordinary constituents |
| jets | anti-$k_T$, $R = 1.0$, on everything left; Soft-Drop with $\beta = 1$, $z_\mathrm{cut} = 0.1$; groomed $p_T > 100$ GeV, $\lvert\eta\rvert < 2.5$ |
| events | at least two such jets, and a row in the TSV |
| constituents | of the groomed jet, with $p_T > 0.5$ GeV and $\lvert\eta\rvert < 2.5$ |

$d_0$ is the transverse impact parameter of a straight line from the production
vertex, $d_0 = (y_v p_x - x_v p_y)/p_T$ (ATLAS sign), and 0 for neutral
particles. The 5 mm limit is that of standard ATLAS track reconstruction; a
decay beyond it leaves no track to measure $d_0$ from.

Soft-Drop is written out in `svj_constituent_dump.h` so that the build needs
no fjcontrib; it agrees with fjcontrib's `SoftDrop` exactly on 856 test jets,
350 of which lose constituents.

## Reading it

```python
import sys; sys.path.insert(0, 'src/generate_events')
from constituent_dump import read_constituent_dump
dump = read_constituent_dump('simulated/dump/point0')
```

`read_constituent_dump` documents every array. `event_tsv_row` joins a dumped
event to its row of observables; `n_generated` and `n_dumped` give the
acceptance of the selection above. A dump whose files disagree (a job killed
while writing) raises instead of loading.

The generator also writes `<dump_prefix>_cross_section.npy`: the cross section
of the generated process and its statistical error in pb, as PYTHIA estimates
them at the end of the run (`Info::sigmaGen`, `Info::sigmaErr`), combined over
threads with weights equal to their generated events. The reader returns them
as `cross_section_pb` and `cross_section_error_pb` (`None` for a dump written
before this file existed). The value includes the fraction of open resonance
decay channels, so one unweighted event stands for
`cross_section_pb / n_generated`.

## Tests

`make svj_constituent_dump_test` builds a driver that runs the same header on
hand-built events (FastJet only, no PYTHIA); `tests/test_constituent_dump.py`
uses it and is skipped when the driver is not built.
