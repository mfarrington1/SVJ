# Running on Harvard FASRC (EL8)

The truth-level generator builds on the FASRC cluster with no local PYTHIA or
FastJet build: both come from an LCG view on CVMFS. This page covers only what
differs from [setup.md](setup.md) and [lxplus.md](lxplus.md).

> **Status.** Verified on a FASRC login node (Rocky 8, glibc 2.28):
> `make svj_regression` against LCG_107 (PYTHIA 8.313, FastJet 3.4.3, gcc 11.3)
> and a 2000-event single-thread run. Not covered here: the Delphes targets
> and batch submission.

## Why LCG_107

`setup_env.sh` sources `LCG_110/x86_64-el9-gcc13-opt`, which needs glibc 2.34
and does not run on EL8. `LCG_107/x86_64-el8-gcc11-opt` is the newest view
built for EL8 that carries PYTHIA 8, FastJet, fjcontrib and Delphes.

PYTHIA there is 8.313, not the 8.317 of [setup.md](setup.md). Every setting
`svj_regression.cc` uses exists in 8.313.

## Build

`setup_env.sh` takes the view from `LCG_VIEW`, so the lxplus setup works
unchanged once that variable points at the EL8 view:

```bash
export LCG_VIEW=/cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el8-gcc11-opt
source setup_env.sh
make svj_regression
```

`setup_env.sh` then sets `PYTHIA_DIR` and `FASTJET_DIR` to the view (a view is
a merged install prefix: it holds both `lib/libpythia8.so` and
`bin/fastjet-config`) and bakes the view's `libstdc++` directory into the
binary's rpath.

## Run

The same two lines are needed at run time, in every new shell and every batch
job, because PYTHIA finds its settings database through `PYTHIA8DATA`, which
the view sets. Without them the generator stops with
`settings file .../xmldoc/Index.xml not found`.

```bash
export LCG_VIEW=/cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el8-gcc11-opt
source setup_env.sh
src/generate_events/svj_regression my_point.cfg
```

The view also supplies a Python with numpy and scipy, which is enough for
`scan_svj.py`.

## Threads and batch jobs

`nWorkers` in the cfg is the number of generator threads, and the shipped
`svj_regression.cfg` sets 16. In a Slurm job, set `nWorkers` to the number of
cores requested (`--cpus-per-task`); a one-core job with 16 threads runs 16
threads on one core.

Measured on one thread (Xeon, login node), default physics point at
`mZ = 1500`: 125 events/s, peak memory 24 MB.
