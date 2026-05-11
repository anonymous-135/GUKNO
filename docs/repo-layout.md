# Repository Layout Plan

This repository should separate source code from run-generated artifacts.

## Target layout

```
.
├── src/gukno/                      # package code
├── baselines/                      # reference baselines used for comparison
├── configs/                        # model and problem configs
├── examples/                       # train/eval entrypoints only
│   ├── ce/
│   ├── kdv/
│   ├── nls/
│   ├── sw/
│   └── zk/
├── outputs/                        # all generated files (ignored)
│   ├── checkpoints/
│   ├── models/
│   ├── wandb/
│   ├── plots/
│   └── tables/
├── data/                           # local datasets (ignored)
├── tmp_scripts/                    # temporary local scripts (ignored)
└── tests/                          # temporary local test scripts (ignored)
```

## Practical mapping from current folders

- src/gukno/networks/fno_stepper.py -> baselines/fno_stepper.py
- src/gukno/networks/eno.py -> baselines/eno.py
- src/gukno/networks/hnko.py -> baselines/hnko.py
- src/gukno/loss_fns/loss_fns_fno_stepper.py -> baselines/loss_fns_fno_stepper.py
- src/gukno/loss_fns/loss_fns_eno.py -> baselines/loss_fns_eno.py
- src/gukno/loss_fns/loss_fns_hnko.py -> baselines/loss_fns_hnko.py
- checkpoints -> outputs/checkpoints
- models -> outputs/models
- wandb -> outputs/wandb
- tmp_plots -> outputs/plots
- examples/tables -> outputs/tables
- examples/*/results/predictions -> outputs/predictions/<problem>

## Rules

- Only source code and configuration should be tracked.
- Generated plots, tables, checkpoints, and experiment logs should not be tracked.
- Temporary scripts and temporary test scripts remain local and ignored.
