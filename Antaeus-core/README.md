# Antaeus

Core implementation for *Experiment-trained protein ensembles surpass and repair their force field*.

Antaeus models protein conformational ensembles across solution conditions. This package contains the model, data partition checks, six-stage training pipeline, inference routines and force-field refinement code. Training data and model checkpoints are supplied separately by the user.

## Installation

Use Python 3.9–3.12. Run the commands from the directory containing this README.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m antaeus --help
```

The examples use local paths relative to this directory. Replace the input paths with your own and use a new output path for each run. Keep training checkpoints outside the source directory.

## Data and partitions

Training takes a JSON manifest with a `profile` and a `records` array. Use `"profile": "paper"` for the full architecture and training schedule. Each training record identifies the system, stage, data source, solution conditions and input file. File paths are relative to the manifest. The loader verifies SHA-256 digests before sampling.

Use `validate` to check the manifest and report system, family and stage counts before training.

```sh
python -m antaeus validate ../data/manifest.json
```

The loader reads precomputed homology assignments from the manifest. Sequence identities are fractions between 0 and 1.

| Partition | Rule |
| --- | --- |
| IH | Hold out entire CATH superfamilies and Pfam clans. Maximum sequence identity to training must be below 30%. |
| TP and TP-H | Use the frozen homology decision. Keep candidates that fail the filter in TP-H and exclude them from the primary evaluation. |
| XL | Require independent replicates from distinct laboratories, instruments or beamlines. |
| Public benchmarks | Maximum identity must be at most 30%. For the nine mutation parents, also require identity below 30% at a minimum of 80% domain coverage. |
| Thermodynamic supervision | Keep families intact. Split PKAD families 60/40 and calorimetry and denaturant m-value families 50/50. |

A system ID or sequence may belong to only one of IH, TP, TP-H and XL. See `antaeus/cohorts.py` for partition checks and `prepare` in `antaeus/engine.py` for stage-specific input requirements.

## Training

The full model has 150 million parameters. The six-stage schedule allocates 840,000 optimizer steps.

| Stage | Steps | Objective |
| --- | ---: | --- |
| 0 | 400,000 | Learn representations and a conditional flow from molecular dynamics trajectories. |
| 1 | 80,000 | Fit thermodynamic fields. |
| 2 | 120,000 | Align experimental observables and jointly train instrument parameters and a shared discriminator. |
| 3 | 60,000 | Fit differences between paired conditions with instrument parameters fixed. |
| 4 | 60,000 | Fit the diffusion head to kinetic data. |
| 5 | 120,000 | Update the teacher, refresh the prior and retrain the student in three rounds of 40,000 steps. |

```sh
python -m antaeus train ../data/manifest.json --device cuda --out ../run
```

For stage 5, provide the force-field features and OpenMM system configuration referenced by the manifest. See `antaeus/teacher.py` and `antaeus/forcefield.py` for the input fields and units. Use `train --resume` with a compatible training checkpoint to continue a run.

## Inference

Supply a local checkpoint and either a FASTA sequence (`--seq`) or a PDB structure (`--pdb`). The examples below use the final checkpoint from the full training schedule.

```sh
python -m antaeus predict --seq ../data/query.fasta --checkpoint ../run/s5-120000.pt --out ../prediction.json --pdb-out ../ensemble.pdb
python -m antaeus condition --pdb ../ensemble.pdb --checkpoint ../run/s5-120000.pt --scan T=290:310:10 --out ../temperature.json
```

The first command samples conformations and exports one representative per anchor. The second evaluates the exported ensemble at 290, 300 and 310 K. The default flow configuration uses 512 anchors, 64 samples per anchor and 32 Euler steps. Use `--anchors` and `--per-anchor` to adjust sampling.

Set solution conditions with `--cond T=298.15,pH=7,I=0.15,D=0,P=1`. Temperature is in kelvin, ionic strength and denaturant concentration are in mol/L, and pressure is in bar. For pH or ionic-strength scans, supply zero-based titratable residue indices in the `sites` array of a JSON file passed through `--settings`.

## Additional commands

| Command | Purpose |
| --- | --- |
| `cache` | Convert an HDF5 trajectory group and optional sequence alignment into an NPZ input. |
| `perturb` | Compare substitutions under matched sampling conditions. |
| `distill` | Fit force-field corrections to a fixed sample pool. |

Run `python -m antaeus COMMAND --help` for the arguments of each command.
