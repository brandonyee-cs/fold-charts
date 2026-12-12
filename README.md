# fold-charts

Code and reference data for "Few-Shot Parameter Inference Across Bifurcations with Physics-Informed Charts of the Solution Set" (Brandon Yee, Boston University).

A *chart* is a network that maps a latent arclength coordinate to a state and a parameter together. It is trained on the equation residual and a unit-speed condition, so it can follow a solution curve through a fold. Few-shot inference of the parameter from sensor readings is then a grid posterior over the chart coordinate.

## Layout

| Path | Contents |
|---|---|
| `foldcharts/core.py` | 1D problems (Bratu, perturbed Gelfand, Jeffery-Hamel), chart training, baselines (parameter-input network, Reptile, per-task network, latent decoder) |
| `foldcharts/core2d.py` | 2D Bratu problem on the unit square |
| `foldcharts/reference.py` | Classical reference solvers (closed form, time-map quadrature, finite-difference continuation, collocation) |
| `foldcharts/evalrun.py` | Driver that runs the evaluation on every method of a problem |
| `eval/fewshot.py` | Evaluation: task generation, grid posterior, metrics. Fixed before the experiments were run |
| `configs/frozen/protocol.json` | Number of tasks, sensor counts, seeds, noise levels |
| `data/ref_*.npz` | Reference solution tables produced by `scripts/make_reference.py` |
| `scripts/` | One script per experiment stage |
| `run_all.sh` | Runs every experiment end to end |

## Requirements

Python 3.13 with `jax` 0.12.1, `optax` 0.2.9, `numpy` 2.5.5 and `scipy` 1.18.1. Everything runs on CPU in double precision.

## Reproducing the experiments

```sh
# reference tables (already in data/; optional)
python3 scripts/make_reference.py bratu1d
python3 scripts/make_reference.py jh
python3 scripts/make_reference.py gelfand
python3 scripts/make_reference.py bratu2d && python3 scripts/make_reference.py bratu2d_rescale

# all experiments, 8 jobs in parallel, outputs under out_fresh/
sh run_all.sh 8
```

The full run takes several hours on a 12-core machine and needs about 5 GB of memory at 8 parallel jobs. Set `FOLD_OUT` to change the output directory. Training is deterministic on a fixed machine: rerunning a stage reproduces its outputs bit for bit.

Individual stages, for example the Bratu chart with seed 0 and its evaluation:

```sh
python3 scripts/run_1d.py bratu1d chart 0
python3 scripts/run_1d.py bratu1d evaluate 0
```

## Notes

- The per-task baselines are run with two weightings of the data misfit (`ADAPT_W=weighted` and `ADAPT_W=unweighted`); `scripts/select_weighting.py` keeps the one with the lower median parameter error per method, which favours the baselines.
- `scripts/chart_diagnostic.py` computes the reference-free checks of a chart from its own table (step speed, direction reversals, equation residual, symmetry).
- The code was written with the assistance of Claude (Anthropic).
