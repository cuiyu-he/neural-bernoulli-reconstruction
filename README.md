# Neural Geometry Optimization for Ill-Posed Bernoulli Problems

This repository contains the code and the exact run configurations for the paper

> A. Gouasmi, C. He, and D. Capatina, *Neural Geometry Optimization for Ill-Posed Bernoulli Problems*.

The method reconstructs an unknown cavity inside a known domain from Cauchy data (Dirichlet and Neumann) on the fixed outer boundary. It uses separate neural networks for the state, the adjoint, and a displacement mapping that deforms a reference domain, and updates the geometry with a hybrid loss that combines PDE residuals, mapping regularization, and an auxiliary loss reproducing the analytical shape derivative.

## Installation

```bash
conda env create -f environment.yml
conda activate free-boundary-pinns
```

The results in the paper were obtained with Python 3.10 and PyTorch 2.5.1.

## Repository layout

| Path | Content |
|---|---|
| `main.py` | Runs one experiment from a configuration file |
| `main_continue_training.py` | Resumes a run from its saved checkpoints |
| `src/` | Networks, losses (state, adjoint, shape, geometry regularization), training loop, early stopping |
| `utils/` | Sampling and plotting utilities |
| `data/` | One module per benchmark: reference and target geometries, exact state, source term, and boundary data |
| `configs/` | Working configuration files (these may have been edited after the paper's runs) |
| `runs/` | The exact configuration of every run reported in the paper (see below) |

## Reproducing the results of the paper

Each folder in `runs/` corresponds to one run in the paper and contains

- `config.yaml`: the exact configuration used for that run;
- `README.md`: the run record written at launch (geometry definitions, weights, and full configuration).

Use the files in `runs/`, not those in `configs/`, to reproduce the paper. For example:

```bash
python main.py --config runs/small_circle_to_circle_20260907_195949/config.yaml
```

Results are written to a new time-stamped folder under `results/`.

**Augmented and standard state losses.** Runs whose configuration contains `update_scheme: adjoint` use the *standard* state loss (the outer Dirichlet mismatch is excluded from the state update). All other runs use the default `hybrid` scheme, which is the *augmented* state loss. In both cases the geometry update uses the same loss.

**Resumed runs.** Two runs in the paper continue an earlier run from its checkpoints (Cases 7 and 9, augmented loss). To reproduce them, first run the fresh configuration, then resume from its output folder:

```bash
python main_continue_training.py \
    --config runs/<resumed run>/config.yaml \
    --weights_dir results/<output folder of the fresh run> \
    --add_epochs 5000
```

### Runs by case

| Case | Benchmark | Augmented state loss | Standard state loss |
|---|---|---|---|
| 1 | Concentric circle to circle | `small_circle_to_circle_20260907_195949` | `adjoint_small_circle_to_circle_20261105_130516` |
| 2 | Eccentric circle to circle | `shifted_small_circle_to_shifted_circle_20260907_211202` | `adjoint_shifted_small_circle_to_shifted_circle_20261104_120326` |
| 3 | Ellipse to circle | `ellipse_to_circle_20260907_215248` | `adjoint_ellipse_to_circle_20261104_112722` |
| 4 | Eccentric circle to ellipse | `shifted_circle_to_ellipse_20260907_212622` | `adjoint_shifted_circle_to_ellipse_20261104_113625` |
| 5 | Circle to Lamé square | `small_circle_to_lame_square_20260909_142745` | |
| 6 | Circle to convex waterdrop | `circle_to_convex_waterdrop_20260908_060947` | |
| 7 | Eccentric circle to flower | `circle_to_flower_u2_20260909_190648`, resumed as `circle_to_flower_u2_20260909_193626` | `adjoint_circle_to_flower_u2_20261104_134904` |
| 8 | Flower, three PDE datasets | `multi_pde_circle_to_flower_20260730_114501` | |
| 9 | Eccentric circle to kidney | `circle_to_kidney_20260911_085820`, resumed as `circle_to_kidney_20260911_140020` | `adjoint_circle_to_kidney_20261104_154116` |
| 10 | Circle to rounded astroid | `circle_to_rounded_astroid_20261001_232357` (see note below) | |
| 11 | Sphere to sphere (3D) | `small_sphere_to_sphere_20261009_091637` | |

**Note on Case 10.** The listed Case 10 run additionally penalizes the gradient magnitude of the state on the cavity boundary against that of the exact state (`weights.N_free`, `weights.enable_N_free`). This term uses information that is not available in the inverse problem. A rerun without this term will replace it here.

### Hardware and random seeds

All runs use the random seed 1234. All runs were performed on a CPU, except the Case 8 run, which used an Apple GPU (MPS backend). Results on other hardware or library versions may differ slightly.

## Citation

If you use this code, please cite the paper above. Full bibliographic details will be added after publication.
