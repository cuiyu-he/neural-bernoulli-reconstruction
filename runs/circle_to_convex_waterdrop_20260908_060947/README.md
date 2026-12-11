# Run README

Generated at: `2026-09-08 06:09:53`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/circle_to_convex_waterdrop.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/circle_to_convex_waterdrop_20260908_060947`
- Data module: `data.circle_to_convex_waterdrop`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0
```


### Target Free Boundary

Function: `phi_free_target`

No description provided.

```python
def phi_free_target(y):
    return u_exact(y)
```


### Fixed Boundary

Function: `phi_fixed`

No description provided.

```python
def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED
```


## Problem Constants

- `R_FIXED`: `2.3`
- `SCALE`: `10.0`
- `X_SCALE`: `0.85`
- `Y_SCALE`: `1.15`
- `ASYMMETRY`: `0.45`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `8000`
- `gamma_pretrain_epochs`: `500`
- `lr`: `0.001`
- `n_int`: `3000`
- `n_bnd`: `1500`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `pde`: `10.0`
- `D_free`: `50.0`
- `enable_N_free`: `True`
- `N_free`: `10.0`
- `neumann_fixed`: `100.0`
- `anchor`: `500.0`
- `D_fixed`: `50.0`
- `det_J`: `0.05`
- `fold`: `100.0`
- `fold_epsilon`: `0.1`
- `arc_length`: `0.05`
- `jacobian_identity`: `0.0`
- `tangential_stretch_variance`: `50.0`

## Early Stopping

- `enabled`: `True`
- `min_epochs`: `3000`
- `plateau_enabled`: `True`
- `monitor`: `physical_loss`
- `window_size`: `200`
- `threshold`: `0.003`
- `no_improvement_enabled`: `True`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `100`
- `no_improvement_min_delta`: `0.001`
- `quality_enabled`: `True`
- `quality_monitor`: `D_mismatch_relative`
- `quality_max`: `0.0001`
- `combination_mode`: `and`

## Adaptive Regularization

```yaml
alpha: 0.1
beta: 0.01
enabled: true
max_scale: 1.0
min_scale: 0.0001
primary_keys:
- pde
- D_free
- neumann
- D_mismatch
reg_keys:
- fold
start_epoch: 1500
update_freq: 10
```

## Additional Run Metadata

- `run_id`: `20260908_060947`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/circle_to_convex_waterdrop`

## Full Configuration

```yaml
adaptive_regularization:
  alpha: 0.1
  beta: 0.01
  enabled: true
  max_scale: 1.0
  min_scale: 0.0001
  primary_keys:
  - pde
  - D_free
  - neumann
  - D_mismatch
  reg_keys:
  - fold
  start_epoch: 1500
  update_freq: 10
arch_type: resnet
data_module: data.circle_to_convex_waterdrop
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 3000
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.001
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 100
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.0001
  quality_monitor: D_mismatch_relative
  threshold: 0.003
  window_size: 200
epochs: 8000
gamma_pretrain_epochs: 500
hidden_dim: 128
lr: 0.001
n_bnd: 1500
n_int: 3000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: false
save_dir: results/circle_to_convex_waterdrop_20260908_060947
save_freq: 100
seed: 1234
staged_regularization:
  enabled: true
  phases:
  - name: uniform_stretch
    start_epoch: 500
    weights:
      fold: 100.0
      tangential_stretch_variance: 50.0
  - name: general_deformation
    start_epoch: 1100
    weights:
      fold: 100.0
      tangential_stretch_variance: 0.0
stagnation_escape:
  enabled: false
weights:
  D_fixed: 50.0
  D_free: 50.0
  N_free: 10.0
  anchor: 500.0
  arc_length: 0.05
  det_J: 0.05
  enable_N_free: true
  fold: 100.0
  fold_epsilon: 0.1
  jacobian_identity: 0.0
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 50.0
```
