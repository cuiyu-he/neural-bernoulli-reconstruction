# Run README

Generated at: `2026-10-09 09:16:37`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/small_sphere_to_sphere.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_sphere_to_sphere_20261009_091637`
- Data module: `data.small_sphere_to_sphere`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - INITIAL_RADIUS
```


### Target Free Boundary

Function: `phi_free_target`

No description provided.

```python
def phi_free_target(x):
    return torch.norm(x, dim=1, keepdim=True) - TARGET_RADIUS
```


### Fixed Boundary

Function: `phi_fixed`

No description provided.

```python
def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - FIXED_RADIUS
```


## Problem Constants

- `SPATIAL_DIM`: `3`
- `INITIAL_RADIUS`: `0.6`
- `TARGET_RADIUS`: `1.0`
- `FIXED_RADIUS`: `3.0`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `96`
- `num_layers`: `4`
- `spatial_dim`: `3`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `True`
- `epochs`: `6000`
- `gamma_pretrain_epochs`: `500`
- `lr`: `0.001`
- `n_int`: `1500`
- `n_bnd`: `600`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `pde`: `10.0`
- `D_free`: `50.0`
- `N_free`: `0.0`
- `neumann_fixed`: `100.0`
- `D_fixed`: `50.0`
- `anchor`: `500.0`
- `det_J`: `0.5`
- `fold`: `1.0`
- `fold_epsilon`: `0.1`
- `arc_length`: `0.0`
- `jacobian_identity`: `0.0`
- `tangential_stretch_variance`: `0.5`

## Early Stopping

- `enabled`: `True`
- `min_epochs`: `1500`
- `plateau_enabled`: `True`
- `monitor`: `physical_loss`
- `window_size`: `100`
- `threshold`: `0.01`
- `no_improvement_enabled`: `True`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `50`
- `no_improvement_min_delta`: `0.01`
- `quality_enabled`: `True`
- `quality_monitor`: `D_mismatch_relative`
- `quality_max`: `0.003`
- `combination_mode`: `and`

## Adaptive Regularization

```yaml
enabled: false
```

## Additional Run Metadata

- `run_id`: `20261009_091637`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_sphere_to_sphere`

## Full Configuration

```yaml
adaptive_regularization:
  enabled: false
adjoint_weights:
  adjoint_D_free: 10.0
  adjoint_N_fixed: 10.0
  adjoint_pde: 1.0
arch_type: resnet
data_module: data.small_sphere_to_sphere
deterministic: true
device: cpu
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 1500
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.01
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 50
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.003
  quality_monitor: D_mismatch_relative
  threshold: 0.01
  window_size: 100
epochs: 6000
gamma_pretrain_epochs: 500
hidden_dim: 96
jacobian_guard:
  enabled: true
  min_det: 0.05
learning_rates:
  adjoint: 0.001
  geometry: 0.0002
  state: 0.001
lr: 0.001
n_bnd: 600
n_int: 1500
num_layers: 4
pretraining_early_stopping:
  adjoint_monitor: adjoint_total
  adjoint_relative_target: 0.01
  enabled: true
  state_monitor: physical_loss
  state_relative_target: 0.01
resample_freq: 50
save_dir: results/small_sphere_to_sphere_20261009_091637
save_freq: 100
seed: 1234
shape_weight: 1.0
spatial_dim: 3
staged_regularization:
  enabled: false
stagnation_escape:
  cooldown: 100
  enabled: true
  parameter_noise_std: 0.0001
  reset_optimizer_state: true
weights:
  D_fixed: 50.0
  D_free: 50.0
  N_free: 0.0
  anchor: 500.0
  arc_length: 0.0
  det_J: 0.5
  fold: 1.0
  fold_epsilon: 0.1
  jacobian_identity: 0.0
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 0.5
```
