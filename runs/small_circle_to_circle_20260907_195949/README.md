# Run README

Generated at: `2026-09-07 19:59:50`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/small_circle_to_circle.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_circle_to_circle_20260907_195949`
- Data module: `data.small_circle_to_circle`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    # Start with an Ellipse
    a, b = 1.0, 1.0
    return torch.sqrt((x[:, 0:1] / a)**2 + (x[:, 1:2] / b)**2) - 0.6
```


### Target Free Boundary

Function: `phi_free_target`

No description provided.

```python
def phi_free_target(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0
```


### Fixed Boundary

Function: `phi_fixed`

No description provided.

```python
def phi_fixed(x):
    # Fixed circle at R=3.0
    return torch.norm(x, dim=1, keepdim=True) - 3.0
```


## Problem Constants

_Not configured._

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `2000`
- `gamma_pretrain_epochs`: `100`
- `lr`: `0.001`
- `n_int`: `2000`
- `n_bnd`: `400`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `pde`: `10.0`
- `D_free`: `50.0`
- `N_free`: `0.0`
- `neumann_fixed`: `100.0`
- `anchor`: `500.0`
- `D_fixed`: `50.0`
- `det_J`: `0.5`
- `fold`: `0.0`
- `fold_epsilon`: `0.1`
- `tangential_stretch_variance`: `0.5`

## Early Stopping

- `enabled`: `True`
- `min_epochs`: `600`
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
- `quality_max`: `0.01`
- `combination_mode`: `and`

## Adaptive Regularization

```yaml
alpha: 0.1
enabled: false
max_scale: 1.0
min_scale: 0.0001
primary_keys:
- pde
- D_free
- neumann
- D_mismatch
reg_keys:
- anchor
- det_J
- tangential_stretch_variance
```

## Additional Run Metadata

- `run_id`: `20260907_195949`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_circle_to_circle`

## Full Configuration

```yaml
adaptive_regularization:
  alpha: 0.1
  enabled: false
  max_scale: 1.0
  min_scale: 0.0001
  primary_keys:
  - pde
  - D_free
  - neumann
  - D_mismatch
  reg_keys:
  - anchor
  - det_J
  - tangential_stretch_variance
adjoint_weights:
  adjoint_D_free: 10.0
  adjoint_N_fixed: 10.0
  adjoint_pde: 1.0
arch_type: resnet
data_module: data.small_circle_to_circle
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 600
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.01
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 50
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.01
  quality_monitor: D_mismatch_relative
  threshold: 0.01
  window_size: 100
epochs: 2000
gamma_pretrain_epochs: 100
hidden_dim: 128
jacobian_guard:
  enabled: true
  min_det: 0.05
learning_rates:
  adjoint: 0.001
  geometry: 0.0008
  state: 0.001
lr: 0.001
n_bnd: 400
n_int: 2000
num_layers: 6
pretraining_early_stopping:
  adjoint_monitor: adjoint_total
  adjoint_relative_target: 0.01
  enabled: true
  state_monitor: physical_loss
  state_relative_target: 0.01
save_dir: results/small_circle_to_circle_20260907_195949
save_freq: 100
seed: 1234
shape_weight: 1.0
staged_regularization:
  det_J:
    final_weight: 0.05
    initial_weight: 10.0
  enabled: false
  ramp_epochs: 100
  relative_to_geometry_start: true
  translation_end_epoch: 500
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
  det_J: 0.5
  fold: 0.0
  fold_epsilon: 0.1
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 0.5
```
