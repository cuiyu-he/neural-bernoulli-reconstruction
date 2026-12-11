# Run README

Generated at: `2026-11-04 12:03:32`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/_adjoint_suite_20261104_112650/configs/shifted_small_circle_to_shifted_circle.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_small_circle_to_shifted_circle_20261104_120326`
- Data module: `data.shifted_small_circle_to_shifted_circle`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    # Start: Circle r=0.6 centered at (-0.5, -0.5)
    return torch.sqrt((x[:, 0:1] + 0.5)**2 + (x[:, 1:2] + 0.5)**2) - 0.6
```


### Target Free Boundary

Function: `phi_free_target`

No description provided.

```python
def phi_free_target(x):
    # Target: Circle r=1.0 centered at (0.5, 0.5)
    return torch.sqrt((x[:, 0:1] - 0.5)**2 + (x[:, 1:2] - 0.5)**2) - 1.0
```


### Fixed Boundary

Function: `phi_fixed`

No description provided.

```python
def phi_fixed(x):
    # Fixed boundary at R=3.0 centered at 0
    return torch.norm(x, dim=1, keepdim=True) - 3.0
```


## Problem Constants

_Not configured._

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`
- `spatial_dim`: `2`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `4000`
- `gamma_pretrain_epochs`: `100`
- `lr`: `0.001`
- `n_int`: `1000`
- `n_bnd`: `1500`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `D_fixed`: `50.0`
- `D_free`: `50.0`
- `N_free`: `0.0`
- `anchor`: `500.0`
- `arc_length`: `0.0`
- `det_J`: `0.5`
- `neumann_fixed`: `100.0`
- `pde`: `10.0`
- `tangential_stretch_variance`: `0.5`

## Early Stopping

- `combination_mode`: `and`
- `enabled`: `True`
- `min_epochs`: `1100`
- `monitor`: `physical_loss`
- `no_improvement_enabled`: `True`
- `no_improvement_min_delta`: `0.01`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `50`
- `plateau_enabled`: `True`
- `quality_enabled`: `True`
- `quality_max`: `0.01`
- `quality_monitor`: `D_mismatch_relative`
- `threshold`: `0.01`
- `window_size`: `100`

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
- det_J
- tangential_stretch_variance
update_freq: 10
```

## Additional Run Metadata

- `run_id`: `20261104_120326`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_small_circle_to_shifted_circle`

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
  - det_J
  - tangential_stretch_variance
  update_freq: 10
arch_type: resnet
data_module: data.shifted_small_circle_to_shifted_circle
device: cpu
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 1100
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
epochs: 4000
gamma_pretrain_epochs: 100
hidden_dim: 128
lr: 0.001
n_bnd: 1500
n_int: 1000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: true
  monitor: physical_loss
  relative_target: 0.01
save_dir: /Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_small_circle_to_shifted_circle_20261104_120326
save_freq: 100
seed: 1234
staged_regularization:
  arc_length:
    final_weight: 0.0
    initial_weight: 50.0
  det_J:
    final_weight: 0.5
    initial_weight: 10.0
  enabled: true
  ramp_epochs: 100
  tangential_stretch_variance:
    weight: 0.5
  translation_end_epoch: 500
stagnation_escape:
  cooldown: 100
  enabled: true
  parameter_noise_std: 0.0001
  reset_optimizer_state: true
update_scheme: adjoint
wandb: false
weights:
  D_fixed: 50.0
  D_free: 50.0
  N_free: 0.0
  anchor: 500.0
  arc_length: 0.0
  det_J: 0.5
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 0.5
```
