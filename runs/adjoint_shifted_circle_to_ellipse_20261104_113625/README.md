# Run README

Generated at: `2026-11-04 11:36:26`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/_adjoint_suite_20261104_112650/configs/shifted_circle_to_ellipse.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_circle_to_ellipse_20261104_113625`
- Data module: `data.shifted_circle_to_ellipse`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    # Start: Circle r=0.5 centered at (-0.5, -2.0)
    return torch.sqrt((x[:, 0:1] + 0.5)**2 + (x[:, 1:2] + 2.0)**2) - 0.5
```


### Target Free Boundary

Function: `phi_free_target`

Target free boundary: Ellipse with semi-axes a, b

```python
def phi_free_target(x):
    """Target free boundary: Ellipse with semi-axes a, b"""
    return torch.sqrt((x[:, 0:1] / A)**2 + (x[:, 1:2] / B)**2) - 1.0
```


### Fixed Boundary

Function: `phi_fixed`

Fixed outer boundary: Circle of radius R=3.0

```python
def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED
```


## Problem Constants

- `A`: `1.5`
- `B`: `1.0`
- `R_FIXED`: `3.0`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`
- `spatial_dim`: `2`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `3000`
- `gamma_pretrain_epochs`: `100`
- `lr`: `0.001`
- `n_int`: `3000`
- `n_bnd`: `500`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `D_fixed`: `50.0`
- `D_free`: `100.0`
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
- `min_epochs`: `2500`
- `monitor`: `physical_loss`
- `no_improvement_enabled`: `True`
- `no_improvement_min_delta`: `0.001`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `100`
- `plateau_enabled`: `True`
- `quality_enabled`: `True`
- `quality_max`: `0.01`
- `quality_monitor`: `D_mismatch_relative`
- `threshold`: `0.003`
- `window_size`: `200`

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

- `run_id`: `20261104_113625`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_circle_to_ellipse`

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
data_module: data.shifted_circle_to_ellipse
device: cpu
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 2500
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.001
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 100
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.01
  quality_monitor: D_mismatch_relative
  threshold: 0.003
  window_size: 200
epochs: 3000
gamma_pretrain_epochs: 100
hidden_dim: 128
lr: 0.001
n_bnd: 500
n_int: 3000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: true
  monitor: physical_loss
  relative_target: 0.01
save_dir: /Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_shifted_circle_to_ellipse_20261104_113625
save_freq: 100
seed: 1234
staged_regularization:
  arc_length:
    final_weight: 0.0
    initial_weight: 50.0
  det_J:
    final_weight: 0.05
    initial_weight: 10.0
  enabled: true
  ramp_epochs: 100
  tangential_stretch_variance:
    weight: 0.5
  translation_end_epoch: 300
stagnation_escape:
  cooldown: 100
  enabled: true
  parameter_noise_std: 0.0001
  reset_optimizer_state: true
update_scheme: adjoint
wandb: false
weights:
  D_fixed: 50.0
  D_free: 100.0
  N_free: 0.0
  anchor: 500.0
  arc_length: 0.0
  det_J: 0.5
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 0.5
```
