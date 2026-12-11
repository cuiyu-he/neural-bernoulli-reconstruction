# Run README

Generated at: `2026-11-04 13:49:09`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/_adjoint_suite_20261104_112650/configs/circle_to_flower_u2.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_circle_to_flower_u2_20261104_134904`
- Data module: `data.circle_to_flower_u2`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

Initial free boundary: shifted unit circle.

```python
def phi_free_initial(x):
    """Initial free boundary: shifted unit circle."""
    center = x.new_tensor(INITIAL_CENTER)
    return torch.norm(x - center, dim=1, keepdim=True) - 1.0
```


### Target Free Boundary

Function: `phi_free_target`

Target free boundary: 5-Petal Flower

```python
def phi_free_target(x):
    """Target free boundary: 5-Petal Flower"""
    theta = torch.atan2(x[:, 1:2], x[:, 0:1])
    r = torch.norm(x, dim=1, keepdim=True)
    r_flower = R0 + C * torch.cos(K * theta)
    return r - r_flower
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

- `R0`: `1.0`
- `C`: `0.3`
- `K`: `5.0`
- `R_FIXED`: `3.0`
- `A_INIT`: `1.4`
- `B_INIT`: `0.8`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`
- `spatial_dim`: `2`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `7700`
- `gamma_pretrain_epochs`: `100`
- `lr`: `0.001`
- `n_int`: `3000`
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
- `min_epochs`: `2500`
- `monitor`: `physical_loss`
- `no_improvement_enabled`: `True`
- `no_improvement_min_delta`: `0.001`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `100`
- `plateau_enabled`: `True`
- `quality_enabled`: `True`
- `quality_max`: `0.0005`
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

- `run_id`: `20261104_134904`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_circle_to_flower_u2`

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
data_module: data.circle_to_flower_u2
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
  quality_max: 0.0005
  quality_monitor: D_mismatch_relative
  threshold: 0.003
  window_size: 200
epochs: 7700
gamma_pretrain_epochs: 100
hidden_dim: 128
lr: 0.001
n_bnd: 1500
n_int: 3000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: true
  monitor: physical_loss
  relative_target: 0.001
save_dir: /Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/adjoint_circle_to_flower_u2_20261104_134904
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
