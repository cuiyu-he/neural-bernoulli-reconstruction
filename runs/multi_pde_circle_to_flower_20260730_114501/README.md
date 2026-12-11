# Run README

Generated at: `2026-07-30 11:45:02`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/multi_pde_circle_to_flower.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/multi_pde_circle_to_flower_20260730_114501`
- Data module: `data.circle_to_flower`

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

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `10000`
- `gamma_pretrain_epochs`: `1000`
- `lr`: `0.001`
- `n_int`: `3000`
- `n_bnd`: `1500`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `pde`: `10.0`
- `D_free`: `50.0`
- `N_free`: `0.0`
- `neumann_fixed`: `100.0`
- `anchor`: `500.0`
- `D_fixed`: `50.0`
- `det_J`: `0.05`
- `arc_length`: `0.0`
- `jacobian_identity`: `0.0`
- `tangential_stretch_variance`: `0.5`

## Early Stopping

- `enabled`: `True`
- `min_epochs`: `3500`
- `min_geometry_epochs`: `1800`
- `plateau_enabled`: `True`
- `monitor`: `physical_loss`
- `window_size`: `100`
- `threshold`: `0.003`
- `no_improvement_enabled`: `True`
- `no_improvement_monitor`: `physical_loss`
- `no_improvement_window_size`: `50`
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
- det_J
- tangential_stretch_variance
start_after_geometry_epochs: 1500
update_freq: 10
```

## Additional Run Metadata

- `run_id`: `20260730_114501`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/multi_pde_circle_to_flower`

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
  start_after_geometry_epochs: 1500
  update_freq: 10
arch_type: resnet
data_module: data.circle_to_flower
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 3500
  min_geometry_epochs: 1800
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.001
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 50
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.0001
  quality_monitor: D_mismatch_relative
  threshold: 0.003
  window_size: 100
epochs: 10000
gamma_pretrain_epochs: 1000
geometry_efficiency_points: 256
hidden_dim: 128
lr: 0.001
multi_pde: true
n_bnd: 1500
n_int: 3000
num_layers: 6
pretraining_early_stopping:
  enabled: true
  monitor: inner_total
  relative_target: 0.01
save_dir: results/multi_pde_circle_to_flower_20260730_114501
save_freq: 100
seed: 1234
staged_regularization:
  enabled: true
  phases:
  - name: translation
    start_epoch: 0
    weights:
      arc_length: 50.0
      det_J: 50.0
      jacobian_identity: 100.0
      tangential_stretch_variance: 0.5
  - name: uniform_expansion
    start_epoch: 500
    transition_epochs: 200
    weights:
      arc_length: 0.0
      det_J: 0.05
      jacobian_identity: 0.0
      tangential_stretch_variance: 50.0
  - name: general_deformation
    start_epoch: 1700
    transition_epochs: 200
    weights:
      arc_length: 0.0
      det_J: 0.05
      jacobian_identity: 0.0
      tangential_stretch_variance: 0.5
  relative_to_geometry_start: true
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
  det_J: 0.05
  jacobian_identity: 0.0
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 0.5
```
