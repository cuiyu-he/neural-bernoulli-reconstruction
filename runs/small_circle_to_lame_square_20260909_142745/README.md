# Run README

Generated at: `2026-09-09 14:27:51`

## Run

- Run type: `fresh`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/small_circle_to_lame_square.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_circle_to_lame_square_20260909_142745`
- Data module: `data.small_circle_to_lame_square`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

Initial small circle centered at (0.5, 0.5)

```python
def phi_free_initial(x):
    """Initial small circle centered at (0.5, 0.5)"""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    r = torch.sqrt(xx**2 + yy**2)
    return r - 0.15 # Balanced radius to force expansion without explosion
```


### Target Free Boundary

Function: `phi_free_target`

Target Lamé square centered at (0.5, 0.5), with half-size 1/3.

```python
def phi_free_target(x):
    """Target Lamé square centered at (0.5, 0.5), with half-size 1/3."""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    return 1.0 - LAME_COEFFICIENT * (xx**N_EXP + yy**N_EXP)
```


### Fixed Boundary

Function: `phi_fixed`

Outer square [0, 1]^2 centered at (0.5, 0.5)

```python
def phi_fixed(x):
    """Outer square [0, 1]^2 centered at (0.5, 0.5)"""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    val = torch.max(torch.abs(xx), torch.abs(yy)) - 0.5
    return val
```


## Problem Constants

- `N_EXP`: `4`
- `LAME_COEFFICIENT`: `81.0`
- `SCALE`: `100.0`
- `PI`: `3.141592653589793`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `8000`
- `gamma_pretrain_epochs`: `1000`
- `lr`: `0.001`
- `n_int`: `3000`
- `n_bnd`: `800`
- `save_freq`: `100`
- `pde_type`: `pinn`

## Loss Weights

- `pde`: `1.5`
- `D_free`: `10.0`
- `N_free`: `0.0`
- `neumann_fixed`: `10.0`
- `anchor`: `50.0`
- `D_fixed`: `5.0`
- `det_J`: `0.0`
- `fold`: `1.0`
- `fold_epsilon`: `0.1`
- `arc_length`: `0.0`
- `jacobian_identity`: `0.0`
- `tangential_stretch_variance`: `0.5`

## Early Stopping

- `enabled`: `True`
- `min_epochs`: `2600`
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
- `quality_max`: `0.003`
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
start_epoch: 1400
update_freq: 10
```

## Additional Run Metadata

- `run_id`: `20260909_142745`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/small_circle_to_lame_square`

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
  start_epoch: 1400
  update_freq: 10
arch_type: resnet
data_module: data.small_circle_to_lame_square
early_stopping:
  combination_mode: and
  enabled: true
  min_epochs: 2600
  monitor: physical_loss
  no_improvement_enabled: true
  no_improvement_min_delta: 0.001
  no_improvement_monitor: physical_loss
  no_improvement_window_size: 50
  plateau_enabled: true
  quality_enabled: true
  quality_max: 0.003
  quality_monitor: D_mismatch_relative
  threshold: 0.003
  window_size: 100
epochs: 8000
gamma_pretrain_epochs: 1000
hidden_dim: 128
lr: 0.001
n_bnd: 800
n_int: 3000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: false
save_dir: results/small_circle_to_lame_square_20260909_142745
save_freq: 100
seed: 1234
staged_regularization:
  enabled: true
  phases:
  - name: uniform_expansion
    start_epoch: 1000
    weights:
      arc_length: 0.0
      det_J: 0.0
      fold: 0.0
      jacobian_identity: 0.0
      tangential_stretch_variance: 50.0
  - name: general_deformation
    start_epoch: 1400
    weights:
      arc_length: 0.0
      det_J: 0.0
      fold: 1.0
      jacobian_identity: 0.0
      tangential_stretch_variance: 0.0
stagnation_escape:
  cooldown: 100
  enabled: false
  parameter_noise_std: 0.0001
  reset_optimizer_state: true
weights:
  D_fixed: 5.0
  D_free: 10.0
  N_free: 0.0
  anchor: 50.0
  arc_length: 0.0
  det_J: 0.0
  fold: 1.0
  fold_epsilon: 0.1
  jacobian_identity: 0.0
  neumann_fixed: 10.0
  pde: 1.5
  tangential_stretch_variance: 0.5
```
