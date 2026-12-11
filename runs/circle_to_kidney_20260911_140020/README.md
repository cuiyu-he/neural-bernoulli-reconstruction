# Run README

Generated at: `2026-09-11 14:00:26`

## Run

- Run type: `resume`
- Config file: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/configs/circle_to_kidney.yaml`
- Save directory: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/circle_to_kidney_20260911_140020`
- Data module: `data.circle_to_kidney`

## Shape Definitions

### Initial Free Boundary

Function: `phi_free_initial`

No description provided.

```python
def phi_free_initial(x):
    center = x.new_tensor(INITIAL_CENTER)
    return torch.norm(x - center, dim=1, keepdim=True) - INITIAL_RADIUS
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
- `INITIAL_RADIUS`: `0.9`
- `SCALE`: `10.0`
- `A`: `0.855`
- `B`: `0.765`
- `C`: `0.48`

## Model Parameters

- `arch_type`: `resnet`
- `hidden_dim`: `128`
- `num_layers`: `6`

## Training Parameters

- `seed`: `1234`
- `deterministic`: `False`
- `epochs`: `5000`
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
start_epoch: 2000
update_freq: 10
```

## Additional Run Metadata

- `run_id`: `20260911_140020`
- `base_save_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/circle_to_kidney`
- `weights_dir`: `/Users/ch66875/Documents/Bilevel_NN_TopologyOptimization/results/circle_to_kidney_20260911_085820`
- `start_epoch`: `3149`
- `additional_epochs`: `5000`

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
  start_epoch: 2000
  update_freq: 10
adjoint_weights:
  adjoint_D_free: 50.0
  adjoint_N_fixed: 100.0
  adjoint_pde: 1.0
arch_type: resnet
data_module: data.circle_to_kidney
device: cpu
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
epochs: 5000
gamma_pretrain_epochs: 1000
hidden_dim: 128
jacobian_guard:
  enabled: true
  min_det: 0.429
lr: 0.001
n_bnd: 1500
n_int: 3000
num_layers: 6
pde_type: pinn
pretraining_early_stopping:
  enabled: false
save_dir: results/circle_to_kidney_20260911_140020
save_freq: 100
seed: 1234
shape_weight: 1.0
staged_regularization:
  enabled: true
  phases:
  - name: uniform_stretch
    start_epoch: 1000
    weights:
      fold: 100.0
      tangential_stretch_variance: 50.0
  - name: general_deformation
    start_epoch: 1600
    weights:
      fold: 100.0
      tangential_stretch_variance: 0.0
stagnation_escape:
  enabled: false
weights:
  D_fixed: 50.0
  D_free: 50.0
  N_free: 0.0
  anchor: 500.0
  arc_length: 0.05
  det_J: 0.05
  fold: 100.0
  fold_epsilon: 0.1
  jacobian_identity: 0.0
  neumann_fixed: 100.0
  pde: 10.0
  tangential_stretch_variance: 50.0
```
