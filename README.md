# Free_boundary_Problem_PINNS

## Running the tests

From the project root directory, run:

```bash
python main.py --config configs/test_name.ymal
```
Example :

```bash
 python main.py --config configs/small_circle_to_circle.yaml
```

## Coupled state training

Set `update_scheme` in the YAML configuration:

- `hybrid` (default): preserve the existing joint state loss, including the
  fixed-boundary Dirichlet mismatch.
- `adjoint`: train the state using only the PDE, cavity Dirichlet, and
  fixed-boundary Neumann residuals, as in pretraining.

Both modes retain the full joint-loss geometry gradient, including enabled
regularization, and add the adjoint-based shape contribution. The adjoint loss
and sequential state/adjoint/geometry update order are unchanged.
