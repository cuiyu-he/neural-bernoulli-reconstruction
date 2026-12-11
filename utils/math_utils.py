import torch


def compute_jacobian(y, x):
    """Return the batched Jacobian ``dy/dx`` in any spatial dimension."""
    if y.ndim != 2 or x.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("x and y must be batched rank-2 tensors")

    rows = [
        torch.autograd.grad(
            y[:, component],
            x,
            grad_outputs=torch.ones_like(y[:, component]),
            create_graph=True,
            retain_graph=True,
        )[0]
        for component in range(y.shape[1])
    ]
    return torch.stack(rows, dim=1)


def compute_laplacian(u, x):
    """Return the batched scalar Laplacian in any spatial dimension."""
    gradient = torch.autograd.grad(
        u,
        x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]
    diagonal_hessian = [
        torch.autograd.grad(
            gradient[:, coordinate],
            x,
            grad_outputs=torch.ones_like(gradient[:, coordinate]),
            create_graph=True,
            retain_graph=True,
        )[0][:, coordinate]
        for coordinate in range(x.shape[1])
    ]
    return torch.stack(diagonal_hessian, dim=1).sum(dim=1)


def compute_jacobian_det(y, x):
    """Return ``det(dy/dx)`` with the historical ``(N, 1)`` shape."""
    jacobian = compute_jacobian(y, x)
    if jacobian.shape[1] != jacobian.shape[2]:
        raise ValueError("Jacobian determinant requires equal input/output dimensions")
    return torch.linalg.det(jacobian).unsqueeze(-1)


def compute_cofactor_normal(jacobian, reference_normal):
    """Return ``cof(jacobian) @ reference_normal`` for each batch item."""
    if jacobian.ndim != 3 or reference_normal.ndim != 2:
        raise ValueError("jacobian and reference_normal must be batched tensors")
    if jacobian.shape[0] != reference_normal.shape[0]:
        raise ValueError("jacobian and reference_normal batch sizes must match")
    if jacobian.shape[1] != jacobian.shape[2]:
        raise ValueError("cofactor normal requires a square Jacobian")
    if jacobian.shape[2] != reference_normal.shape[1]:
        raise ValueError("normal dimension must match the Jacobian dimension")

    inverse_transpose_normal = torch.linalg.solve(
        jacobian.transpose(1, 2), reference_normal.unsqueeze(-1)
    ).squeeze(-1)
    determinant = torch.linalg.det(jacobian).unsqueeze(-1)
    return determinant * inverse_transpose_normal
