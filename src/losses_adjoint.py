import torch

from src.losses_joint import (
    _free_boundary_surface_jacobian,
    _surface_weighted_mean,
)
from utils.math_utils import compute_jacobian_det, compute_laplacian


def _level_set_normal(phi_fn, points):
    if phi_fn is None:
        return points / (torch.norm(points, dim=1, keepdim=True) + 1.0e-8)

    phi = phi_fn(points)
    gradient = torch.autograd.grad(
        phi,
        points,
        grad_outputs=torch.ones_like(phi),
        create_graph=False,
        retain_graph=True,
    )[0]
    return gradient / (torch.norm(gradient, dim=1, keepdim=True) + 1.0e-8)


def adjoint_loss(
    p_eta,
    u_gamma,
    T_theta,
    x_int,
    x_free,
    x_fixed,
    g_D_fn,
    weights=None,
    phi_free_fn=None,
    phi_fixed_fn=None,
):
    """PINN loss for the adjoint with the state and geometry frozen."""
    weights = weights or {}

    mapped_int = T_theta(x_int)
    mapped_free = T_theta(x_free)
    mapped_fixed = T_theta(x_fixed)

    det_jacobian = compute_jacobian_det(mapped_int, x_int).detach().abs()
    free_surface_jacobian = _free_boundary_surface_jacobian(
        mapped_free, x_free, phi_free_fn
    ).detach()

    y_int = mapped_int.detach().requires_grad_(True)
    y_free = mapped_free.detach()
    y_fixed = mapped_fixed.detach().requires_grad_(True)

    p_int = p_eta(y_int)
    laplacian_p = compute_laplacian(p_int, y_int)
    loss_pde = torch.mean(laplacian_p.square() * det_jacobian.squeeze(-1))

    p_free = p_eta(y_free)
    loss_D_free = _surface_weighted_mean(
        p_free.square(), free_surface_jacobian
    )

    p_fixed = p_eta(y_fixed)
    grad_p_fixed = torch.autograd.grad(
        p_fixed,
        y_fixed,
        grad_outputs=torch.ones_like(p_fixed),
        create_graph=True,
        retain_graph=True,
    )[0]
    normal_fixed = _level_set_normal(phi_fixed_fn, y_fixed).detach()
    dp_dn = torch.sum(grad_p_fixed * normal_fixed, dim=1, keepdim=True)
    state_mismatch = (u_gamma(y_fixed) - g_D_fn(y_fixed)).detach()
    # This sign matches L = J - E, and therefore the positive Hadamard
    # density (du/dn)(dp/dn) used by shape_loss.
    loss_N_fixed = torch.mean((dp_dn - state_mismatch).square())

    total = (
        weights.get("adjoint_pde", 1.0) * loss_pde
        + weights.get("adjoint_D_free", 1.0) * loss_D_free
        + weights.get("adjoint_N_fixed", 1.0) * loss_N_fixed
    )
    components = {
        "adjoint_pde": loss_pde.item(),
        "adjoint_D_free": loss_D_free.item(),
        "adjoint_N_fixed": loss_N_fixed.item(),
        "adjoint_total": total.item(),
    }
    return total, components
