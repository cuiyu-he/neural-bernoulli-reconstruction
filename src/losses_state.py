import torch

from src.losses_joint import (
    _free_boundary_surface_jacobian,
    _surface_weighted_mean,
)
from utils.math_utils import compute_jacobian_det, compute_laplacian


def _fixed_boundary_normal(g_N_fn, phi_fixed_fn, points):
    if hasattr(g_N_fn, "get_normals"):
        return g_N_fn.get_normals(points).detach()
    if phi_fixed_fn is None:
        return (
            points / (torch.norm(points, dim=1, keepdim=True) + 1.0e-8)
        ).detach()

    phi = phi_fixed_fn(points)
    gradient = torch.autograd.grad(
        phi,
        points,
        grad_outputs=torch.ones_like(phi),
        create_graph=False,
        retain_graph=True,
    )[0]
    return (
        gradient / (torch.norm(gradient, dim=1, keepdim=True) + 1.0e-8)
    ).detach()


def state_loss(
    u_gamma,
    T_theta,
    x_int,
    x_free,
    x_fixed,
    g_D_fn,
    g_N_fn,
    f_fn,
    weights=None,
    pde_type="pinn",
    phi_free_fn=None,
    phi_fixed_fn=None,
):
    """State-equation loss with the current geometry held fixed."""
    weights = weights or {}

    mapped_int = T_theta(x_int)
    mapped_free = T_theta(x_free)
    mapped_fixed = T_theta(x_fixed)

    signed_det_jacobian = compute_jacobian_det(mapped_int, x_int).detach()
    det_jacobian = signed_det_jacobian.abs()
    free_surface_jacobian = _free_boundary_surface_jacobian(
        mapped_free, x_free, phi_free_fn
    ).detach()

    y_int = mapped_int.detach().requires_grad_(True)
    y_free = mapped_free.detach()
    y_fixed = mapped_fixed.detach().requires_grad_(True)

    u_int = u_gamma(y_int)
    f_value = f_fn(y_int).detach().squeeze(-1)
    if pde_type == "ritz":
        grad_u = torch.autograd.grad(
            u_int,
            y_int,
            grad_outputs=torch.ones_like(u_int),
            create_graph=True,
            retain_graph=True,
        )[0]
        energy_density = 0.5 * torch.sum(grad_u.square(), dim=1)
        energy_density = energy_density - f_value * u_int.squeeze(-1)
        loss_pde = torch.mean(energy_density * det_jacobian.squeeze(-1))
    else:
        laplacian_u = compute_laplacian(u_int, y_int)
        residual = -laplacian_u - f_value
        loss_pde = torch.mean(residual.square() * det_jacobian.squeeze(-1))

    u_free = u_gamma(y_free)
    if hasattr(g_D_fn, "free") and g_D_fn.free is not None:
        free_data = g_D_fn.free(y_free).detach()
    else:
        free_data = torch.zeros_like(u_free)
    loss_D_free = _surface_weighted_mean(
        (u_free - free_data).square(), free_surface_jacobian
    )

    u_fixed = u_gamma(y_fixed)
    grad_u_fixed = torch.autograd.grad(
        u_fixed,
        y_fixed,
        grad_outputs=torch.ones_like(u_fixed),
        create_graph=True,
        retain_graph=True,
    )[0]
    normal_fixed = _fixed_boundary_normal(g_N_fn, phi_fixed_fn, y_fixed)
    du_dn = torch.sum(grad_u_fixed * normal_fixed, dim=1, keepdim=True)
    fixed_data = g_N_fn(y_fixed).detach()
    loss_N_fixed = torch.mean((du_dn - fixed_data).square())

    total = (
        weights.get("pde", 1.0) * loss_pde
        + weights.get("D_free", 1.0) * loss_D_free
        + weights.get("neumann_fixed", weights.get("neumann", 1.0))
        * loss_N_fixed
    )
    components = {
        "state_pde": loss_pde.item(),
        "state_D_free": loss_D_free.item(),
        "state_N_fixed": loss_N_fixed.item(),
        "state_min_det_J": signed_det_jacobian.min().item(),
        "state_total": total.item(),
    }
    return total, components
