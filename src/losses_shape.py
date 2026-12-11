import torch

from src.losses_geometry import geometry_regularization
from utils.math_utils import compute_cofactor_normal, compute_jacobian


def _reference_normal(x_free, phi_free_fn):
    if phi_free_fn is None:
        reference_normal = x_free / (
            torch.norm(x_free, dim=1, keepdim=True) + 1.0e-8
        )
    else:
        phi = phi_free_fn(x_free)
        gradient = torch.autograd.grad(
            phi,
            x_free,
            grad_outputs=torch.ones_like(phi),
            create_graph=True,
            retain_graph=True,
        )[0]
        reference_normal = gradient / (
            torch.norm(gradient, dim=1, keepdim=True) + 1.0e-8
        )
    return reference_normal


def _physical_free_boundary_geometry(T_x, x_free, phi_free_fn):
    reference_normal = _reference_normal(x_free, phi_free_fn)
    deformation_gradient = compute_jacobian(T_x, x_free)
    cofactor_normal = compute_cofactor_normal(
        deformation_gradient, reference_normal
    )
    # phi_free is positive in the physical domain, so its gradient points
    # into Omega.  The Hadamard formula requires Omega's outward normal,
    # which points into the interior hole on the free boundary.
    physical_normal = -cofactor_normal / (
        torch.norm(cofactor_normal, dim=1, keepdim=True) + 1.0e-8
    )

    surface_jacobian = torch.norm(cofactor_normal, dim=1, keepdim=True)
    return physical_normal, surface_jacobian


def shape_loss(u_gamma, p_eta, T_theta, x_free, phi_free_fn=None, weight=1.0):
    """Linearized Hadamard loss; gradients are produced only for T_theta."""
    y_trial = T_theta(x_free)
    normal, surface_jacobian = _physical_free_boundary_geometry(
        y_trial, x_free, phi_free_fn
    )

    normal = normal.detach()
    surface_jacobian = surface_jacobian.detach()
    y_current = y_trial.detach().requires_grad_(True)

    u_free = u_gamma(y_current)
    grad_u = torch.autograd.grad(
        u_free,
        y_current,
        grad_outputs=torch.ones_like(u_free),
        create_graph=False,
        retain_graph=True,
    )[0]
    p_free = p_eta(y_current)
    grad_p = torch.autograd.grad(
        p_free,
        y_current,
        grad_outputs=torch.ones_like(p_free),
        create_graph=False,
    )[0]

    du_dn = torch.sum(grad_u * normal, dim=1, keepdim=True)
    dp_dn = torch.sum(grad_p * normal, dim=1, keepdim=True)
    shape_density = (du_dn * dp_dn).detach()

    normal_position = torch.sum(y_trial * normal, dim=1, keepdim=True)
    unweighted_loss = torch.mean(
        shape_density * normal_position * surface_jacobian
    )
    total = float(weight) * unweighted_loss
    components = {
        "shape": unweighted_loss.item(),
        "shape_density_mean": shape_density.mean().item(),
        "shape_total": total.item(),
    }
    return total, components


def geometry_loss(
    u_gamma,
    p_eta,
    T_theta,
    x_int,
    x_free,
    x_fixed,
    weights=None,
    phi_free_fn=None,
    shape_weight=1.0,
):
    """Shape derivative plus mapping safeguards; updates only T_theta."""
    weights = weights or {}
    loss_shape, shape_components = shape_loss(
        u_gamma,
        p_eta,
        T_theta,
        x_free,
        phi_free_fn=phi_free_fn,
        weight=shape_weight,
    )

    regularization_total, regularization_tensors, min_det_jacobian = (
        geometry_regularization(
            T_theta,
            x_int,
            x_free,
            x_fixed,
            weights,
            phi_free_fn=phi_free_fn,
        )
    )
    total = loss_shape + regularization_total
    components = {
        **shape_components,
        **{key: value.item() for key, value in regularization_tensors.items()},
        "min_det_J": min_det_jacobian,
        "geometry_total": total.item(),
    }
    return total, components
