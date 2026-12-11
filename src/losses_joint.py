import torch
from src.losses_geometry import geometry_regularization
from utils.math_utils import (
    compute_cofactor_normal,
    compute_jacobian,
    compute_jacobian_det,
    compute_laplacian,
)


def _free_boundary_surface_jacobian(T_x, x, phi_free_fn):
    """Return the physical boundary measure factor in any dimension."""
    if phi_free_fn is None:
        return torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)

    phi = phi_free_fn(x)
    grad_phi = torch.autograd.grad(
        phi,
        x,
        grad_outputs=torch.ones_like(phi),
        create_graph=True,
        retain_graph=True,
    )[0]
    normal = grad_phi / (torch.norm(grad_phi, dim=1, keepdim=True) + 1.0e-8)
    mapping_jacobian = compute_jacobian(T_x, x)
    cofactor_normal = compute_cofactor_normal(mapping_jacobian, normal)
    return torch.norm(cofactor_normal, dim=1, keepdim=True)


def _surface_weighted_mean(values, surface_jacobian):
    """Mean over the physical boundary without rewarding boundary collapse."""
    return torch.sum(values * surface_jacobian) / (
        torch.sum(surface_jacobian) + 1.0e-12
    )


def joint_loss(
    u_gamma,
    T_theta,
    x_int,
    x_free,
    x_fixed,
    g_D_fn,
    g_N_fn,
    f_fn,
    weights=None,
    g_N_free_fn=None,
    pde_type="pinn",
    phi_free_fn=None,
    loss_type="joint",
    return_tensors=False,
):
    """
    Computes the joint loss for simultaneous optimization of state and geometry.
    Supports both PINN (strong form) and Deep Ritz Method (variational form).
    """
    if weights is None:
        weights = {
            "pde": 1.0,
            "D_free": 10.0,
            "neumann_fixed": 10.0,
            "D_mismatch": 10.0,
            "anchor": 100.0,
            "det_J": 10.0,
            "N_free": 10.0,
            "tangential_stretch_variance": 1.0,
        }

    y_int = T_theta(x_int)
    y_free = T_theta(x_free)
    y_fixed = T_theta(x_fixed)
    
    detJ = compute_jacobian_det(y_int, x_int)

    # --- PDE Loss ---
    u_int = u_gamma(y_int)
    f_val = f_fn(y_int).squeeze()
    
    if pde_type == "ritz":
        # Deep Ritz Method: minimize J(u) = 0.5*|grad u|^2 - f*u
        du_int = torch.autograd.grad(u_int, y_int, grad_outputs=torch.ones_like(u_int),
                                     create_graph=True, retain_graph=True)[0]
        grad_u_sq = torch.sum(du_int**2, dim=1)
        # We multiply by |detJ| for integration on the physical domain
        loss_pde = torch.mean((0.5 * grad_u_sq - f_val * u_int.squeeze()) * torch.abs(detJ).squeeze())
    else:
        # Standard PINN: minimize ||-Delta u - f||^2
        laplacian_u = compute_laplacian(u_int, y_int)
        loss_pde = torch.mean(((-laplacian_u - f_val)**2) * torch.abs(detJ).squeeze())
    
    # --- Boundary Conditions ---
    
    # Dirichlet Free Boundary
    u_free = u_gamma(y_free)
    if hasattr(g_D_fn, "free") and g_D_fn.free is not None:
        g_D_free = g_D_fn.free(y_free)
    else:
        g_D_free = torch.zeros_like(u_free)
    free_surface_jacobian = _free_boundary_surface_jacobian(
        y_free, x_free, phi_free_fn
    )
    loss_D_free = _surface_weighted_mean(
        (u_free - g_D_free) ** 2, free_surface_jacobian
    )
    
    loss_N_free = torch.tensor(0.0, device=x_free.device)
    if (
        g_N_free_fn is not None
        and weights.get("enable_N_free", False)
        and weights.get("N_free", 0.0) > 0.0
    ):
        du_free = torch.autograd.grad(
            u_free,
            y_free,
            grad_outputs=torch.ones_like(u_free),
            create_graph=True,
            retain_graph=True,
        )[0]
        predicted_gradient_magnitude = torch.sqrt(
            torch.sum(du_free**2, dim=1, keepdim=True) + 1.0e-8
        )
        loss_N_free = torch.mean(
            (predicted_gradient_magnitude - g_N_free_fn(y_free)) ** 2
        )
    # Neumann Fixed Boundary
    if hasattr(g_N_fn, 'get_normals'):
        n_fixed = g_N_fn.get_normals(y_fixed)
    else:
        n_fixed = y_fixed / (torch.norm(y_fixed, dim=1, keepdim=True) + 1e-8)
        
    u_fixed_N = u_gamma(y_fixed)
    du_fixed = torch.autograd.grad(u_fixed_N, y_fixed, grad_outputs=torch.ones_like(u_fixed_N), 
                                   create_graph=True, retain_graph=True)[0]
    neumann_pred = torch.sum(du_fixed * n_fixed, dim=1, keepdim=True)
    loss_N = torch.mean((neumann_pred - g_N_fn(y_fixed))**2)
    
    # Dirichlet mismatch on fixed boundary
    u_fixed = u_gamma(y_fixed)
    loss_D_mismatch = torch.mean((u_fixed - g_D_fn(y_fixed))**2)
    
    _, regularization_tensors, _ = geometry_regularization(
        T_theta,
        x_int,
        x_free,
        x_fixed,
        weights,
        phi_free_fn=phi_free_fn,
        y_int=y_int,
        y_free=y_free,
        y_fixed=y_fixed,
        det_jacobian=detJ,
    )
    loss_anchor = regularization_tensors["anchor"]
    loss_cons = regularization_tensors["det_J"]
    loss_fold = regularization_tensors["fold"]
    loss_component_separation = regularization_tensors["component_separation"]
    loss_component_centroid = regularization_tensors["component_centroid"]
    loss_arc_length = regularization_tensors["arc_length"]
    loss_jacobian_identity = regularization_tensors["jacobian_identity"]
    loss_tangential_stretch_variance = regularization_tensors[
        "tangential_stretch_variance"
    ]

    fixed_dirichlet_weight = weights.get("D_fixed", weights.get("D_mismatch", 10.0))
    fixed_neumann_weight = weights.get("neumann_fixed", weights.get("neumann", 10.0))
    physical_loss = (
        weights.get("pde", 1.0) * loss_pde
        + weights.get("D_free", 10.0) * loss_D_free
        + fixed_neumann_weight * loss_N
        + fixed_dirichlet_weight * loss_D_mismatch
    )
    inner_loss = (
        weights.get("pde", 1.0) * loss_pde
        + weights.get("D_free", 10.0) * loss_D_free
        + fixed_neumann_weight * loss_N
    )
    outer_loss = (
        weights.get("pde", 1.0) * loss_pde
        + 10 * weights.get("D_free", 10.0) * loss_D_free
        + fixed_dirichlet_weight * loss_D_mismatch
        + fixed_neumann_weight * loss_N
        + weights.get("anchor", 100.0) * loss_anchor
        + weights.get("det_J", 100.0) * loss_cons
        + weights.get("fold", 0.0) * loss_fold
        + weights.get("component_separation", 0.0) * loss_component_separation
        + weights.get("component_centroid", 0.0) * loss_component_centroid
        + weights.get("arc_length", 0.0) * loss_arc_length
        + weights.get("jacobian_identity", 0.0) * loss_jacobian_identity
        + weights.get("tangential_stretch_variance", 0.0) * loss_tangential_stretch_variance
    )
    joint_total = (
        weights.get("pde", 1.0) * loss_pde
        + weights.get("D_free", 10.0) * loss_D_free
        + weights.get("N_free", 0.0) * loss_N_free
        + fixed_neumann_weight * loss_N
        + fixed_dirichlet_weight * loss_D_mismatch
        + weights.get("anchor", 100.0) * loss_anchor
        + weights.get("det_J", 100.0) * loss_cons
        + weights.get("fold", 0.0) * loss_fold
        + weights.get("component_separation", 0.0) * loss_component_separation
        + weights.get("component_centroid", 0.0) * loss_component_centroid
        + weights.get("arc_length", 0.0) * loss_arc_length
        + weights.get("jacobian_identity", 0.0) * loss_jacobian_identity
        + weights.get("tangential_stretch_variance", 0.0) * loss_tangential_stretch_variance
    )
    
    if loss_type == "inner":
        total_loss = inner_loss
    elif loss_type in {"outer", "bilevel"}:
        total_loss = outer_loss
    else:
        total_loss = joint_total
    
    components = {
        "pde": loss_pde.item(),
        "D_free": loss_D_free.item(),
        "N_free": loss_N_free.item(),
        "neumann": loss_N.item(),
        "D_mismatch": loss_D_mismatch.item(),
        "anchor": loss_anchor.item(),
        "det_J": loss_cons.item(),
        "fold": loss_fold.item(),
        "component_separation": loss_component_separation.item(),
        "component_centroid": loss_component_centroid.item(),
        "min_det_J": detJ.detach().min().item(),
        "arc_length": loss_arc_length.item(),
        "jacobian_identity": loss_jacobian_identity.item(),
        "tangential_stretch_variance": loss_tangential_stretch_variance.item(),
        "physical_loss": physical_loss.item(),
        "inner_total": inner_loss.item(),
        "outer_total": outer_loss.item(),
    }

    if return_tensors:
        tensors = {
            "pde": loss_pde,
            "D_free": loss_D_free,
            "neumann": loss_N,
            "D_mismatch": loss_D_mismatch,
            "anchor": loss_anchor,
            "det_J": loss_cons,
            "fold": loss_fold,
            "component_separation": loss_component_separation,
            "component_centroid": loss_component_centroid,
            "arc_length": loss_arc_length,
            "jacobian_identity": loss_jacobian_identity,
            "tangential_stretch_variance": loss_tangential_stretch_variance,
        }
        return total_loss, components, tensors
    return total_loss, components
