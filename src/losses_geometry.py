import torch

from utils.math_utils import compute_jacobian, compute_jacobian_det


REGULARIZATION_KEYS = (
    "anchor",
    "det_J",
    "fold",
    "component_separation",
    "component_centroid",
    "arc_length",
    "jacobian_identity",
    "tangential_stretch_variance",
)


def _tangential_principal_stretches(mapping_jacobian, normal):
    """Return the ``d - 1`` principal stretches tangent to a level set."""
    dimension = mapping_jacobian.shape[-1]
    identity = torch.eye(
        dimension,
        device=mapping_jacobian.device,
        dtype=mapping_jacobian.dtype,
    ).unsqueeze(0)
    projector = identity - normal.unsqueeze(-1) * normal.unsqueeze(-2)
    right_cauchy_green = mapping_jacobian.transpose(1, 2) @ mapping_jacobian
    tangential_metric = projector @ right_cauchy_green @ projector
    squared_stretches = torch.linalg.eigvalsh(tangential_metric)[..., 1:]
    return torch.sqrt(torch.clamp_min(squared_stretches, 0.0) + 1.0e-12)


def geometry_regularization(
    T_theta,
    x_int,
    x_free,
    x_fixed,
    weights,
    phi_free_fn=None,
    y_int=None,
    y_free=None,
    y_fixed=None,
    det_jacobian=None,
):
    """Return the mapping regularizers shared by legacy and adjoint losses."""
    y_int = T_theta(x_int) if y_int is None else y_int
    y_free = T_theta(x_free) if y_free is None else y_free
    y_fixed = T_theta(x_fixed) if y_fixed is None else y_fixed
    det_jacobian = (
        compute_jacobian_det(y_int, x_int)
        if det_jacobian is None
        else det_jacobian
    )

    loss_anchor = torch.mean((y_fixed - x_fixed).square())
    loss_det_jacobian = torch.mean((det_jacobian - 1.0).square())
    fold_epsilon = float(weights.get("fold_epsilon", 0.1))
    loss_fold = torch.mean(
        torch.relu(fold_epsilon - det_jacobian).square()
    )

    zero = torch.zeros((), device=x_free.device, dtype=x_free.dtype)
    loss_component_separation = zero
    loss_component_centroid = zero
    n_free_components = int(weights.get("n_free_components", 1))
    if n_free_components > 1:
        reference_components = torch.chunk(x_free, n_free_components, dim=0)
        mapped_components = torch.chunk(y_free, n_free_components, dim=0)
        loss_component_centroid = torch.stack(
            [
                torch.sum(
                    (mapped.mean(dim=0) - reference.mean(dim=0)).square()
                )
                for reference, mapped in zip(
                    reference_components, mapped_components
                )
            ]
        ).mean()
        separation_ratio = float(weights.get("component_separation_ratio", 0.7))
        separation_terms = []
        for first in range(n_free_components):
            reference_first = reference_components[first].mean(dim=0)
            mapped_first = mapped_components[first].mean(dim=0)
            for second in range(first + 1, n_free_components):
                reference_distance = torch.norm(
                    reference_first
                    - reference_components[second].mean(dim=0)
                ).detach()
                mapped_distance = torch.norm(
                    mapped_first - mapped_components[second].mean(dim=0)
                )
                separation_terms.append(
                    torch.relu(
                        separation_ratio * reference_distance - mapped_distance
                    ).square()
                )
        if separation_terms:
            loss_component_separation = torch.stack(separation_terms).mean()

    loss_tangential_stretch_variance = zero
    loss_arc_length = zero
    if phi_free_fn is not None and (
        weights.get("tangential_stretch_variance", 0.0) > 0.0
        or weights.get("arc_length", 0.0) > 0.0
    ):
        phi = phi_free_fn(x_free)
        grad_phi = torch.autograd.grad(
            phi,
            x_free,
            grad_outputs=torch.ones_like(phi),
            create_graph=True,
            retain_graph=True,
        )[0]
        normal = grad_phi / (
            torch.norm(grad_phi, dim=1, keepdim=True) + 1.0e-8
        )
        mapping_jacobian = compute_jacobian(y_free, x_free)
        tangential_stretches = _tangential_principal_stretches(
            mapping_jacobian, normal
        )
        stretch_power = float(
            weights.get("tangential_stretch_variance_power", 1.0)
        )
        loss_tangential_stretch_variance = torch.var(
            tangential_stretches**stretch_power, unbiased=False
        )
        # In 2-D this is the former arc-length-density penalty. In 3-D it
        # penalizes departures from unit stretch in both tangent directions.
        loss_arc_length = torch.mean(
            (tangential_stretches - 1.0).square()
        )

    mapping_jacobian = compute_jacobian(y_int, x_int)
    identity = torch.eye(
        mapping_jacobian.shape[-1],
        device=y_int.device,
        dtype=y_int.dtype,
    ).unsqueeze(0)
    loss_jacobian_identity = torch.mean(
        torch.sum((mapping_jacobian - identity).square(), dim=(1, 2))
    )

    tensors = {
        "anchor": loss_anchor,
        "det_J": loss_det_jacobian,
        "fold": loss_fold,
        "component_separation": loss_component_separation,
        "component_centroid": loss_component_centroid,
        "arc_length": loss_arc_length,
        "jacobian_identity": loss_jacobian_identity,
        "tangential_stretch_variance": loss_tangential_stretch_variance,
    }
    total = sum(weights.get(key, 0.0) * tensors[key] for key in REGULARIZATION_KEYS)
    return total, tensors, det_jacobian.detach().min().item()
