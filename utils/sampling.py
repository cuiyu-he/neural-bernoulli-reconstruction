import torch


def find_boundary_points_3d(
    phi_fn,
    n_points,
    r_range=(0.01, 5.0),
    center=(0.0, 0.0, 0.0),
):
    """Find a star-shaped 3D level-set boundary using equal-area rays."""
    center_t = torch.as_tensor(center, dtype=torch.get_default_dtype()).view(1, 3)
    indices = torch.arange(n_points, dtype=center_t.dtype).view(-1, 1)
    z = 1.0 - 2.0 * (indices + 0.5) / n_points
    azimuth_shift = torch.rand((), dtype=center_t.dtype) * (2.0 * torch.pi)
    azimuth = indices * (torch.pi * (3.0 - torch.sqrt(torch.tensor(5.0))))
    azimuth = azimuth + azimuth_shift
    radial = torch.sqrt(torch.clamp_min(1.0 - z.square(), 0.0))
    directions = torch.cat(
        (radial * torch.cos(azimuth), radial * torch.sin(azimuth), z), dim=1
    )

    r_min = torch.full((n_points, 1), float(r_range[0]), dtype=center_t.dtype)
    r_max = torch.full((n_points, 1), float(r_range[1]), dtype=center_t.dtype)
    value_min = phi_fn(center_t + r_min * directions)
    value_max = phi_fn(center_t + r_max * directions)
    if torch.any(torch.sign(value_min) == torch.sign(value_max)):
        raise ValueError("Each 3D boundary ray must bracket a level-set root")

    for _ in range(25):
        r_mid = 0.5 * (r_min + r_max)
        value_mid = phi_fn(center_t + r_mid * directions)
        same_side = torch.sign(value_mid) == torch.sign(value_min)
        r_min = torch.where(same_side, r_mid, r_min)
        r_max = torch.where(same_side, r_max, r_mid)

    return center_t + 0.5 * (r_min + r_max) * directions


def get_collocation_points_ls_3d(
    phi_free,
    phi_fixed,
    n_int,
    n_bnd,
    r_max=5.0,
    center=(0.0, 0.0, 0.0),
    free_center=None,
    fixed_center=None,
):
    """Sample a 3D shell between star-shaped free and fixed boundaries."""
    free_center = center if free_center is None else free_center
    fixed_center = center if fixed_center is None else fixed_center
    x_free = find_boundary_points_3d(phi_free, n_bnd, center=free_center)
    x_fixed = find_boundary_points_3d(phi_fixed, n_bnd, center=fixed_center)

    center_t = torch.as_tensor(center, dtype=torch.get_default_dtype()).view(1, 3)
    accepted = []
    accepted_count = 0
    for _ in range(100):
        if accepted_count >= n_int:
            break
        batch_size = max(256, 8 * (n_int - accepted_count))
        candidates = center_t + (
            torch.rand(batch_size, 3, dtype=center_t.dtype) * 2.0 - 1.0
        ) * r_max
        mask = (phi_free(candidates) > 0) & (phi_fixed(candidates) < 0)
        selected = candidates[mask.flatten()]
        accepted.append(selected)
        accepted_count += selected.shape[0]
    if accepted_count < n_int:
        raise RuntimeError("Unable to sample enough points in the 3D domain")

    x_int = torch.cat(accepted, dim=0)[:n_int]
    return x_int, x_free, x_fixed

def find_boundary_points(phi_fn, n_points, r_range=[0.01, 5.0], center=(0.0, 0.0)):
    """
    Finds points where phi(x) = 0 using rays and bisection.
    center: The point from which rays are cast (should be inside the shape).
    """
    center_t = torch.tensor(center).view(1, 2)
    random_shift = torch.rand(1).item() * (2 * torch.pi / n_points)
    theta = (
        torch.linspace(0, 2 * torch.pi, n_points + 1)[:-1] + random_shift
    ).view(-1, 1)
    directions = torch.cat([torch.cos(theta), torch.sin(theta)], dim=1)
    
    r_min = torch.ones((n_points, 1)) * r_range[0]
    r_max = torch.ones((n_points, 1)) * r_range[1]
    
    for _ in range(15):
        r_mid = (r_min + r_max) / 2.0
        pts = center_t + r_mid * directions # Offset from center
        val = phi_fn(pts)
        
        # We assume phi < 0 inside and phi > 0 outside (relative to the boundary)
        # Note: If phi is defined as (1 - distance), then phi > 0 is inside.
        # find_boundary_points needs to handle both. We'll use the sign change.
        
        # Test sign at r_min
        val_min = phi_fn(center_t + r_min * directions)
        
        mask = (torch.sign(val) == torch.sign(val_min))
        r_min = torch.where(mask, r_mid, r_min)
        r_max = torch.where(~mask, r_mid, r_max)
        
    return center_t + r_mid * directions

def get_collocation_points_ls(
    phi_free,
    phi_fixed,
    n_int,
    n_bnd,
    r_max=5.0,
    center=(0.0, 0.0),
    free_center=None,
    fixed_center=None,
):
    """
    Generates points based on two level set functions centered at 'center'.
    """
    # Boundary ray origins may differ for shifted free and fixed boundaries.
    free_center = center if free_center is None else free_center
    fixed_center = center if fixed_center is None else fixed_center
    x_free = find_boundary_points(phi_free, n_bnd, center=free_center)
    x_fixed = find_boundary_points(phi_fixed, n_bnd, center=fixed_center)
    
    # 2. Interior points (Rejection sampling)
    # Sample in a box around center
    center_t = torch.tensor(center).view(1, 2)
    x_rand = center_t + (torch.rand(n_int * 5, 2) * 2 - 1) * r_max
    
    val_free = phi_free(x_rand)
    val_fixed = phi_fixed(x_rand)
    
    # Logic: Keep points where phi_free and phi_fixed have different signs 
    # (assuming one is positive inside and other is negative inside, or similar)
    # Most robust: points that are "inside" fixed and "outside" free
    # In your case, phi_free_initial > 0 is outside circle, phi_fixed < 0 is inside square.
    mask = (val_free > 0) & (val_fixed < 0)
    x_int = x_rand[mask.flatten()][:n_int]
    
    return x_int, x_free, x_fixed
