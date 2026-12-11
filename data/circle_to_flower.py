import torch

from data.ellipse_to_flower import *

INITIAL_CENTER = (-0.5, -0.5)


def phi_free_initial(x):
    """Initial free boundary: shifted unit circle."""
    center = x.new_tensor(INITIAL_CENTER)
    return torch.norm(x - center, dim=1, keepdim=True) - 1.0


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed, center=(0.0, 0.0)):
    free_center = INITIAL_CENTER if phi_free is phi_free_initial else (0.0, 0.0)
    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=3.5,
        center=center,
        free_center=free_center,
        fixed_center=(0.0, 0.0),
    )


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
