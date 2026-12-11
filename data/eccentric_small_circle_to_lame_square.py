import torch

from data.small_circle_to_lame_square import *
from utils.sampling import get_collocation_points_ls


INITIAL_CENTER = (0.3, 0.3)
INITIAL_RADIUS = 0.15
DOMAIN_CENTER = (0.5, 0.5)


def phi_free_initial(x):
    """Initial radius-0.15 circle in the lower-left region of the domain."""
    center = x.new_tensor(INITIAL_CENTER)
    return torch.norm(x - center, dim=1, keepdim=True) - INITIAL_RADIUS


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    free_center = INITIAL_CENTER if phi_free is phi_free_initial else DOMAIN_CENTER
    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=0.8,
        center=DOMAIN_CENTER,
        free_center=free_center,
        fixed_center=DOMAIN_CENTER,
    )


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
