import torch

from data.square_to_astroid import *
from utils.sampling import get_collocation_points_ls


CENTER = (0.0, 0.0)
INITIAL_RADIUS = 1.0


def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - INITIAL_RADIUS


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(
        phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=CENTER
    )


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
