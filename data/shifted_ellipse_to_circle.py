"""Recover the unit circle from an ellipse centered at (0.5, 0.5)."""
import torch

from data.ellipse_to_circle import phi_free_target, phi_fixed, f_fn, g_D_fn, g_N_fn, g_N_free_fn
from utils.sampling import get_collocation_points_ls

INITIAL_CENTER = (0.5, 0.5)
INITIAL_AXES = (1.5, 1.0)


def phi_free_initial(x):
    centered = x - x.new_tensor(INITIAL_CENTER)
    axes = x.new_tensor(INITIAL_AXES)
    return torch.norm(centered / axes, dim=1, keepdim=True) - 1.0


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    free_center = INITIAL_CENTER if phi_free is phi_free_initial else (0.0, 0.0)
    return get_collocation_points_ls(
        phi_free, phi_fixed, n_int, n_bnd, r_max=4.0,
        free_center=free_center, fixed_center=(0.0, 0.0),
    )


def T_init_fn(x):
    return x


def u_exact(x):
    return torch.sum(x.square(), dim=1, keepdim=True) - 1.0


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
