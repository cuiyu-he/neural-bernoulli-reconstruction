import torch

from utils.sampling import get_collocation_points_ls_3d


SPATIAL_DIM = 3
INITIAL_RADIUS = 0.6
TARGET_RADIUS = 1.0
FIXED_RADIUS = 3.0
CENTER = (0.0, 0.0, 0.0)


def phi_free_target(x):
    return torch.norm(x, dim=1, keepdim=True) - TARGET_RADIUS


def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - INITIAL_RADIUS


def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - FIXED_RADIUS


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed_fn):
    return get_collocation_points_ls_3d(
        phi_free,
        phi_fixed_fn,
        n_int,
        n_bnd,
        r_max=FIXED_RADIUS,
        center=CENTER,
    )


def T_init_fn(x):
    return x


def u_exact(x):
    return torch.sum(x.square(), dim=1, keepdim=True) - TARGET_RADIUS**2


def f_fn(x):
    return -6.0 * torch.ones_like(x[:, :1])


def g_D_fn(x):
    value = FIXED_RADIUS**2 - TARGET_RADIUS**2
    return value * torch.ones_like(x[:, :1])


def g_N_fn(x):
    return (2.0 * FIXED_RADIUS) * torch.ones_like(x[:, :1])


def g_N_free_fn(x):
    return (2.0 * TARGET_RADIUS) * torch.ones_like(x[:, :1])


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
