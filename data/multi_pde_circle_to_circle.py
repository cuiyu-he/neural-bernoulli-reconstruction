import torch

from utils.sampling import get_collocation_points_ls


A_TRIG = torch.pi / 3.0


def phi_free_target(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0


def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - 0.6


def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - 3.0


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=4.0)


def T_init_fn(x):
    return x


def u_exact_radial(y):
    r2 = y[:, 0:1] ** 2 + y[:, 1:2] ** 2
    return r2 - 1.0


def f_radial(y):
    return -4.0 * torch.ones_like(y[:, 0:1])


def g_D_fixed_radial(y):
    return 8.0 * torch.ones_like(y[:, 0:1])


def g_N_fixed_radial(y):
    return 6.0 * torch.ones_like(y[:, 0:1])


def g_D_free_zero(y):
    return torch.zeros_like(y[:, 0:1])


def _mixed_trig_factor(y):
    return torch.sin(A_TRIG * y[:, 0:1]) * torch.cos(A_TRIG * y[:, 1:2])


def _mixed_trig_x_term(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    return x * torch.cos(A_TRIG * x) * torch.cos(A_TRIG * yy) - yy * torch.sin(A_TRIG * x) * torch.sin(A_TRIG * yy)


def u_exact_mixed_trig(y):
    r2 = y[:, 0:1] ** 2 + y[:, 1:2] ** 2
    return (r2 - 1.0) * _mixed_trig_factor(y)


def f_mixed_trig(y):
    r2 = y[:, 0:1] ** 2 + y[:, 1:2] ** 2
    factor = _mixed_trig_factor(y)
    x_term = _mixed_trig_x_term(y)
    laplacian = 4.0 * factor + 4.0 * A_TRIG * x_term - 2.0 * A_TRIG**2 * (r2 - 1.0) * factor
    return -laplacian


def g_D_fixed_mixed_trig(y):
    return 8.0 * _mixed_trig_factor(y)


def g_N_fixed_mixed_trig(y):
    factor = _mixed_trig_factor(y)
    x_term = _mixed_trig_x_term(y)
    return 6.0 * factor + (8.0 * A_TRIG / 3.0) * x_term


cases = [
    {
        "name": "radial_quadratic",
        "u_exact_fn": u_exact_radial,
        "f_fn": f_radial,
        "g_D_fixed_fn": g_D_fixed_radial,
        "g_N_fixed_fn": g_N_fixed_radial,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "mixed_trigonometric",
        "u_exact_fn": u_exact_mixed_trig,
        "f_fn": f_mixed_trig,
        "g_D_fixed_fn": g_D_fixed_mixed_trig,
        "g_N_fixed_fn": g_N_fixed_mixed_trig,
        "g_D_free_fn": g_D_free_zero,
    },
]


u_exact = u_exact_radial
f_fn = f_radial
g_D_fn = g_D_fixed_radial
g_N_fn = g_N_fixed_radial
phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
