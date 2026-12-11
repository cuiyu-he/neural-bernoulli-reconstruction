import torch

from utils.sampling import get_collocation_points_ls


R_FIXED = 3.0
CENTER = (0.0, 0.0)
INITIAL_RADIUS = 1.0
ROUNDING_EPSILON = 2.5e-3
SCALE = 5.0


def _profile_terms(z):
    base = z.square() + ROUNDING_EPSILON
    value = base.pow(1.0 / 3.0)
    first = (2.0 / 3.0) * z * base.pow(-2.0 / 3.0)
    second = (
        (2.0 / 3.0) * base.pow(-2.0 / 3.0)
        - (8.0 / 9.0) * z.square() * base.pow(-5.0 / 3.0)
    )
    return value, first, second


def _implicit_terms(y):
    x_value, x_first, x_second = _profile_terms(y[:, 0:1])
    y_value, y_first, y_second = _profile_terms(y[:, 1:2])
    level = (1.0 + ROUNDING_EPSILON) ** (1.0 / 3.0) + (
        ROUNDING_EPSILON ** (1.0 / 3.0)
    )
    phi = x_value + y_value - level
    return phi, x_first, y_first, x_second + y_second


def u_exact(y):
    phi, _, _, _ = _implicit_terms(y)
    return phi / SCALE


def phi_free_target(y):
    return u_exact(y)


def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - INITIAL_RADIUS


def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(
        phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=CENTER
    )


def T_init_fn(x):
    return x


def f_fn(y):
    _, _, _, laplacian = _implicit_terms(y)
    return -laplacian / SCALE


def g_D_fn(y):
    return u_exact(y)


def g_N_fn(y):
    _, phi_x, phi_y, _ = _implicit_terms(y)
    normal = y / (torch.norm(y, dim=1, keepdim=True) + 1.0e-8)
    return (phi_x * normal[:, 0:1] + phi_y * normal[:, 1:2]) / SCALE


def g_N_free_fn(y):
    _, phi_x, phi_y, _ = _implicit_terms(y)
    return torch.sqrt(phi_x.square() + phi_y.square() + 1.0e-8) / SCALE


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
