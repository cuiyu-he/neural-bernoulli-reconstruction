import torch

from utils.sampling import get_collocation_points_ls


R_FIXED = 2.3
CENTER = (0.0, 0.0)
SCALE = 10.0

X_SCALE = 0.85
Y_SCALE = 1.15
ASYMMETRY = 0.45


def _implicit_terms(y):
    x = y[:, 0:1]
    normalized_y = y[:, 1:2] / Y_SCALE
    width_factor = 1.0 + ASYMMETRY * normalized_y

    phi = (
        x**2 / X_SCALE**2
        + width_factor**2 * (normalized_y**2 - 1.0)
    )
    phi_x = 2.0 * x / X_SCALE**2
    phi_y = (
        2.0
        * ASYMMETRY
        * width_factor
        * (normalized_y**2 - 1.0)
        + 2.0 * normalized_y * width_factor**2
    ) / Y_SCALE
    phi_xx = torch.full_like(x, 2.0 / X_SCALE**2)
    phi_yy = (
        2.0 * ASYMMETRY**2 * (normalized_y**2 - 1.0)
        + 8.0 * ASYMMETRY * normalized_y * width_factor
        + 2.0 * width_factor**2
    ) / Y_SCALE**2
    return phi, phi_x, phi_y, phi_xx + phi_yy


def u_exact(y):
    """Manufactured solution whose zero set is the convex waterdrop."""
    phi, _, _, _ = _implicit_terms(y)
    return phi / SCALE


def phi_free_target(y):
    return u_exact(y)


def phi_free_initial(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0


def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=2.6,
        center=CENTER,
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
    normals = y / (torch.norm(y, dim=1, keepdim=True) + 1.0e-8)
    return (
        phi_x * normals[:, 0:1] + phi_y * normals[:, 1:2]
    ) / SCALE


def g_N_free_fn(y):
    _, phi_x, phi_y, _ = _implicit_terms(y)
    return torch.sqrt(phi_x**2 + phi_y**2 + 1.0e-8) / SCALE


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
