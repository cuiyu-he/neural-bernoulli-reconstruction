import torch

from utils.sampling import get_collocation_points_ls


R_FIXED = 2.3
CENTER = (0.0, 0.0)
INITIAL_CENTER = (0.25, 0.15)
INITIAL_RADIUS = 0.90
SCALE = 10.0

# Three times the approved unit-square curve, recentered at the origin.
A = 0.855
B = 0.765
C = 0.480


def _implicit_terms(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    normalized_y = yy / B
    shifted_x = (x - C * (1.0 - 2.0 * normalized_y**2)) / A

    phi = shifted_x**2 + normalized_y**2 - 1.0
    phi_x = 2.0 * shifted_x / A
    shifted_x_y = 4.0 * C * yy / (A * B**2)
    phi_y = 2.0 * shifted_x * shifted_x_y + 2.0 * yy / B**2
    laplacian = (
        2.0 / A**2
        + 2.0 * shifted_x_y**2
        + 8.0 * C * shifted_x / (A * B**2)
        + 2.0 / B**2
    )
    return phi, phi_x, phi_y, laplacian


def u_exact(y):
    phi, _, _, _ = _implicit_terms(y)
    return phi / SCALE


def phi_free_target(y):
    return u_exact(y)


def phi_free_initial(x):
    center = x.new_tensor(INITIAL_CENTER)
    return torch.norm(x - center, dim=1, keepdim=True) - INITIAL_RADIUS


def phi_fixed(x):
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(
        phi_free, phi_fixed, n_int, n_bnd, r_max=2.6, center=CENTER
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
    return (phi_x * normals[:, 0:1] + phi_y * normals[:, 1:2]) / SCALE


def g_N_free_fn(y):
    _, phi_x, phi_y, _ = _implicit_terms(y)
    return torch.sqrt(phi_x**2 + phi_y**2 + 1.0e-8) / SCALE


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
