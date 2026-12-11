import torch

from utils.sampling import get_collocation_points_ls


R_FIXED = 3.0
CENTER = (0.0, 0.0)
SCALE = 15.0

RADIAL_OFFSET = 1.35
X_SCALE = 0.8
Y_SCALE = 0.72
UPPER_FACTOR = 2.8
ASYMMETRY = 1.9
TRANSITION_SHARPNESS = 3.0


def _vertical_map(y0):
    return (
        Y_SCALE
        * y0
        * (
            UPPER_FACTOR
            - ASYMMETRY * torch.tanh(TRANSITION_SHARPNESS * y0)
        )
    )


def _vertical_map_derivatives(y0):
    tanh = torch.tanh(TRANSITION_SHARPNESS * y0)
    sech2 = 1.0 - tanh**2
    first = Y_SCALE * (
        UPPER_FACTOR
        - ASYMMETRY * tanh
        - ASYMMETRY * TRANSITION_SHARPNESS * y0 * sech2
    )
    second = Y_SCALE * (
        -2.0 * ASYMMETRY * TRANSITION_SHARPNESS * sech2
        + 2.0
        * ASYMMETRY
        * TRANSITION_SHARPNESS**2
        * y0
        * sech2
        * tanh
    )
    return first, second


def _inverse_vertical_map(y):
    positive_slope = Y_SCALE * (UPPER_FACTOR - ASYMMETRY)
    negative_slope = Y_SCALE * (UPPER_FACTOR + ASYMMETRY)
    y0 = torch.where(y >= 0.0, y / positive_slope, y / negative_slope)
    for _ in range(12):
        first, _ = _vertical_map_derivatives(y0)
        y0 = y0 - (_vertical_map(y0) - y) / torch.clamp(first, min=1.0e-6)
    return y0


def _implicit_terms(y):
    x = y[:, 0:1] / X_SCALE
    y0 = _inverse_vertical_map(y[:, 1:2])
    radius_squared = x**2 + y0**2
    q = radius_squared - y0
    phi = q**2 - RADIAL_OFFSET**2 * radius_squared

    phi_x = (4.0 * x * q - 2.0 * RADIAL_OFFSET**2 * x) / X_SCALE
    phi_y0 = 2.0 * q * (2.0 * y0 - 1.0) - 2.0 * RADIAL_OFFSET**2 * y0
    phi_xx = (
        8.0 * x**2 + 4.0 * q - 2.0 * RADIAL_OFFSET**2
    ) / X_SCALE**2
    phi_y0y0 = (
        2.0 * (2.0 * y0 - 1.0) ** 2
        + 4.0 * q
        - 2.0 * RADIAL_OFFSET**2
    )

    map_first, map_second = _vertical_map_derivatives(y0)
    y0_y = 1.0 / map_first
    y0_yy = -map_second / map_first**3
    phi_y = phi_y0 * y0_y
    laplacian = phi_xx + phi_y0y0 * y0_y**2 + phi_y0 * y0_yy
    return phi, phi_x, phi_y, laplacian


def u_exact(y):
    """Manufactured solution whose zero set is the smooth deep-tip target."""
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
        r_max=3.5,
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


def _radial_normals(y):
    return y / (torch.norm(y, dim=1, keepdim=True) + 1.0e-8)


def _solution_grad(y):
    _, phi_x, phi_y, _ = _implicit_terms(y)
    return phi_x / SCALE, phi_y / SCALE


def u_exact_1(y):
    return u_exact(y)


def f_fn_1(y):
    return f_fn(y)


def g_D_fn_1(y):
    return g_D_fn(y)


def g_N_fn_1(y):
    return g_N_fn(y)


def u_exact_2(y):
    x = y[:, 0:1]
    return u_exact(y) * (torch.cos(3.0 * x) + 2.0)


def f_fn_2(y):
    x = y[:, 0:1]
    base = u_exact(y)
    base_x, _ = _solution_grad(y)
    return (
        (torch.cos(3.0 * x) + 2.0) * f_fn(y)
        + 9.0 * base * torch.cos(3.0 * x)
        + 6.0 * torch.sin(3.0 * x) * base_x
    )


def g_D_fn_2(y):
    return u_exact_2(y)


def g_N_fn_2(y):
    x = y[:, 0:1]
    base = u_exact(y)
    normals = _radial_normals(y)
    return (
        (torch.cos(3.0 * x) + 2.0) * g_N_fn(y)
        - 3.0 * base * torch.sin(3.0 * x) * normals[:, 0:1]
    )


def u_exact_3(y):
    yy = y[:, 1:2]
    return u_exact(y) * (torch.sin(3.0 * yy) + 2.0)


def f_fn_3(y):
    yy = y[:, 1:2]
    base = u_exact(y)
    _, base_y = _solution_grad(y)
    return (
        (torch.sin(3.0 * yy) + 2.0) * f_fn(y)
        + 9.0 * base * torch.sin(3.0 * yy)
        - 6.0 * torch.cos(3.0 * yy) * base_y
    )


def g_D_fn_3(y):
    return u_exact_3(y)


def g_N_fn_3(y):
    yy = y[:, 1:2]
    base = u_exact(y)
    normals = _radial_normals(y)
    return (
        (torch.sin(3.0 * yy) + 2.0) * g_N_fn(y)
        + 3.0 * base * torch.cos(3.0 * yy) * normals[:, 1:2]
    )


def g_D_free_zero(y):
    return torch.zeros_like(y[:, 0:1])


g_N_fn_1.get_normals = _radial_normals
g_N_fn_2.get_normals = _radial_normals
g_N_fn_3.get_normals = _radial_normals

u_exact_fns = [u_exact_1, u_exact_2, u_exact_3]
f_fns = [f_fn_1, f_fn_2, f_fn_3]
g_D_fns = [g_D_fn_1, g_D_fn_2, g_D_fn_3]
g_N_fns = [g_N_fn_1, g_N_fn_2, g_N_fn_3]

cases = [
    {
        "name": "base_cardioid",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "cosine_x_cardioid",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "sine_y_cardioid",
        "u_exact_fn": u_exact_3,
        "f_fn": f_fn_3,
        "g_D_fixed_fn": g_D_fn_3,
        "g_N_fixed_fn": g_N_fn_3,
        "g_D_free_fn": g_D_free_zero,
    },
]


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
