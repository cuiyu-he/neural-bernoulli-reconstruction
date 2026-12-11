import torch

from data import circle_to_heart as base


R_FIXED = base.R_FIXED
CENTER = base.CENTER
SCALE = base.SCALE
CUSP_STRENGTH = base.CUSP_STRENGTH
PI = torch.pi

u_exact = base.u_exact
f_fn = base.f_fn
g_D_fn = base.g_D_fn
g_N_fn = base.g_N_fn
g_N_free_fn = base.g_N_free_fn
phi_free_target = base.phi_free_target
phi_free_initial = base.phi_free_initial
phi_fixed = base.phi_fixed
get_collocation_points = base.get_collocation_points
T_init_fn = base.T_init_fn


def _q2(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    return torch.sin(1.1 * PI * x + 0.35) * torch.cos(
        0.9 * PI * yy - 0.25
    )


def _q2_grad(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    a = 1.1 * PI
    b = 0.9 * PI
    q_x = a * torch.cos(a * x + 0.35) * torch.cos(b * yy - 0.25)
    q_y = -b * torch.sin(a * x + 0.35) * torch.sin(b * yy - 0.25)
    return q_x, q_y


def _q2_laplacian(y):
    a = 1.1 * PI
    b = 0.9 * PI
    return -(a**2 + b**2) * _q2(y)


def _radial_normals(y):
    return y / (torch.norm(y, dim=1, keepdim=True) + 1.0e-8)


def u_exact_1(y):
    return u_exact(y)


def f_fn_1(y):
    return f_fn(y)


def g_D_fn_1(y):
    return u_exact_1(y)


def g_N_fn_1(y):
    return g_N_fn(y)


def u_exact_2(y):
    return phi_free_target(y) * (1.0 + 0.5 * _q2(y))


def f_fn_2(y):
    phi = phi_free_target(y)
    phi_x, phi_y = base._heart_grad(y)
    q = _q2(y)
    q_x, q_y = _q2_grad(y)
    laplacian = (
        base._heart_laplacian(y) * (1.0 + 0.5 * q)
        + phi_x * q_x
        + phi_y * q_y
        + 0.5 * phi * _q2_laplacian(y)
    )
    return -laplacian


def g_D_fn_2(y):
    return u_exact_2(y)


def g_N_fn_2(y):
    phi = phi_free_target(y)
    phi_x, phi_y = base._heart_grad(y)
    q = _q2(y)
    q_x, q_y = _q2_grad(y)
    multiplier = 1.0 + 0.5 * q
    ux = phi_x * multiplier + 0.5 * phi * q_x
    uy = phi_y * multiplier + 0.5 * phi * q_y
    normal = _radial_normals(y)
    return ux * normal[:, 0:1] + uy * normal[:, 1:2]


def g_D_free_zero(y):
    return torch.zeros_like(y[:, 0:1])


g_N_fn_1.get_normals = _radial_normals
g_N_fn_2.get_normals = _radial_normals

u_exact_fns = [u_exact_1, u_exact_2]
f_fns = [f_fn_1, f_fn_2]
g_D_fns = [g_D_fn_1, g_D_fn_2]
g_N_fns = [g_N_fn_1, g_N_fn_2]

cases = [
    {
        "name": "base_heart",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "trigonometric_heart",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
]

phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
