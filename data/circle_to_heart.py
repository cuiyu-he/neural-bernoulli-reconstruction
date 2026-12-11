import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

R_FIXED = 3.0
CENTER = (0.0, 0.0)
# Highly optimized scaling factor: gentle enough to provide powerful advection forces on the free boundary
# while keeping fixed boundary targets securely stable (~O(30)).
SCALE = 15.0
CUSP_STRENGTH = 4.0

def u_exact(y):
    """Exact PDE solution with deep upper and pointed lower cusps."""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    return (
        (xx**2 + yy**2 - 1.0) ** 3
        - CUSP_STRENGTH * xx**2 * yy**3
    ) / SCALE

def phi_free_target(x):
    """Target free boundary outline"""
    return u_exact(x)

def phi_free_initial(x):
    """Initial free boundary: Circle of radius r=1.0"""
    return torch.norm(x, dim=1, keepdim=True) - 1.0

def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=CENTER)

def T_init_fn(x):
    return x

def f_fn(y):
    """Exact RHS: f = -Laplacian(u_exact)"""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2

    lap_u = (
        12.0 * (r2 - 1.0) ** 2
        + 24.0 * r2 * (r2 - 1.0)
        - CUSP_STRENGTH * (2.0 * yy**3 + 6.0 * xx**2 * yy)
    )
    return -lap_u / SCALE

def g_D_fn(y):
    return u_exact(y)

def g_N_fn(y):
    """Neumann outer boundary condition computed analytically"""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2

    ux = 6.0 * xx * (r2 - 1.0) ** 2 - 2.0 * CUSP_STRENGTH * xx * yy**3
    uy = 6.0 * yy * (r2 - 1.0) ** 2 - 3.0 * CUSP_STRENGTH * xx**2 * yy**2
    nx = xx / R_FIXED
    ny = yy / R_FIXED
    return (ux * nx + uy * ny) / SCALE

def g_N_free_fn(y):
    """Target gradient magnitude |grad u| evaluated analytically"""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2

    ux = 6.0 * xx * (r2 - 1.0) ** 2 - 2.0 * CUSP_STRENGTH * xx * yy**3
    uy = 6.0 * yy * (r2 - 1.0) ** 2 - 3.0 * CUSP_STRENGTH * xx**2 * yy**2
    return torch.sqrt(ux**2 + uy**2 + 1e-8) / SCALE


def _heart_grad(y):
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2
    ux = 6.0 * xx * (r2 - 1.0) ** 2 - 2.0 * CUSP_STRENGTH * xx * yy**3
    uy = 6.0 * yy * (r2 - 1.0) ** 2 - 3.0 * CUSP_STRENGTH * xx**2 * yy**2
    return ux / SCALE, uy / SCALE


def _heart_laplacian(y):
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2
    lap_u = (
        12.0 * (r2 - 1.0) ** 2
        + 24.0 * r2 * (r2 - 1.0)
        - CUSP_STRENGTH * (2.0 * yy**3 + 6.0 * xx**2 * yy)
    )
    return lap_u / SCALE


def _radial_normals(y):
    return y / (torch.norm(y, dim=1, keepdim=True) + 1e-8)


def u_exact_1(y):
    return u_exact(y)


def f_fn_1(y):
    return f_fn(y)


def g_D_fn_1(y):
    return u_exact_1(y)


def g_N_fn_1(y):
    return g_N_fn(y)


def u_exact_2(y):
    x = y[:, 0:1]
    return phi_free_target(y) * (torch.cos(3.0 * x) + 2.0)


def f_fn_2(y):
    x = y[:, 0:1]
    phi = phi_free_target(y)
    phi_x, _ = _heart_grad(y)
    return (
        (torch.cos(3.0 * x) + 2.0) * f_fn(y)
        + 9.0 * phi * torch.cos(3.0 * x)
        + 6.0 * torch.sin(3.0 * x) * phi_x
    )


def g_D_fn_2(y):
    return u_exact_2(y)


def g_N_fn_2(y):
    x = y[:, 0:1]
    phi = phi_free_target(y)
    n = _radial_normals(y)
    return (
        (torch.cos(3.0 * x) + 2.0) * g_N_fn(y)
        - 3.0 * phi * torch.sin(3.0 * x) * n[:, 0:1]
    )


def u_exact_3(y):
    yy = y[:, 1:2]
    return phi_free_target(y) * (torch.sin(3.0 * yy) + 2.0)


def f_fn_3(y):
    yy = y[:, 1:2]
    phi = phi_free_target(y)
    _, phi_y = _heart_grad(y)
    return (
        (torch.sin(3.0 * yy) + 2.0) * f_fn(y)
        + 9.0 * phi * torch.sin(3.0 * yy)
        - 6.0 * torch.cos(3.0 * yy) * phi_y
    )


def g_D_fn_3(y):
    return u_exact_3(y)


def g_N_fn_3(y):
    yy = y[:, 1:2]
    phi = phi_free_target(y)
    n = _radial_normals(y)
    return (
        (torch.sin(3.0 * yy) + 2.0) * g_N_fn(y)
        + 3.0 * phi * torch.cos(3.0 * yy) * n[:, 1:2]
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
        "name": "base_heart",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "cosine_x_heart",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "sine_y_heart",
        "u_exact_fn": u_exact_3,
        "f_fn": f_fn_3,
        "g_D_fixed_fn": g_D_fn_3,
        "g_N_fixed_fn": g_N_fn_3,
        "g_D_free_fn": g_D_free_zero,
    },
]


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
