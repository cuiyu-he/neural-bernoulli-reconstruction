import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

# Target Flower Parameters
R0 = 1.0
C = 0.3
K = 5.0
R_FIXED = 3.0

# Initial Ellipse Parameters
A_INIT = 1.4
B_INIT = 0.8

def phi_free_target(x):
    """Target free boundary: 5-Petal Flower"""
    theta = torch.atan2(x[:, 1:2], x[:, 0:1])
    r = torch.norm(x, dim=1, keepdim=True)
    r_flower = R0 + C * torch.cos(K * theta)
    return r - r_flower

def phi_free_initial(x):
    """Initial free boundary: Ellipse"""
    return torch.sqrt((x[:, 0:1] / A_INIT)**2 + (x[:, 1:2] / B_INIT)**2) - 1.0

def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed,center=(0.0,0.0)):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=center)

def T_init_fn(x):
    return x

def u_exact(y):
    """Exact target PDE solution whose zero level-set is the flower"""
    theta = torch.atan2(y[:, 1:2], y[:, 0:1])
    r = torch.norm(y, dim=1, keepdim=True)
    return r - (R0 + C * torch.cos(K * theta))

def f_fn(y):
    """Exact RHS: f = -Laplacian(u_exact)
    Laplacian(u) = 1/r + c * k^2 * cos(k*theta) / r^2
    """
    theta = torch.atan2(y[:, 1:2], y[:, 0:1])
    r = torch.norm(y, dim=1, keepdim=True) + 1e-8
    laplacian = 1.0 / r + (C * (K**2) * torch.cos(K * theta)) / (r**2)
    return -laplacian

def g_D_fn(y):
    """Dirichlet outer boundary condition at r=3.0"""
    return u_exact(y)

def g_N_fn(y):
    """Neumann outer boundary condition: grad(u) . n at r=3.0
    Since outer boundary is a circle, n = e_r, so grad(u).n = du/dr = 1.0
    """
    return torch.ones_like(y[:, 0:1])

def g_N_free_fn(y):
    """Target gradient magnitude |grad u| on the free boundary
    |grad u| = sqrt((du/dr)^2 + (1/r * du/dtheta)^2)
             = sqrt(1.0 + (c * k * sin(k*theta) / r)^2)
    """
    theta = torch.atan2(y[:, 1:2], y[:, 0:1])
    r = torch.norm(y, dim=1, keepdim=True) + 1e-8
    dtheta_term = (C * K * torch.sin(K * theta)) / r
    return torch.sqrt(1.0 + dtheta_term**2)


def _flower_grad(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    theta = torch.atan2(yy, x)
    r = torch.norm(y, dim=1, keepdim=True) + 1e-8
    theta_coeff = C * K * torch.sin(K * theta)
    phi_x = x / r - theta_coeff * yy / (r**2)
    phi_y = yy / r + theta_coeff * x / (r**2)
    return phi_x, phi_y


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
    phi_x, phi_y = _flower_grad(y)
    multiplier = torch.cos(3.0 * x) + 2.0
    return (
        multiplier * f_fn_1(y)
        + 9.0 * phi * torch.cos(3.0 * x)
        + 6.0 * torch.sin(3.0 * x) * phi_x
    )


def g_D_fn_2(y):
    return u_exact_2(y)


def g_N_fn_2(y):
    x = y[:, 0:1]
    r = torch.norm(y, dim=1, keepdim=True) + 1e-8
    phi = phi_free_target(y)
    return (
        torch.cos(3.0 * x)
        + 2.0
        - 3.0 * phi * torch.sin(3.0 * x) * x / r
    )


def u_exact_3(y):
    yy = y[:, 1:2]
    return phi_free_target(y) * (torch.sin(3.0 * yy) + 2.0)


def f_fn_3(y):
    yy = y[:, 1:2]
    phi = phi_free_target(y)
    _, phi_y = _flower_grad(y)
    multiplier = torch.sin(3.0 * yy) + 2.0
    return (
        multiplier * f_fn_1(y)
        + 9.0 * phi * torch.sin(3.0 * yy)
        - 6.0 * torch.cos(3.0 * yy) * phi_y
    )


def g_D_fn_3(y):
    return u_exact_3(y)


def g_N_fn_3(y):
    yy = y[:, 1:2]
    r = torch.norm(y, dim=1, keepdim=True) + 1e-8
    phi = phi_free_target(y)
    return (
        torch.sin(3.0 * yy)
        + 2.0
        + 3.0 * phi * torch.cos(3.0 * yy) * yy / r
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
        "name": "base_flower",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "cosine_x_flower",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "sine_y_flower",
        "u_exact_fn": u_exact_3,
        "f_fn": f_fn_3,
        "g_D_fixed_fn": g_D_fn_3,
        "g_N_fixed_fn": g_N_fn_3,
        "g_D_free_fn": g_D_free_zero,
    },
]


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
