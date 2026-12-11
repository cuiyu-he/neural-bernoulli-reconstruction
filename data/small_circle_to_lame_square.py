import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

N_EXP = 4
LAME_COEFFICIENT = 81.0
SCALE = 100.0 # Normalization factor
PI = torch.pi

def phi_free_target(x):
    """Target Lamé square centered at (0.5, 0.5), with half-size 1/3."""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    return 1.0 - LAME_COEFFICIENT * (xx**N_EXP + yy**N_EXP)

def phi_free_initial(x):
    """Initial small circle centered at (0.5, 0.5)"""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    r = torch.sqrt(xx**2 + yy**2)
    return r - 0.15 # Balanced radius to force expansion without explosion

def phi_fixed(x):
    """Outer square [0, 1]^2 centered at (0.5, 0.5)"""
    xx = x[:, 0:1] - 0.5
    yy = x[:, 1:2] - 0.5
    val = torch.max(torch.abs(xx), torch.abs(yy)) - 0.5
    return val

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=0.8,
        center=(0.5, 0.5)
    )

def T_init_fn(x):
    return x

def get_square_normals(y):
    """Compute outward normals via gradient of phi_fixed (differentiable, no thresholding)."""
    y_leaf = y.detach().requires_grad_(True)
    phi_val = phi_fixed(y_leaf)
    grad_phi = torch.autograd.grad(phi_val.sum(), y_leaf, create_graph=False)[0]
    n = grad_phi / (torch.norm(grad_phi, dim=1, keepdim=True) + 1e-8)
    return n.detach()

def _target_factor(y):
    xx = y[:, 0:1] - 0.5
    yy = y[:, 1:2] - 0.5
    return 1.0 - LAME_COEFFICIENT * (xx**N_EXP + yy**N_EXP)


def _target_factor_grad(y):
    xx = y[:, 0:1] - 0.5
    yy = y[:, 1:2] - 0.5
    phi_x = -LAME_COEFFICIENT * N_EXP * xx**(N_EXP - 1)
    phi_y = -LAME_COEFFICIENT * N_EXP * yy**(N_EXP - 1)
    return phi_x, phi_y


def _target_factor_laplacian(y):
    xx = y[:, 0:1] - 0.5
    yy = y[:, 1:2] - 0.5
    return -LAME_COEFFICIENT * N_EXP * (N_EXP - 1) * (xx**2 + yy**2)


def _q2(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    return torch.sin(1.3 * PI * x + 0.2) * torch.cos(0.7 * PI * yy - 0.1)


def _q2_grad(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    a = 1.3 * PI
    b = 0.7 * PI
    q_x = a * torch.cos(a * x + 0.2) * torch.cos(b * yy - 0.1)
    q_y = -b * torch.sin(a * x + 0.2) * torch.sin(b * yy - 0.1)
    return q_x, q_y


def _q2_laplacian(y):
    a = 1.3 * PI
    b = 0.7 * PI
    return -(a**2 + b**2) * _q2(y)


# Multiple PDE datasets for stabilizing the shared free boundary.
# Each case has u_k = phi_free_target * q_k / SCALE, so all cases satisfy
# the same free-boundary Dirichlet condition u_k = 0 on phi_free_target = 0.

def u_exact_1(y):
    return _target_factor(y) / SCALE

def f_fn_1(y):
    return -_target_factor_laplacian(y) / SCALE

def g_D_fn_1(y):
    return u_exact_1(y)

def g_N_fn_1(y):
    phi_x, phi_y = _target_factor_grad(y)
    ux = phi_x / SCALE
    uy = phi_y / SCALE
    n = get_square_normals(y)
    return ux * n[:, 0:1] + uy * n[:, 1:2]


def u_exact_2(y):
    return _target_factor(y) * _q2(y) / SCALE

def f_fn_2(y):
    phi = _target_factor(y)
    phi_x, phi_y = _target_factor_grad(y)
    q = _q2(y)
    q_x, q_y = _q2_grad(y)
    laplacian = _target_factor_laplacian(y) * q + 2.0 * (phi_x * q_x + phi_y * q_y) + phi * _q2_laplacian(y)
    return -laplacian / SCALE

def g_D_fn_2(y):
    return u_exact_2(y)

def g_N_fn_2(y):
    phi = _target_factor(y)
    phi_x, phi_y = _target_factor_grad(y)
    q = _q2(y)
    q_x, q_y = _q2_grad(y)
    ux = (phi_x * q + phi * q_x) / SCALE
    uy = (phi_y * q + phi * q_y) / SCALE
    n = get_square_normals(y)
    return ux * n[:, 0:1] + uy * n[:, 1:2]


# Future stronger horses, intentionally disabled for now:
# q3 = cos(2*pi*x) * sin(pi*y)
# q4 = exp(-10*((x - 0.7)**2 + (y - 0.3)**2))

# Expose standard interfaces referencing the first dataset for backwards compatibility
u_exact = u_exact_1
f_fn = f_fn_1
g_D_fn = g_D_fn_1
g_N_fn = g_N_fn_1
g_N_fn.get_normals = get_square_normals

# Lists for multi-dataset loading
u_exact_fns = [u_exact_1, u_exact_2]
f_fns = [f_fn_1, f_fn_2]
g_D_fns = [g_D_fn_1, g_D_fn_2]
g_N_fns = [g_N_fn_1, g_N_fn_2]

for fn in g_N_fns:
    fn.get_normals = get_square_normals


def g_D_free_zero(y):
    return torch.zeros_like(y[:, 0:1])


cases = [
    {
        "name": "base_superellipse",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "oscillatory_lame_square",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
]


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
