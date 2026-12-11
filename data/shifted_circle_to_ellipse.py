import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

# Target Ellipse parameters
A = 1.5
B = 1.0
R_FIXED = 3.0

def phi_free_target(x):
    """Target free boundary: Ellipse with semi-axes a, b"""
    return torch.sqrt((x[:, 0:1] / A)**2 + (x[:, 1:2] / B)**2) - 1.0

def phi_free_initial(x):
    # Start: Circle r=0.5 centered at (-0.5, -2.0)
    return torch.sqrt((x[:, 0:1] + 0.5)**2 + (x[:, 1:2] + 2.0)**2) - 0.5
def phi_free_initial_alt(x):
    """Initial free boundary: Small circle of radius r=0.6"""
    return torch.norm(x, dim=1, keepdim=True) - 0.6

def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed, center=(0.0, 0.0)):
    free_center = (-0.5, -2.0) if phi_free is phi_free_initial else (0.0, 0.0)
    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=3.5,
        center=center,
        free_center=free_center,
        fixed_center=(0.0, 0.0),
    )

def T_init_fn(x):
    return x

def u_exact(y):
    """Exact target PDE solution whose zero level-set is the target ellipse"""
    return (y[:, 0:1] / A)**2 + (y[:, 1:2] / B)**2 - 1.0

def f_fn(y):
    """Exact RHS: f = -Laplacian(u_exact) = -2*(1/a^2 + 1/b^2)"""
    val = -2.0 * (1.0 / (A**2) + 1.0 / (B**2))
    return val * torch.ones_like(y[:, 0:1])

def g_D_fn(y):
    """Dirichlet outer boundary condition"""
    return u_exact(y)

def g_N_fn(y):
    """Neumann outer boundary condition: grad(u) . n"""
    # Normal to circle of radius R is y / R
    n = y / (torch.norm(y, dim=1, keepdim=True) + 1e-8)
    du_dy1 = 2.0 * y[:, 0:1] / (A**2)
    du_dy2 = 2.0 * y[:, 1:2] / (B**2)
    return du_dy1 * n[:, 0:1] + du_dy2 * n[:, 1:2]

def g_N_free_fn(y):
    xx = y[:, 0:1]
    yy = y[:, 1:2]

    return 2.0 * torch.sqrt(
        xx**2 / A**4 +
        yy**2 / B**4
    )


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
phi_free_init_ = phi_free_initial_alt
