import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

R_FIXED = 3.0
CENTER = (0.0, 0.0)
SCALE = 30.0  # Perfect normalization scale balancing the degree-6 outer boundary outputs

def phi_free_initial(x):
    a = 1.0 / np.sqrt(2.0)   # largest square inside circle R=3

    return torch.maximum(
        torch.abs(x[:, 0:1]),
        torch.abs(x[:, 1:2])
    ) - a

def u_exact(y):
    """Exact target PDE solution embedding the canonical 4-Cusp Astroid Curve.
    Implicit polynomial form: (x^2 + y^2 - 1)^3 + 27 * x^2 * y^2 = 0
    Infinitely smooth (C^infinity) everywhere, guaranteeing flawlessly stable autograd passes.
    """
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2
    return ((r2 - 1.0)**3 + 27.0 * (xx**2) * (yy**2)) / SCALE

def phi_free_target(x):
    """Target free boundary outline: Flawless 4-Cusp Astroid"""
    return u_exact(x)

def phi_free_initial_alt(x):
    """Initial free boundary: Enclosed concentric Circle of radius r=1.5
    Smoothly contracts inwards concurrently towards the 4 cusps.
    """
    return torch.norm(x, dim=1, keepdim=True) - 1.0

def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed, center=(0.0,0.0)):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=center)

def T_init_fn(x):
    return x

def f_fn(y):
    """Exact RHS: f = -Laplacian(u_exact)
    Analytically exact Laplacian sum derived via symmetric polynomial differentiation.
    """
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2
    lap_u = (
        12.0 * (r2 - 1.0)**2
        + 24.0 * r2 * (r2 - 1.0)
        + 54.0 * r2
    ) / SCALE
    return -lap_u

def g_D_fn(y):
    return u_exact(y)

def g_N_fn(y):
    """Neumann outer boundary condition computed analytically"""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2

    ux = 6.0 * xx * (r2 - 1.0)**2 + 54.0 * xx * (yy**2)
    uy = 6.0 * yy * (r2 - 1.0)**2 + 54.0 * (xx**2) * yy

    nx = xx / R_FIXED
    ny = yy / R_FIXED
    return (ux * nx + uy * ny) / SCALE

def g_N_free_fn(y):
    """Target gradient magnitude |grad u| evaluated analytically"""
    xx = y[:, 0:1]
    yy = y[:, 1:2]
    r2 = xx**2 + yy**2

    ux = 6.0 * xx * (r2 - 1.0)**2 + 54.0 * xx * (yy**2)
    uy = 6.0 * yy * (r2 - 1.0)**2 + 54.0 * (xx**2) * yy
    return torch.sqrt(ux**2 + uy**2 + 1e-8) / SCALE


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
phi_free_init_ = phi_free_initial_alt
