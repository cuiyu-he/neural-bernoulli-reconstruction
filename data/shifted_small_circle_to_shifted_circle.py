import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

def phi_free_target(x):
    # Target: Circle r=1.0 centered at (0.5, 0.5)
    return torch.sqrt((x[:, 0:1] - 0.5)**2 + (x[:, 1:2] - 0.5)**2) - 1.0

def phi_free_initial(x):
    # Start: Circle r=0.6 centered at (-0.5, -0.5)
    return torch.sqrt((x[:, 0:1] + 0.5)**2 + (x[:, 1:2] + 0.5)**2) - 0.6

def phi_fixed(x):
    # Fixed boundary at R=3.0 centered at 0
    return torch.norm(x, dim=1, keepdim=True) - 3.0

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed, center=(0.0, 0.0)):
    if phi_free is phi_free_initial:
        free_center = (-0.5, -0.5)
    elif phi_free is phi_free_target:
        free_center = (0.5, 0.5)
    else:
        free_center = center

    return get_collocation_points_ls(
        phi_free,
        phi_fixed,
        n_int,
        n_bnd,
        r_max=4.0,
        center=center,
        free_center=free_center,
        fixed_center=(0.0, 0.0),
    )

def T_init_fn(x):
    return x
def u_exact(x):
    return 0.5 * ((x[:, 0:1] - 0.5)**2 + (x[:, 1:2] - 0.5)**2 - 1.0)
def f_fn(y):
    # u = 0.5((x-0.5)^2 + (y-0.5)^2 - 1) => f = -2
    return -2.0 * torch.ones_like(y[:, 0:1])

def g_D_fn(y):
    # Value of u at the fixed boundary (r=3 centered at 0)
    return 0.5 * ((y[:, 0:1] - 0.5)**2 + (y[:, 1:2] - 0.5)**2 - 1.0)

def g_N_fn(y):
    # Gradient: du/dx = (x-0.5), du/dy = (y-0.5)
    # Normal: (x/r, y/r) with r=3
    r = 3.0
    gn = (y[:, 0:1] * (y[:, 0:1] - 0.5) + y[:, 1:2] * (y[:, 1:2] - 0.5)) / r
    return gn


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
