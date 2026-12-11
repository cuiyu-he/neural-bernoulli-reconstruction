import torch
import numpy as np
from utils.sampling import get_collocation_points_ls


def phi_free_target(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0

def phi_free_initial(x):
    # Start with an Ellipse
    a, b = 1.5, 1.0
    return torch.sqrt((x[:, 0:1] / a)**2 + (x[:, 1:2] / b)**2) - 1.0

def phi_fixed(x):
    # Fixed circle at R=3.0
    return torch.norm(x, dim=1, keepdim=True) - 3.0

def get_collocation_points(n_int, n_bnd, phi_free_initial,phi_fixed):
    return get_collocation_points_ls(phi_free_initial, phi_fixed, n_int, n_bnd, r_max=4.0)

def T_init_fn(x):
    # Identity: We start exactly on the points provided by the sampler
    return x
def u_exact(x):
    return torch.norm(x, dim=1, keepdim=True) - 1.0

def f_fn(y):
    # Target is circle r=1. Solution u = (r^2 - 1)
    return -4.0 * torch.ones_like(y[:, 0:1])

def g_D_fn(y):
    # At r=3, u = (9-1) = 8.0
    return 8.0 * torch.ones_like(y[:, 0:1])

def g_N_fn(y):
    # At r=3, du/dr = 2r = 6.0
    return 6.0 * torch.ones_like(y[:, 0:1])

def g_N_free_fn(y):
    # Target gradient magnitude |grad u| on the free boundary (r=1)
    # For u = r^2 - 1, grad u = 2r, so at r=1, |grad u| = 2.0
    return 2.0 * torch.ones_like(y[:, 0:1])


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
