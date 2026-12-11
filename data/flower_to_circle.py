import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

def phi_free_target(x):
    # Target: Circle r=1.0
    return torch.norm(x, dim=1, keepdim=True) - 1.0

def phi_free_initial(x):
    # Start with a Flower shape
    theta = torch.atan2(x[:, 1:2], x[:, 0:1])
    r = torch.norm(x, dim=1, keepdim=True)
    r_flower = 1.0 + 0.3 * torch.cos(5 * theta)
    return r - r_flower

def phi_fixed(x):
    # Fixed circle at R=3.0
    return torch.norm(x, dim=1, keepdim=True) - 3.0

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=4.0)

def T_init_fn(x):
    return x

def u_exact(x):
    return  0.5*((x[:, 0:1])**2 + (x[:, 1:2])**2 - 1.0)

def f_fn(y):
    # u = 0.5(r^2 - 1) => f = -2
    return -2.0 * torch.ones_like(y[:, 0:1])

def g_D_fn(y):
    # At r=3, u = 4
    return 4.0 * torch.ones_like(y[:, 0:1])

def g_N_fn(y):
    # At r=3, du/dr = 3
    return 3.0 * torch.ones_like(y[:, 0:1])


def g_N_free_fn(y):
    # Target gradient magnitude |grad u| on the free boundary (r=1)
    # For u = 0.5*(r^2 - 1), grad u = r, so at r=1, |grad u| = 1.0
    return 1.0 * torch.ones_like(y[:, 0:1])


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
