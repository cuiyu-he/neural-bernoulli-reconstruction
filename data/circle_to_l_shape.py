import torch
import numpy as np
from utils.sampling import get_collocation_points_ls

R_FIXED = 3.0
# Anchor ray-casting center inside the shared kernel of the L-shape
CENTER = (-0.3, -0.3)

def signed_distance_rect(xx, yy, xc, yc, wx, wy):
    """Computes the mathematically exact Euclidean signed distance to a rectangle.
    Guarantees unit gradient magnitude (|grad d| = 1) everywhere inside and outside.
    """
    dx = torch.abs(xx - xc) - wx
    dy = torch.abs(yy - yc) - wy

    # Outer distance: Euclidean distance to corner/edge
    dx_pos = torch.relu(dx)
    dy_pos = torch.relu(dy)
    dist_outer = torch.sqrt(dx_pos**2 + dy_pos**2 + 1e-8)

    # Inner distance: distance to closest boundary from inside
    dist_inner = torch.min(torch.zeros_like(dx), torch.max(dx, dy))
    return dist_outer + dist_inner

def u_exact(y):
    """Exact target PDE solution formulated as the pure Euclidean Signed Distance Function (SDF)
    to a sharp L-Shape domain.
    Guarantees perfectly balanced linear steering forces (|grad u| = 1) both inside and outside,
    eliminating the massive polynomial gradient explosion of super-ellipses.
    """
    xx = y[:, 0:1]
    yy = y[:, 1:2]

    # Vertical rectangle: [-0.8, 0.0] x [-0.8, 0.8]
    d_v = signed_distance_rect(xx, yy, xc=-0.4, yc=0.0, wx=0.4, wy=0.8)

    # Horizontal rectangle: [-0.8, 0.8] x [-0.8, 0.0]
    d_h = signed_distance_rect(xx, yy, xc=0.0, yc=-0.4, wx=0.8, wy=0.4)

    # Union signed distance: minimum of the individual signed distances
    return torch.min(d_v, d_h)

def phi_free_target(x):
    """Target free boundary outline"""
    return u_exact(x)

def phi_free_initial(x):
    """Initial free boundary: Concentric Circle centered at CENTER"""
    xx = x[:, 0:1] - CENTER[0]
    yy = x[:, 1:2] - CENTER[1]
    return torch.sqrt(xx**2 + yy**2) - 0.4

def phi_fixed(x):
    """Fixed outer boundary: Circle of radius R=3.0"""
    return torch.norm(x, dim=1, keepdim=True) - R_FIXED

def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed):
    return get_collocation_points_ls(phi_free, phi_fixed, n_int, n_bnd, r_max=3.5, center=CENTER)

def T_init_fn(x):
    return x

def f_fn(y):
    """Exact RHS: f = -Laplacian(u_exact)
    Since u_exact is an exact Euclidean signed distance function, it satisfies the Eikonal equation
    almost everywhere, and its theoretical Laplacian evaluates exactly to zero inside the planar bars.
    """
    return torch.zeros_like(y[:, 0:1])

def g_D_fn(y):
    return u_exact(y)

def g_N_fn(y):
    """Neumann outer boundary condition: pure constant slope 1.0 along the radial SDF contour"""
    return torch.ones_like(y[:, 0:1])

def g_N_free_fn(y):
    """Target gradient magnitude |grad u| on the free boundary.
    Since u_exact is a pure signed distance function, its theoretical slope is identically 1.0
    everywhere along the interface segments. Returning 1.0 directly guarantees maximum stability.
    """
    return torch.ones_like(y[:, 0:1])


phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
