"""Single-PDE ellipse-to-flower case using the cosine-modulated solution."""

from data.ellipse_to_flower import *


INITIAL_CENTER = (-0.5, 0.2)
_base_g_N_free_fn = g_N_free_fn
u_exact = u_exact_2
f_fn = f_fn_2
g_D_fn = g_D_fn_2
g_N_fn = g_N_fn_2


def phi_free_initial(x):
    """Initial ellipse centered at (-0.5, 0.2)."""
    xx = x[:, 0:1] - INITIAL_CENTER[0]
    yy = x[:, 1:2] - INITIAL_CENTER[1]
    return torch.sqrt((xx / A_INIT) ** 2 + (yy / B_INIT) ** 2) - 1.0


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed, center=(0.0, 0.0)):
    free_center = INITIAL_CENTER if phi_free is phi_free_initial else (0.0, 0.0)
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


def g_N_free_fn(y):
    """Exact free-boundary gradient magnitude for u_exact_2."""
    multiplier = torch.cos(3.0 * y[:, 0:1]) + 2.0
    return multiplier * _base_g_N_free_fn(y)


phi_free_init = phi_free_initial
