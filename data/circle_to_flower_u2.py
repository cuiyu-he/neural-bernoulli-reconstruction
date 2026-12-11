"""Single-PDE circle-to-flower case using the cosine-modulated solution."""

from data.circle_to_flower import *


_base_g_N_free_fn = g_N_free_fn

u_exact = u_exact_2
f_fn = f_fn_2
g_D_fn = g_D_fn_2
g_N_fn = g_N_fn_2


def g_N_free_fn(y):
    """Exact free-boundary gradient magnitude for u_exact_2."""
    multiplier = torch.cos(3.0 * y[:, 0:1]) + 2.0
    return multiplier * _base_g_N_free_fn(y)
