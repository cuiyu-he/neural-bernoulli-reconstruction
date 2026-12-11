"""Eccentric-circle-to-Lame-square case with a shifted oscillatory PDE."""

from data.eccentric_small_circle_to_lame_square import *


def u_exact(y):
    return u_exact_2(y) + 2.0 * u_exact_1(y)


def f_fn(y):
    return f_fn_2(y) + 2.0 * f_fn_1(y)


def g_D_fn(y):
    return g_D_fn_2(y) + 2.0 * g_D_fn_1(y)


def g_N_fn(y):
    return g_N_fn_2(y) + 2.0 * g_N_fn_1(y)


g_N_fn.get_normals = get_square_normals
