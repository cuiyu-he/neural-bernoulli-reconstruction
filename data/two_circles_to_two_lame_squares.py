import torch

from utils.sampling import find_boundary_points


INITIAL_CENTERS = ((0.28, 0.5), (0.72, 0.5))
TARGET_CENTERS = INITIAL_CENTERS
INITIAL_RADIUS = 0.09
LAME_HALF_SIZE = 0.15
N_EXP = 4
DOMAIN_CENTER = (0.5, 0.5)
N_FREE_COMPONENTS = 2
LEVEL_SET_SMOOTHING = 10.0 * LAME_HALF_SIZE**4
PI = torch.pi


def _circle_factor(x, center):
    dx = x[:, 0:1] - center[0]
    dy = x[:, 1:2] - center[1]
    return dx.square() + dy.square() - INITIAL_RADIUS**2


def _lame_factor(x, center):
    dx = x[:, 0:1] - center[0]
    dy = x[:, 1:2] - center[1]
    return dx**N_EXP + dy**N_EXP - LAME_HALF_SIZE**N_EXP


def phi_free_initial(x):
    """Two disjoint radius-0.09 circles."""
    return _circle_factor(x, INITIAL_CENTERS[0]) * _circle_factor(
        x, INITIAL_CENTERS[1]
    )


def phi_free_target(x):
    """Two disjoint fourth-order Lamé squares."""
    return _lame_factor(x, TARGET_CENTERS[0]) * _lame_factor(
        x, TARGET_CENTERS[1]
    )


def phi_fixed(x):
    """Outer square [0, 1]^2."""
    return torch.maximum(
        torch.abs(x[:, 0:1] - 0.5),
        torch.abs(x[:, 1:2] - 0.5),
    ) - 0.5


def _component_function(kind, center):
    if kind == "initial":
        return lambda x: _circle_factor(x, center)
    return lambda x: _lame_factor(x, center)


def get_collocation_points(n_int, n_bnd, phi_free, phi_fixed_fn):
    if phi_free is phi_free_initial:
        kind, centers = "initial", INITIAL_CENTERS
    elif phi_free is phi_free_target:
        kind, centers = "target", TARGET_CENTERS
    else:
        raise ValueError("Unknown two-component free-boundary function.")

    counts = [n_bnd // N_FREE_COMPONENTS] * N_FREE_COMPONENTS
    counts[-1] += n_bnd - sum(counts)
    free_components = [
        find_boundary_points(
            _component_function(kind, center),
            count,
            r_range=[0.001, 0.3],
            center=center,
        )
        for center, count in zip(centers, counts)
    ]
    x_free = torch.cat(free_components, dim=0)
    x_fixed = find_boundary_points(
        phi_fixed_fn,
        n_bnd,
        r_range=[0.001, 0.8],
        center=DOMAIN_CENTER,
    )

    accepted = []
    accepted_count = 0
    while accepted_count < n_int:
        candidates = torch.rand(max(5 * n_int, 1024), 2)
        mask = (phi_free(candidates) > 0) & (phi_fixed_fn(candidates) < 0)
        batch = candidates[mask.flatten()]
        accepted.append(batch)
        accepted_count += len(batch)
    x_int = torch.cat(accepted, dim=0)[:n_int]
    return x_int, x_free, x_fixed


def T_init_fn(x):
    return x


def _normalized_target_factor_terms(y, center):
    dx = y[:, 0:1] - center[0]
    dy = y[:, 1:2] - center[1]
    raw_value = dx**4 + dy**4 - LAME_HALF_SIZE**4
    raw_gradient = torch.cat((4.0 * dx**3, 4.0 * dy**3), dim=1)
    raw_laplacian = 12.0 * (dx.square() + dy.square())
    denominator_squared = raw_value.square() + LEVEL_SET_SMOOTHING**2
    value = raw_value / torch.sqrt(denominator_squared)
    first_derivative = LEVEL_SET_SMOOTHING**2 / denominator_squared.pow(1.5)
    second_derivative = (
        -3.0
        * LEVEL_SET_SMOOTHING**2
        * raw_value
        / denominator_squared.pow(2.5)
    )
    gradient = first_derivative * raw_gradient
    laplacian = (
        second_derivative * torch.sum(raw_gradient.square(), dim=1, keepdim=True)
        + first_derivative * raw_laplacian
    )
    return value, gradient, laplacian


def _base_solution_terms(y):
    first, grad_first, lap_first = _normalized_target_factor_terms(
        y, TARGET_CENTERS[0]
    )
    second, grad_second, lap_second = _normalized_target_factor_terms(
        y, TARGET_CENTERS[1]
    )
    value = first * second
    gradient = grad_first * second + first * grad_second
    laplacian = (
        lap_first * second
        + 2.0 * torch.sum(grad_first * grad_second, dim=1, keepdim=True)
        + first * lap_second
    )
    return value, gradient, laplacian


def _q2_terms(y):
    x = y[:, 0:1]
    yy = y[:, 1:2]
    a = 1.3 * PI
    b = 0.7 * PI
    value = torch.sin(a * x + 0.2) * torch.cos(b * yy - 0.1)
    gradient = torch.cat(
        (
            a * torch.cos(a * x + 0.2) * torch.cos(b * yy - 0.1),
            -b * torch.sin(a * x + 0.2) * torch.sin(b * yy - 0.1),
        ),
        dim=1,
    )
    laplacian = -(a**2 + b**2) * value
    return value, gradient, laplacian


def get_square_normals(y):
    centered = y - y.new_tensor(DOMAIN_CENTER)
    use_x = torch.abs(centered[:, 0:1]) >= torch.abs(centered[:, 1:2])
    normal_x = torch.sign(centered[:, 0:1])
    normal_y = torch.sign(centered[:, 1:2])
    return torch.cat(
        (torch.where(use_x, normal_x, torch.zeros_like(normal_x)),
         torch.where(use_x, torch.zeros_like(normal_y), normal_y)),
        dim=1,
    )


def u_exact_1(y):
    return _base_solution_terms(y)[0]


def f_fn_1(y):
    return -_base_solution_terms(y)[2]


def g_D_fn_1(y):
    return u_exact_1(y)


def g_N_fn_1(y):
    gradient = _base_solution_terms(y)[1]
    return torch.sum(gradient * get_square_normals(y), dim=1, keepdim=True)


def u_exact_2(y):
    base, _, _ = _base_solution_terms(y)
    q, _, _ = _q2_terms(y)
    return base * q


def f_fn_2(y):
    base, grad_base, lap_base = _base_solution_terms(y)
    q, grad_q, lap_q = _q2_terms(y)
    laplacian = (
        lap_base * q
        + 2.0 * torch.sum(grad_base * grad_q, dim=1, keepdim=True)
        + base * lap_q
    )
    return -laplacian


def g_D_fn_2(y):
    return u_exact_2(y)


def g_N_fn_2(y):
    base, grad_base, _ = _base_solution_terms(y)
    q, grad_q, _ = _q2_terms(y)
    gradient = grad_base * q + base * grad_q
    return torch.sum(gradient * get_square_normals(y), dim=1, keepdim=True)


def g_D_free_zero(y):
    return torch.zeros_like(y[:, 0:1])


u_exact = u_exact_1
f_fn = f_fn_1
g_D_fn = g_D_fn_1
g_N_fn = g_N_fn_1
u_exact_fns = [u_exact_1, u_exact_2]
f_fns = [f_fn_1, f_fn_2]
g_D_fns = [g_D_fn_1, g_D_fn_2]
g_N_fns = [g_N_fn_1, g_N_fn_2]

for function in g_N_fns:
    function.get_normals = get_square_normals

cases = [
    {
        "name": "normalized_union",
        "u_exact_fn": u_exact_1,
        "f_fn": f_fn_1,
        "g_D_fixed_fn": g_D_fn_1,
        "g_N_fixed_fn": g_N_fn_1,
        "g_D_free_fn": g_D_free_zero,
    },
    {
        "name": "oscillatory_normalized_union",
        "u_exact_fn": u_exact_2,
        "f_fn": f_fn_2,
        "g_D_fixed_fn": g_D_fn_2,
        "g_N_fixed_fn": g_N_fn_2,
        "g_D_free_fn": g_D_free_zero,
    },
]

phi_free_init = phi_free_initial
phi_free_ref = phi_free_target
