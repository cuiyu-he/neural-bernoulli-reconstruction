import copy
import types

import torch
import torch.optim as optim
import os
from .checkpointing import save_bilevel_checkpoint, save_joint_checkpoint, save_multi_pde_checkpoint
from .diagnostics import (
    build_weighted_loss_tensors,
    compute_gradient_norms,
    print_loss_diagnostics,
)
from .early_stopping import PlateauEarlyStopping
from .history import (
    BILEVEL_HISTORY_KEYS,
    JOINT_HISTORY_KEYS,
    append_metrics,
    append_weights,
    create_history,
    ensure_weight_history,
    initialize_weight_history,
    save_history,
    save_history_csv,
)
from .losses_joint import joint_loss
from .losses_adjoint import adjoint_loss
from .losses_shape import shape_loss
from .losses_state import state_loss
from utils.math_utils import compute_jacobian_det
from utils.visualisation import plot_samples, create_animation,save_losses_history_figurs, save_weights_history_figure, plot_solutions_comparison, plot_samples_v2

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def _case_value(case, key, default=None):
    if isinstance(case, dict):
        return case.get(key, default)
    return getattr(case, key, default)


def _case_required(case, key):
    value = _case_value(case, key)
    if value is None:
        name = _case_value(case, "name", "<unnamed>")
        raise KeyError(f"Multi-PDE case {name!r} is missing required key {key!r}")
    return value


def _guarded_mapping_step(T_net, optimizer, x_int, config):
    """Apply one mapping step and fully roll it back if det(J_T) is too small."""
    guard = config.get("jacobian_guard", {})
    if not guard.get("enabled", False):
        optimizer.step()
        return True, None

    minimum_allowed = float(guard.get("min_det", 0.0))
    parameter_snapshot = [
        parameter.detach().clone() for parameter in T_net.parameters()
    ]
    optimizer_snapshot = copy.deepcopy(optimizer.state_dict())

    optimizer.step()

    with torch.enable_grad():
        probe = x_int.detach().clone().requires_grad_(True)
        proposed_mapping = T_net(probe)
        proposed_det = compute_jacobian_det(proposed_mapping, probe)
        proposed_min_det = proposed_det.detach().min().item()

    accepted = (
        torch.isfinite(proposed_det.detach()).all().item()
        and proposed_min_det >= minimum_allowed
    )
    if accepted:
        return True, proposed_min_det

    with torch.no_grad():
        for parameter, saved_parameter in zip(
            T_net.parameters(), parameter_snapshot
        ):
            parameter.copy_(saved_parameter)
    optimizer.load_state_dict(optimizer_snapshot)
    return False, proposed_min_det


def _report_rejected_mapping_step(owner, epoch, proposed_min_det):
    count = getattr(owner, "_rejected_mapping_steps", 0) + 1
    owner._rejected_mapping_steps = count
    if count == 1 or count % 50 == 0:
        print(
            f"[Jacobian guard] Rejected T_net step at epoch {epoch}: "
            f"proposed min_det_J={proposed_min_det:.6e}; "
            f"total rejected={count}."
        )


class _CaseDirichlet:
    def __init__(self, fixed_fn, free_fn=None):
        self.fixed_fn = fixed_fn
        self.free = free_fn

    def __call__(self, y):
        return self.fixed_fn(y)


def _case_dirichlet(case):
    fixed_fn = _case_required(case, "g_D_fixed_fn")
    free_fn = _case_value(case, "g_D_free_fn")
    return _CaseDirichlet(fixed_fn, free_fn)


def _case_view(case):
    return types.SimpleNamespace(
        u_exact=_case_value(case, "u_exact_fn"),
        g_D_fn=_case_required(case, "g_D_fixed_fn"),
    )


def _fixed_dirichlet_scale(g_D_fn, x_fixed):
    with torch.no_grad():
        g_D = g_D_fn(x_fixed)
        return torch.sqrt(torch.mean(g_D**2)).item() + 1e-8


def _add_relative_dirichlet_mismatch(comps, fixed_dirichlet_scale):
    comps["D_mismatch_relative"] = (comps["D_mismatch"] ** 0.5) / fixed_dirichlet_scale


def _module_device(module):
    return next(module.parameters()).device


def _training_tensor(tensor, device):
    return tensor.to(device).detach().requires_grad_(True)


def _coupled_pde_pretraining_step(
    u_net,
    p_net,
    T_net,
    optimizer_u,
    optimizer_p,
    x_int,
    x_free,
    x_fixed,
    g_D_fn,
    g_N_fn,
    f_fn,
    state_weights,
    adjoint_weights,
    phi_free_fn,
    phi_fixed_fn,
    pde_type="pinn",
    scheduler_u=None,
    scheduler_p=None,
):
    optimizer_u.zero_grad()
    loss_u, state_components = state_loss(
        u_net,
        T_net,
        x_int,
        x_free,
        x_fixed,
        g_D_fn,
        g_N_fn,
        f_fn,
        weights=state_weights,
        pde_type=pde_type,
        phi_free_fn=phi_free_fn,
        phi_fixed_fn=phi_fixed_fn,
    )
    loss_u.backward()
    optimizer_u.step()
    if scheduler_u is not None:
        scheduler_u.step()

    optimizer_p.zero_grad()
    loss_p, adjoint_components = adjoint_loss(
        p_net,
        u_net,
        T_net,
        x_int,
        x_free,
        x_fixed,
        g_D_fn,
        weights=adjoint_weights,
        phi_free_fn=phi_free_fn,
        phi_fixed_fn=phi_fixed_fn,
    )
    loss_p.backward()
    optimizer_p.step()
    if scheduler_p is not None:
        scheduler_p.step()

    return loss_u, state_components, loss_p, adjoint_components


def _combined_state_adjoint_shape_step(
    u_net,
    p_net,
    T_net,
    optimizer_u,
    optimizer_p,
    optimizer_T,
    x_int,
    x_free,
    x_fixed,
    g_D_fn,
    g_N_fn,
    f_fn,
    state_weights,
    adjoint_weights,
    phi_free_fn,
    phi_fixed_fn,
    pde_type="pinn",
    shape_weight=1.0,
    scheduler_u=None,
    scheduler_p=None,
    scheduler_T=None,
    mapping_guard_config=None,
    g_N_free_fn=None,
    update_scheme="hybrid",
):
    if update_scheme not in {"hybrid", "adjoint"}:
        raise ValueError(f"Unknown update_scheme: {update_scheme!r}")
    optimizer_u.zero_grad()
    optimizer_T.zero_grad()
    loss_u, baseline_components = joint_loss(
        u_net,
        T_net,
        x_int,
        x_free,
        x_fixed,
        g_D_fn,
        g_N_fn,
        f_fn,
        weights=state_weights,
        g_N_free_fn=g_N_free_fn,
        pde_type=pde_type,
        phi_free_fn=phi_free_fn,
        loss_type="joint",
    )
    loss_u.backward()
    joint_geometry_value = loss_u.detach()
    # Keep the joint geometry gradient in both modes. Only replace the
    # state gradient: state_loss detaches geometry and excludes D_fixed.
    isolated_state_components = None
    if update_scheme == "adjoint":
        optimizer_u.zero_grad(set_to_none=True)
        loss_u, isolated_state_components = state_loss(
            u_net, T_net, x_int, x_free, x_fixed,
            g_D_fn, g_N_fn, f_fn,
            weights=state_weights,
            pde_type=pde_type,
            phi_free_fn=phi_free_fn,
            phi_fixed_fn=phi_fixed_fn,
        )
        loss_u.backward()
    optimizer_u.step()
    if scheduler_u is not None:
        scheduler_u.step()

    state_components = {
        **baseline_components,
        "state_pde": baseline_components["pde"],
        "state_D_free": baseline_components["D_free"],
        "state_N_fixed": baseline_components["neumann"],
        "state_min_det_J": baseline_components["min_det_J"],
        "state_total": baseline_components["inner_total"],
    }

    if isolated_state_components is not None:
        state_components.update(isolated_state_components)

    optimizer_u.zero_grad(set_to_none=True)
    optimizer_p.zero_grad()
    loss_p, adjoint_components = adjoint_loss(
        p_net,
        u_net,
        T_net,
        x_int,
        x_free,
        x_fixed,
        g_D_fn,
        weights=adjoint_weights,
        phi_free_fn=phi_free_fn,
        phi_fixed_fn=phi_fixed_fn,
    )
    loss_p.backward()
    optimizer_p.step()
    if scheduler_p is not None:
        scheduler_p.step()

    optimizer_p.zero_grad(set_to_none=True)
    loss_shape, shape_components = shape_loss(
        u_net,
        p_net,
        T_net,
        x_free,
        phi_free_fn=phi_free_fn,
        weight=shape_weight,
    )
    loss_shape.backward()
    shape_components["geometry_total"] = (
        joint_geometry_value + loss_shape.detach()
    ).item()
    accepted, proposed_min_det = _guarded_mapping_step(
        T_net,
        optimizer_T,
        x_int,
        mapping_guard_config or {},
    )
    if accepted and scheduler_T is not None:
        scheduler_T.step()

    return (
        loss_u,
        state_components,
        loss_p,
        adjoint_components,
        loss_shape,
        shape_components,
        accepted,
        proposed_min_det,
    )


def _pretraining_stop_config(config):
    return config.get(
        "pretraining_early_stopping",
        {
            "enabled": False,
            "monitor": "physical_loss",
            "relative_target": 0.01,
        },
    )


def _pretraining_should_stop(comps, initial_value, cfg):
    if not cfg.get("enabled", False):
        return False
    if isinstance(initial_value, dict):
        state_monitor = cfg.get("state_monitor", "physical_loss")
        adjoint_monitor = cfg.get("adjoint_monitor", "adjoint_total")
        state_initial = initial_value.get(state_monitor)
        adjoint_initial = initial_value.get(adjoint_monitor)
        state_current = comps.get(state_monitor)
        adjoint_current = comps.get(adjoint_monitor)
        if None in (
            state_initial,
            adjoint_initial,
            state_current,
            adjoint_current,
        ):
            return False
        state_target = cfg.get("state_relative_target", 0.01)
        adjoint_target = cfg.get("adjoint_relative_target", 0.01)
        return (
            state_current <= state_target * state_initial
            and adjoint_current <= adjoint_target * adjoint_initial
        )

    monitor = cfg.get("monitor", "physical_loss")
    current_value = comps.get(monitor)
    if initial_value is None or current_value is None:
        return False
    relative_target = cfg.get("relative_target", 0.01)
    return current_value <= relative_target * initial_value


def _loss_weight(weights, key, default=1.0):
    if key == "neumann":
        return weights.get("neumann_fixed", weights.get("neumann", default))
    if key == "D_mismatch":
        return weights.get("D_mismatch", weights.get("D_fixed", default))
    return weights.get(key, default)


def _apply_staged_regularization(
    weights, config, epoch, geometry_start_epoch=None
):
    schedule = config.get("staged_regularization", {})
    if not schedule.get("enabled", False):
        return weights

    schedule_epoch = epoch
    if schedule.get("relative_to_geometry_start", False):
        schedule_epoch = (
            0
            if geometry_start_epoch is None
            else max(0, epoch - geometry_start_epoch)
        )

    phases = schedule.get("phases", [])
    if phases:
        current = dict(weights)
        for phase in sorted(phases, key=lambda item: int(item["start_epoch"])):
            start_epoch = int(phase["start_epoch"])
            if schedule_epoch < start_epoch:
                break

            target = dict(current)
            target.update(
                {key: float(value) for key, value in phase.get("weights", {}).items()}
            )
            transition_epochs = max(0, int(phase.get("transition_epochs", 0)))
            if (
                transition_epochs
                and schedule_epoch < start_epoch + transition_epochs
            ):
                progress = (schedule_epoch - start_epoch) / transition_epochs
                return {
                    key: current.get(key, 0.0)
                    + progress * (target.get(key, 0.0) - current.get(key, 0.0))
                    for key in current.keys() | target.keys()
                }
            current = target
        return current

    # Backward-compatible two-level schedule.
    transition_epoch = int(schedule.get("translation_end_epoch", 500))
    ramp_epochs = max(1, int(schedule.get("ramp_epochs", 100)))
    progress = min(
        1.0,
        max(0.0, (schedule_epoch - transition_epoch) / ramp_epochs),
    )

    updated = dict(weights)
    for key in ("det_J", "arc_length", "jacobian_identity"):
        term = schedule.get(key, {})
        initial = float(term.get("initial_weight", updated.get(key, 0.0)))
        final = float(term.get("final_weight", updated.get(key, 0.0)))
        updated[key] = initial + progress * (final - initial)

    tangential_stretch_variance = schedule.get("tangential_stretch_variance", {})
    if "weight" in tangential_stretch_variance:
        updated["tangential_stretch_variance"] = float(tangential_stretch_variance["weight"])
    return updated


def _gradient_norm(loss_tensor, params):
    grads = torch.autograd.grad(
        loss_tensor,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    grad_sq = None
    for grad in grads:
        if grad is None:
            continue
        value = torch.sum(grad.detach() ** 2)
        grad_sq = value if grad_sq is None else grad_sq + value
    if grad_sq is None:
        return 0.0
    return torch.sqrt(grad_sq).item()


def _boundary_chamfer(T_net, x_free, x_free_target, max_points=256):
    """Symmetric mean nearest-neighbor distance between mapped and target boundaries."""
    sample_count = min(max_points, len(x_free), len(x_free_target))
    source_idx = torch.linspace(
        0, len(x_free) - 1, sample_count, device=x_free.device
    ).long()
    target_idx = torch.linspace(
        0, len(x_free_target) - 1, sample_count, device=x_free_target.device
    ).long()
    mapped = T_net(x_free[source_idx])
    target = x_free_target[target_idx]
    distances = torch.cdist(mapped, target)
    return 0.5 * (
        distances.min(dim=1).values.mean()
        + distances.min(dim=0).values.mean()
    )


def _apply_gradient_balanced_regularization(
    current_weights,
    base_weights,
    loss_tensors,
    params,
    primary_keys,
    reg_keys,
    adaptive_scales,
    alpha=0.1,
    beta=0.01,
    min_scale=1e-4,
    max_scale=1.0,
    eps=1e-12,
):
    active_reg_keys = [key for key in reg_keys if key in loss_tensors and base_weights.get(key, 0.0) > 0.0]
    if not active_reg_keys:
        return

    primary_grad_norm = 0.0
    for key in primary_keys:
        if key not in loss_tensors:
            continue
        weight = _loss_weight(base_weights, key, 1.0)
        primary_grad_norm += _gradient_norm(weight * loss_tensors[key], params)

    if primary_grad_norm <= 0.0:
        return

    target_each = alpha * primary_grad_norm / len(active_reg_keys)
    for key in reg_keys:
        base_weight = base_weights.get(key, 0.0)
        if key not in active_reg_keys:
            current_weights[key] = 0.0 if base_weight <= 0.0 else base_weight
            continue

        reg_grad_norm = _gradient_norm(base_weight * loss_tensors[key], params)
        instantaneous_scale = target_each / (reg_grad_norm + eps)
        instantaneous_scale = max(min_scale, min(max_scale, instantaneous_scale))
        previous_scale = adaptive_scales.get(key, 1.0)
        scale = (1.0 - beta) * previous_scale + beta * instantaneous_scale
        adaptive_scales[key] = scale
        current_weights[key] = base_weight * scale


def _maybe_escape_stagnation(owner, config, epoch, status, optimizers, modules, active=True):
    escape_cfg = config.get("stagnation_escape", {})
    if not active or not escape_cfg.get("enabled", False):
        return False
    if not status.get("eligible", False):
        return False
    if not status.get("stagnation_triggered", False):
        return False
    if status.get("quality_triggered", False):
        return False

    cooldown = escape_cfg.get("cooldown", 100)
    last_epoch = getattr(owner, "_last_stagnation_escape_epoch", None)
    if last_epoch is not None and epoch - last_epoch < cooldown:
        return False

    if escape_cfg.get("reset_optimizer_state", True):
        for optimizer in optimizers:
            optimizer.state.clear()

    noise_std = escape_cfg.get("parameter_noise_std", 0.0)
    if noise_std > 0.0:
        with torch.no_grad():
            for module in modules:
                for param in module.parameters():
                    if param.requires_grad:
                        param.add_(noise_std * torch.randn_like(param))

    owner._last_stagnation_escape_epoch = epoch
    print(
        f"\n[Stagnation escape] Applied at epoch {epoch}: "
        f"reset_optimizer_state={escape_cfg.get('reset_optimizer_state', True)}, "
        f"parameter_noise_std={noise_std:.2e}.\n"
    )
    return True


class JointTrainer:
    def __init__(self, u_net, p_net, T_net, config, data_module):
        self.u_net = u_net
        self.p_net = p_net
        self.T_net = T_net
        self.config = config
        self.data = data_module
        self.history = create_history(JOINT_HISTORY_KEYS)
        
        # Initialize Adaptive Weights Configuration
        self.adaptive_config = config.get('adaptive_regularization', {})
        self.adaptive_enabled = self.adaptive_config.get('enabled', False)
        
        if self.adaptive_enabled:
            self.reg_keys = self.adaptive_config.get('reg_keys', ['anchor', 'det_J', 'tangential_stretch_variance'])
            self.primary_keys = self.adaptive_config.get('primary_keys', ['pde', 'D_free', 'neumann', 'D_mismatch'])
            self.alpha = self.adaptive_config.get('alpha', 0.1)
            self.beta = self.adaptive_config.get('beta', 0.01)
            self.adaptive_update_freq = self.adaptive_config.get('update_freq', 10)
            self.adaptive_start_epoch = self.adaptive_config.get(
                'start_epoch',
                config.get('early_stopping', {}).get('min_epochs', 0),
            )
            self.min_scale = self.adaptive_config.get('min_scale', 1e-4)
            self.max_scale = self.adaptive_config.get('max_scale', 1.0)
            self.adaptive_scales = {key: 1.0 for key in self.reg_keys}
        else:
            self.reg_keys = ['anchor', 'det_J', 'tangential_stretch_variance']

        # Initialize weight history tracking anyway (so history structure remains consistent)
        initialize_weight_history(self.history, ['anchor', 'det_J', 'fold', 'component_separation', 'component_centroid', 'arc_length', 'jacobian_identity', 'tangential_stretch_variance'])

        # Independent Adam state for the state, adjoint, and geometry networks.
        # Coupled training steps them in that order; pretraining fixes geometry.
        learning_rates = config.get("learning_rates", {})
        self.optimizer_u = optim.Adam(
            u_net.parameters(), lr=learning_rates.get("state", config['lr'])
        )
        self.optimizer_p = optim.Adam(
            p_net.parameters(), lr=learning_rates.get("adjoint", config['lr'])
        )
        self.optimizer_T = optim.Adam(
            T_net.parameters(),
            lr=learning_rates.get("geometry", config['lr'] * 0.8),
        )
        # Keep a reference called 'optimizer' pointing to optimizer_u for checkpoint compatibility
        self.optimizer = self.optimizer_u
        self.scheduler_u = optim.lr_scheduler.StepLR(self.optimizer_u, step_size=2000, gamma=0.5)
        self.scheduler_p = optim.lr_scheduler.StepLR(self.optimizer_p, step_size=2000, gamma=0.5)
        self.scheduler_T = optim.lr_scheduler.StepLR(self.optimizer_T, step_size=2000, gamma=0.5)
        self.scheduler = self.scheduler_u  # for checkpoint compatibility

        self.save_dir = config['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)

        # Initialize Early Stopping
        self.early_stopping = PlateauEarlyStopping(config.get('early_stopping', {}))

        # ── Optional wandb logging ────────────────────────────────────────
        self.use_wandb = config.get('wandb', False) and _WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=config.get('wandb_project', 'mapping-pinn'),
                name=config.get('wandb_run_name', os.path.basename(self.save_dir)),
                config=config,
                tags=['full_training', config.get('data_module', 'unknown')],
                reinit=True,
            )
        elif config.get('wandb', False) and not _WANDB_AVAILABLE:
            print("[WARNING] wandb requested but not installed. Run: pip install wandb")
    
    def train(self, epochs, start_epoch=0):
        device = _module_device(self.T_net)
        _, x_free, _ = self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed #, center=(-0.5,-2.0)
        )
        x_int, _, _ = self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed#, center=(-0.5,-2.0)
        )
        _,x_free_target,x_fixed= self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_target, self.data.phi_fixed
        )
        x_int = _training_tensor(x_int, device)
        x_free = _training_tensor(x_free, device)
        x_free_target = x_free_target.to(device)
        x_fixed = _training_tensor(x_fixed, device)
        fixed_dirichlet_scale = _fixed_dirichlet_scale(self.data.g_D_fn, x_fixed)

        # Ensure weight histories are initialized and have the correct length when resuming
        all_reg_keys = list(set(['anchor', 'det_J', 'fold', 'component_separation', 'component_centroid', 'arc_length', 'jacobian_identity', 'tangential_stretch_variance'] + (self.reg_keys if self.adaptive_enabled else [])))
        ensure_weight_history(self.history, all_reg_keys, self.config['weights'], start_epoch)
        
        # --- 0. Dynamic Resampling of Collocation Points ---
        resample_freq = self.config.get('resample_freq', 50)

        # Visualize samples once at the beginning if starting from scratch
        if start_epoch == 0:
            Y_free=self.T_net(x_free)
            plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"))
            plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, start_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))

        # Pre-training phase setup
        pretrain_epochs = self.config.get('gamma_pretrain_epochs', 0)
        in_pretrain = (start_epoch < pretrain_epochs)
        self.geometry_start_epoch = None if in_pretrain else pretrain_epochs
        pretrain_stop_cfg = _pretraining_stop_config(self.config)
        pretrain_initial_value = None
        if in_pretrain:
            print(
                "[Pre-training] Training u_net and p_net for "
                f"{pretrain_epochs - start_epoch} epochs. "
                "T_net (Theta) is frozen."
            )

        stopped_early = False
        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, start_epoch + epochs):
            last_epoch = epoch
            if epoch > start_epoch and epoch % resample_freq == 0:
                _, x_free_new, _ = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_new, _, _ = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                _, _, x_fixed_new = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_target, self.data.phi_fixed
                )
                x_int = _training_tensor(x_int_new, device)
                x_free = _training_tensor(x_free_new, device)
                x_fixed = _training_tensor(x_fixed_new, device)
                plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"), epoch)

            # Detect transition from pre-training to joint training
            if in_pretrain and epoch >= pretrain_epochs:
                in_pretrain = False
                self.geometry_start_epoch = epoch
                print(
                    f"\n--- [Epoch {epoch}] Pre-training done. "
                    "Starting combined u/p/theta training ---\n"
                )

            # --- 1. Compute Adaptive Loss Weights ---
            current_weights = _apply_staged_regularization(
                self.config['weights'],
                self.config,
                epoch,
                geometry_start_epoch=self.geometry_start_epoch,
            )
            # The adjoint path uses the explicit staged geometry weights above.
            # Gradient-balanced regularization remains disabled for this path.
            
            # Record weights in history
            append_weights(self.history, all_reg_keys, current_weights)


            if in_pretrain:
                loss_u, state_comps, loss_p, adjoint_comps = (
                    _coupled_pde_pretraining_step(
                        self.u_net,
                        self.p_net,
                        self.T_net,
                        self.optimizer_u,
                        self.optimizer_p,
                        x_int,
                        x_free,
                        x_fixed,
                        self.data.g_D_fn,
                        self.data.g_N_fn,
                        self.data.f_fn,
                        current_weights,
                        self.config.get("adjoint_weights", {}),
                        self.data.phi_free_initial,
                        self.data.phi_fixed,
                        pde_type=self.config.get("pde_type", "pinn"),
                        scheduler_u=self.scheduler_u,
                        scheduler_p=self.scheduler_p,
                    )
                )
                with torch.no_grad():
                    y_fixed_eval = self.T_net(x_fixed)
                    mismatch = torch.mean(
                        (
                            self.u_net(y_fixed_eval)
                            - self.data.g_D_fn(y_fixed_eval)
                        ).square()
                    ).item()
                loss = loss_u.detach() + loss_p.detach()
                comps = {
                    "pde": state_comps["state_pde"],
                    "D_free": state_comps["state_D_free"],
                    "N_free": 0.0,
                    "neumann": state_comps["state_N_fixed"],
                    "D_mismatch": mismatch,
                    "anchor": 0.0,
                    "det_J": 0.0,
                    "fold": 0.0,
                    "component_separation": 0.0,
                    "component_centroid": 0.0,
                    "min_det_J": state_comps["state_min_det_J"],
                    "arc_length": 0.0,
                    "jacobian_identity": 0.0,
                    "tangential_stretch_variance": 0.0,
                    "physical_loss": state_comps["state_total"],
                    **state_comps,
                    **adjoint_comps,
                }
            else:
                (
                    loss_u,
                    state_comps,
                    loss_p,
                    adjoint_comps,
                    loss_shape_value,
                    shape_comps,
                    accepted,
                    proposed_min_det,
                ) = _combined_state_adjoint_shape_step(
                    self.u_net,
                    self.p_net,
                    self.T_net,
                    self.optimizer_u,
                    self.optimizer_p,
                    self.optimizer_T,
                    x_int,
                    x_free,
                    x_fixed,
                    self.data.g_D_fn,
                    self.data.g_N_fn,
                    self.data.f_fn,
                    current_weights,
                    self.config.get("adjoint_weights", {}),
                    self.data.phi_free_initial,
                    self.data.phi_fixed,
                    pde_type=self.config.get("pde_type", "pinn"),
                    shape_weight=self.config.get("shape_weight", 1.0),
                    update_scheme=self.config.get("update_scheme", "hybrid"),
                    scheduler_u=self.scheduler_u,
                    scheduler_p=self.scheduler_p,
                    scheduler_T=self.scheduler_T,
                    mapping_guard_config=self.config,
                    g_N_free_fn=getattr(self.data, "g_N_free_fn", None),
                )
                if not accepted:
                    _report_rejected_mapping_step(
                        self, epoch, proposed_min_det
                    )
                with torch.no_grad():
                    y_fixed_eval = self.T_net(x_fixed)
                    mismatch = torch.mean(
                        (
                            self.u_net(y_fixed_eval)
                            - self.data.g_D_fn(y_fixed_eval)
                        ).square()
                    ).item()
                loss = (
                    loss_u.detach()
                    + loss_p.detach()
                    + loss_shape_value.detach()
                )
                comps = {
                    "pde": state_comps["state_pde"],
                    "D_free": state_comps["state_D_free"],
                    "N_free": 0.0,
                    "neumann": state_comps["state_N_fixed"],
                    "D_mismatch": mismatch,
                    "anchor": 0.0,
                    "det_J": 0.0,
                    "fold": 0.0,
                    "component_separation": 0.0,
                    "component_centroid": 0.0,
                    "min_det_J": (
                        float("nan")
                        if proposed_min_det is None
                        else proposed_min_det
                    ),
                    "arc_length": 0.0,
                    "jacobian_identity": 0.0,
                    "tangential_stretch_variance": 0.0,
                    "physical_loss": state_comps["state_total"],
                    **state_comps,
                    **adjoint_comps,
                    **shape_comps,
                }
            _add_relative_dirichlet_mismatch(comps, fixed_dirichlet_scale)
            if in_pretrain and pretrain_initial_value is None:
                state_monitor = pretrain_stop_cfg.get(
                    "state_monitor", "physical_loss"
                )
                adjoint_monitor = pretrain_stop_cfg.get(
                    "adjoint_monitor", "adjoint_total"
                )
                pretrain_initial_value = {
                    state_monitor: comps.get(state_monitor),
                    adjoint_monitor: comps.get(adjoint_monitor),
                }
            # Calculate Relative L2 error against exact solution
            with torch.no_grad():
                y_int_eval = self.T_net(x_int)
                u_pred_eval = self.u_net(y_int_eval).squeeze()
                u_exact_eval = self.data.u_exact(y_int_eval).squeeze()
                l2_err = torch.sqrt(torch.mean((u_pred_eval - u_exact_eval)**2)/ (torch.mean(u_exact_eval**2) + 1e-8))
                
            # Record
            append_metrics(self.history, loss.item(), l2_err.item(), comps)
            self.history.setdefault("training_phase", []).append(
                "Pretraining" if in_pretrain else "Combined training"
            )
            save_history_csv(self.history, os.path.join(self.save_dir, "history.csv"))

            if in_pretrain and _pretraining_should_stop(comps, pretrain_initial_value, pretrain_stop_cfg):
                print(
                    "\n[Pre-training] State and adjoint losses reached their "
                    f"relative targets at epoch {epoch}. "
                    "Starting combined training early.\n"
                )
                in_pretrain = False
                self.geometry_start_epoch = epoch + 1
            
            if self.use_wandb:
                log_data = {
                    'epoch':           epoch,
                    'loss/total':      loss.item(),
                    'loss/pde':        comps['pde'],
                    'loss/D_free':     comps['D_free'],
                    'loss/neumann':    comps['neumann'],
                    'loss/D_mismatch': comps['D_mismatch'],
                    'loss/adjoint_total': comps.get('adjoint_total', 0.0),
                    'loss/anchor':     comps['anchor'],
                    'loss/det_J':      comps['det_J'],
                    'l2_error':        l2_err.item(),
                    'lr':              self.scheduler.get_last_lr()[0],
                }
                for key in all_reg_keys:
                    log_data[f'weight/{key}'] = current_weights.get(key, 0.0)
                wandb.log(log_data, step=epoch)

            if epoch % self.config['save_freq'] == 0:
                print(
                    f"Epoch {epoch} | phase={'pretraining' if in_pretrain else 'combined'} "
                    f"| state={comps['state_total']:.3e} "
                    f"| adjoint={comps['adjoint_total']:.3e} "
                    f"| shape={comps.get('shape_total', 0.0):.3e} "
                    f"| l2={l2_err.item():.3e}"
                )


            if epoch % self.config['save_freq'] == 0 and epoch!=0:
                Y_free=self.T_net(x_free)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                # Save losses plots
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir) 
                x_int_plot, _, _ = self.data.get_collocation_points(
                    50*self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_plot = x_int_plot.to(device)
                plot_solutions_comparison(self.u_net, self.T_net, x_int_plot, x_fixed, x_free_target, x_free, self.data, self.save_dir, epoch)
                self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)

            # Check early stopping condition
            if self.early_stopping(epoch, self.history):
                if in_pretrain:
                    # The coupled PDE solves plateaued before their scheduled end.
                    in_pretrain = False
                    print(
                        f"\n[Pre-training] Coupled u/p solves plateaued at epoch {epoch}. "
                        "Switching to combined training early!\n"
                    )
                else:
                    # Save final checkpoint and plot last state
                    Y_free = self.T_net(x_free)
                    plot_samples_v2(
                        x_free_target,
                        Y_free,
                        x_fixed,
                        self.save_dir,
                        epoch,
                        getattr(self.data, "N_FREE_COMPONENTS", 1),
                    )
                    save_losses_history_figurs(self.history, self.save_dir)
                    save_weights_history_figure(self.history, self.save_dir) 
                    plot_solutions_comparison(self.u_net, self.T_net, x_int, x_fixed, x_free_target, x_free, self.data, self.save_dir, epoch)
    
                    self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)
                    stopped_early = True
                    break

        if not stopped_early and last_epoch >= start_epoch:
            if last_epoch % self.config['save_freq'] != 0:
                Y_free = self.T_net(x_free)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, last_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir)
                plot_solutions_comparison(
                    self.u_net, self.T_net, x_int, x_fixed,
                    x_free_target, x_free, self.data, self.save_dir, last_epoch,
                )
                self.save_checkpoint(last_epoch, x_free_target, x_free, x_fixed)
            print(f"\n[Training] Maximum epoch {last_epoch} reached. Final outputs saved.\n")
        
        # Create GIF at the end
        create_animation(self.save_dir)

        save_history(self.history, self.save_dir)

        # ── wandb: close run ──────────────────────────────────────────────
        if self.use_wandb:
            wandb.finish()

    def save_checkpoint(self, epoch, x_free_initial, x_free, x_fixed):
        save_joint_checkpoint(
            self.save_dir, self.T_net, self.u_net, self.optimizer, self.scheduler,
            p_net=self.p_net,
            optimizer_p=self.optimizer_p,
            scheduler_p=self.scheduler_p,
            optimizer_T=self.optimizer_T,
            scheduler_T=self.scheduler_T,
        )


class AlternatingMultiPDEJointTrainer:
    def __init__(self, u_nets, p_nets, T_net, config, data_module):
        self.T_net = T_net
        self.config = config
        self.data = data_module
        all_cases = list(getattr(data_module, "cases", []))
        if not all_cases:
            raise ValueError("AlternatingMultiPDEJointTrainer requires data_module.cases")
        if len(u_nets) != len(all_cases):
            raise ValueError("Number of state networks must match number of PDE cases")
        if len(p_nets) != len(all_cases):
            raise ValueError("Number of adjoint networks must match number of PDE cases")

        active_cases = config.get("active_pde_cases")
        if active_cases:
            case_names = [
                _case_value(case, "name", f"case_{index}")
                for index, case in enumerate(all_cases)
            ]
            active_indices = []
            for selector in active_cases:
                if isinstance(selector, int):
                    index = selector
                else:
                    if selector not in case_names:
                        raise ValueError(
                            f"Unknown active PDE case {selector!r}; "
                            f"available cases: {case_names}"
                        )
                    index = case_names.index(selector)
                if index < 0 or index >= len(all_cases):
                    raise IndexError(f"Active PDE case index out of range: {index}")
                if index not in active_indices:
                    active_indices.append(index)
            self.cases = [all_cases[index] for index in active_indices]
            self.u_nets = torch.nn.ModuleList(
                [u_nets[index] for index in active_indices]
            )
            self.p_nets = torch.nn.ModuleList(
                [p_nets[index] for index in active_indices]
            )
        else:
            self.cases = all_cases
            self.u_nets = u_nets
            self.p_nets = p_nets

        self.history = create_history(JOINT_HISTORY_KEYS)
        self.history["case_index"] = []
        self.history["case_name"] = []
        self.stopping_history = create_history(JOINT_HISTORY_KEYS)

        self.adaptive_config = config.get("adaptive_regularization", {})
        self.adaptive_enabled = self.adaptive_config.get("enabled", False)
        self.adaptive_start_epoch = float("inf")
        if self.adaptive_enabled:
            self.reg_keys = self.adaptive_config.get("reg_keys", ["anchor", "det_J", "tangential_stretch_variance"])
            self.primary_keys = self.adaptive_config.get(
                "primary_keys", ["pde", "D_free", "neumann", "D_mismatch"]
            )
            self.alpha = self.adaptive_config.get("alpha", 0.1)
            self.beta = self.adaptive_config.get("beta", 0.01)
            self.adaptive_update_freq = self.adaptive_config.get("update_freq", 10)
            self.adaptive_start_epoch = self.adaptive_config.get(
                "start_epoch",
                config.get("early_stopping", {}).get("min_epochs", 0),
            )
            self.min_scale = self.adaptive_config.get("min_scale", 1e-4)
            self.max_scale = self.adaptive_config.get("max_scale", 1.0)
            self.adaptive_scales = {key: 1.0 for key in self.reg_keys}
        else:
            self.reg_keys = ["anchor", "det_J", "tangential_stretch_variance"]

        initialize_weight_history(self.history, ["anchor", "det_J", "fold", "component_separation", "component_centroid", "arc_length", "jacobian_identity", "tangential_stretch_variance"])

        self.optimizer_u = optim.Adam(self.u_nets.parameters(), lr=config["lr"])
        self.optimizer_p = optim.Adam(self.p_nets.parameters(), lr=config["lr"])
        self.optimizer_T = optim.Adam(self.T_net.parameters(), lr=config["lr"] * 0.8)
        self.optimizer = self.optimizer_u
        self.scheduler_u = optim.lr_scheduler.StepLR(self.optimizer_u, step_size=2000, gamma=0.5)
        self.scheduler_p = optim.lr_scheduler.StepLR(self.optimizer_p, step_size=2000, gamma=0.5)
        self.scheduler_T = optim.lr_scheduler.StepLR(self.optimizer_T, step_size=2000, gamma=0.5)
        self.scheduler = self.scheduler_u

        self.save_dir = config["save_dir"]
        os.makedirs(self.save_dir, exist_ok=True)
        self.early_stopping = PlateauEarlyStopping(config.get("early_stopping", {}))
        self.geometry_start_epoch = None
        self.use_wandb = False

    def _start_geometry_training(self, epoch):
        if self.geometry_start_epoch is not None:
            return
        self.geometry_start_epoch = epoch
        min_geometry_epochs = self.config.get("early_stopping", {}).get(
            "min_geometry_epochs"
        )
        if min_geometry_epochs is not None:
            self.early_stopping.min_epochs = epoch + int(min_geometry_epochs)

    def train(self, epochs, start_epoch=0):
        device = _module_device(self.T_net)
        _, x_free, _ = self.data.get_collocation_points(
            self.config["n_int"], self.config["n_bnd"], self.data.phi_free_initial, self.data.phi_fixed
        )
        x_int, _, _ = self.data.get_collocation_points(
            self.config["n_int"], self.config["n_bnd"], self.data.phi_free_initial, self.data.phi_fixed
        )
        _, x_free_target, x_fixed = self.data.get_collocation_points(
            self.config["n_int"], self.config["n_bnd"], self.data.phi_free_target, self.data.phi_fixed
        )
        x_int = _training_tensor(x_int, device)
        x_free = _training_tensor(x_free, device)
        x_free_target = x_free_target.to(device)
        x_fixed = _training_tensor(x_fixed, device)
        fixed_dirichlet_scales = [
            _fixed_dirichlet_scale(_case_required(case, "g_D_fixed_fn"), x_fixed)
            for case in self.cases
        ]
        all_reg_keys = list(set(["anchor", "det_J", "fold", "component_separation", "component_centroid", "arc_length", "jacobian_identity", "tangential_stretch_variance"] + (self.reg_keys if self.adaptive_enabled else [])))
        ensure_weight_history(self.history, all_reg_keys, self.config["weights"], start_epoch)
        for key in (
            "geometry_epoch",
            "T_physical_gradient_norm",
            "boundary_chamfer_before",
            "boundary_chamfer_after",
            "boundary_chamfer_reduction",
            "geometry_efficiency",
        ):
            self.history.setdefault(key, [])
            if len(self.history[key]) < start_epoch:
                self.history[key].extend(
                    [None] * (start_epoch - len(self.history[key]))
                )

        resample_freq = self.config.get("resample_freq", 50)
        if start_epoch == 0:
            Y_free = self.T_net(x_free)
            plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"))
            plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, start_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))

        pretrain_epochs = self.config.get("gamma_pretrain_epochs", 0)
        in_pretrain = start_epoch < pretrain_epochs
        if not in_pretrain:
            self._start_geometry_training(pretrain_epochs)
        pretrain_stop_cfg = _pretraining_stop_config(self.config)
        pretrain_initial_values = [None for _ in self.cases]
        if in_pretrain:
            for p in self.T_net.parameters():
                p.requires_grad = False
            print(f"[Pre-training] Alternating over {len(self.cases)} PDE cases with T_net frozen.")

        stopped_early = False
        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, start_epoch + epochs):
            last_epoch = epoch
            if epoch > start_epoch and epoch % resample_freq == 0:
                _, x_free_new, _ = self.data.get_collocation_points(
                    self.config["n_int"], self.config["n_bnd"], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_new, _, _ = self.data.get_collocation_points(
                    self.config["n_int"], self.config["n_bnd"], self.data.phi_free_initial, self.data.phi_fixed
                )
                _, _, x_fixed_new = self.data.get_collocation_points(
                    self.config["n_int"], self.config["n_bnd"], self.data.phi_free_target, self.data.phi_fixed
                )
                x_int = _training_tensor(x_int_new, device)
                x_free = _training_tensor(x_free_new, device)
                x_fixed = _training_tensor(x_fixed_new, device)
                plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"), epoch)

            if in_pretrain and epoch >= pretrain_epochs:
                in_pretrain = False
                for p in self.T_net.parameters():
                    p.requires_grad = True
                self._start_geometry_training(epoch)
                print(f"\n--- [Epoch {epoch}] Pre-training done. Starting alternating JOINT training. ---\n")

            case_index = epoch % len(self.cases)
            case = self.cases[case_index]
            case_name = _case_value(case, "name", f"case_{case_index}")
            u_net = self.u_nets[case_index]
            p_net = self.p_nets[case_index]

            current_weights = _apply_staged_regularization(
                self.config["weights"],
                self.config,
                epoch,
                self.geometry_start_epoch,
            )
            adaptive_start_epoch = self.adaptive_start_epoch
            adaptive_delay = self.adaptive_config.get(
                "start_after_geometry_epochs"
            )
            if adaptive_delay is not None:
                adaptive_start_epoch = (
                    float("inf")
                    if self.geometry_start_epoch is None
                    else self.geometry_start_epoch + int(adaptive_delay)
                )
            if self.adaptive_enabled and epoch >= adaptive_start_epoch:
                for key, scale in self.adaptive_scales.items():
                    current_weights[key] = self.config["weights"].get(key, 0.0) * scale
                if (
                    not in_pretrain
                    and epoch % self.adaptive_update_freq == 0
                ):
                    _, _, probe_tensors = joint_loss(
                        u_net,
                        self.T_net,
                        x_int,
                        x_free,
                        x_fixed,
                        _case_dirichlet(case),
                        _case_required(case, "g_N_fixed_fn"),
                        _case_required(case, "f_fn"),
                        current_weights,
                        g_N_free_fn=_case_value(case, "g_N_free_fn"),
                        pde_type=self.config.get("pde_type", "pinn"),
                        phi_free_fn=self.data.phi_free_initial,
                        loss_type="inner" if in_pretrain else "joint",
                        return_tensors=True,
                    )
                    adaptive_params = [p for p in u_net.parameters() if p.requires_grad]
                    if not in_pretrain:
                        adaptive_params += [p for p in self.T_net.parameters() if p.requires_grad]
                    _apply_gradient_balanced_regularization(
                        current_weights,
                        self.config["weights"],
                        probe_tensors,
                        adaptive_params,
                        self.primary_keys,
                        self.reg_keys,
                        self.adaptive_scales,
                        self.alpha,
                        self.beta,
                        self.min_scale,
                        self.max_scale,
                    )

            append_weights(self.history, all_reg_keys, current_weights)

            if in_pretrain:
                loss_u, state_comps, loss_p, adjoint_comps = (
                    _coupled_pde_pretraining_step(
                        u_net,
                        p_net,
                        self.T_net,
                        self.optimizer_u,
                        self.optimizer_p,
                        x_int,
                        x_free,
                        x_fixed,
                        _case_dirichlet(case),
                        _case_required(case, "g_N_fixed_fn"),
                        _case_required(case, "f_fn"),
                        current_weights,
                        self.config.get("adjoint_weights", {}),
                        self.data.phi_free_initial,
                        self.data.phi_fixed,
                        pde_type=self.config.get("pde_type", "pinn"),
                        scheduler_u=self.scheduler_u,
                        scheduler_p=self.scheduler_p,
                    )
                )
                loss = loss_u.detach() + loss_p.detach()
                comps = {
                    "pde": state_comps["state_pde"],
                    "D_free": state_comps["state_D_free"],
                    "neumann": state_comps["state_N_fixed"],
                    "D_mismatch": 0.0,
                    "physical_loss": state_comps["state_total"],
                    **state_comps,
                    **adjoint_comps,
                }
                accepted = True
                proposed_min_det = state_comps["state_min_det_J"]
            else:
                (
                    loss_u,
                    state_comps,
                    loss_p,
                    adjoint_comps,
                    loss_shape_value,
                    shape_comps,
                    accepted,
                    proposed_min_det,
                ) = _combined_state_adjoint_shape_step(
                    u_net,
                    p_net,
                    self.T_net,
                    self.optimizer_u,
                    self.optimizer_p,
                    self.optimizer_T,
                    x_int,
                    x_free,
                    x_fixed,
                    _case_dirichlet(case),
                    _case_required(case, "g_N_fixed_fn"),
                    _case_required(case, "f_fn"),
                    current_weights,
                    self.config.get("adjoint_weights", {}),
                    self.data.phi_free_initial,
                    self.data.phi_fixed,
                    pde_type=self.config.get("pde_type", "pinn"),
                    shape_weight=self.config.get("shape_weight", 1.0),
                    update_scheme=self.config.get("update_scheme", "hybrid"),
                    scheduler_u=self.scheduler_u,
                    scheduler_p=self.scheduler_p,
                    scheduler_T=self.scheduler_T,
                    mapping_guard_config=self.config,
                    g_N_free_fn=_case_value(case, "g_N_free_fn"),
                )
                loss = loss_u.detach() + loss_p.detach() + loss_shape_value.detach()
                comps = {
                    "pde": state_comps["state_pde"],
                    "D_free": state_comps["state_D_free"],
                    "neumann": state_comps["state_N_fixed"],
                    "D_mismatch": 0.0,
                    "physical_loss": state_comps["state_total"],
                    **state_comps,
                    **adjoint_comps,
                    **shape_comps,
                }
                if not accepted:
                    _report_rejected_mapping_step(self, epoch, proposed_min_det)

            with torch.no_grad():
                mapped_fixed = self.T_net(x_fixed)
                comps["D_mismatch"] = torch.mean(
                    (u_net(mapped_fixed) - _case_dirichlet(case)(mapped_fixed)).square()
                ).item()
            for key in (
                "N_free", "anchor", "det_J", "fold", "component_separation",
                "component_centroid", "arc_length", "jacobian_identity",
                "tangential_stretch_variance",
            ):
                comps.setdefault(key, 0.0)
            comps.setdefault("min_det_J", proposed_min_det)
            _add_relative_dirichlet_mismatch(comps, fixed_dirichlet_scales[case_index])
            if in_pretrain and pretrain_initial_values[case_index] is None:
                pretrain_initial_values[case_index] = comps.get(pretrain_stop_cfg.get("monitor", "physical_loss"))
            geometry_gradient_norm = 0.0
            with torch.no_grad():
                geometry_error_before = _boundary_chamfer(
                    self.T_net,
                    x_free,
                    x_free_target,
                    self.config.get("geometry_efficiency_points", 256),
                ).item()

            with torch.no_grad():
                geometry_error_after = (
                    _boundary_chamfer(
                        self.T_net,
                        x_free,
                        x_free_target,
                        self.config.get("geometry_efficiency_points", 256),
                    ).item()
                    if not in_pretrain
                    else geometry_error_before
                )
                u_exact_fn = _case_value(case, "u_exact_fn")
                if u_exact_fn is not None:
                    y_int_eval = self.T_net(x_int)
                    u_pred_eval = u_net(y_int_eval).squeeze()
                    u_exact_eval = u_exact_fn(y_int_eval).squeeze()
                    l2_err = torch.sqrt(
                        torch.mean((u_pred_eval - u_exact_eval) ** 2) / (torch.mean(u_exact_eval ** 2) + 1e-8)
                    )
                    l2_value = l2_err.item()
                else:
                    l2_value = 0.0

            append_metrics(self.history, loss.item(), l2_value, comps)
            self.history.setdefault("training_phase", []).append("Pretraining" if in_pretrain else "Joint training")
            self.history["case_index"].append(case_index)
            self.history["case_name"].append(case_name)
            self.history.setdefault("geometry_epoch", []).append(
                None
                if self.geometry_start_epoch is None
                else epoch - self.geometry_start_epoch
            )
            geometry_error_reduction = geometry_error_before - geometry_error_after
            self.history.setdefault("T_physical_gradient_norm", []).append(
                geometry_gradient_norm
            )
            self.history.setdefault("boundary_chamfer_before", []).append(
                geometry_error_before
            )
            self.history.setdefault("boundary_chamfer_after", []).append(
                geometry_error_after
            )
            self.history.setdefault("boundary_chamfer_reduction", []).append(
                geometry_error_reduction
            )
            self.history.setdefault("geometry_efficiency", []).append(
                geometry_error_reduction / (geometry_gradient_norm + 1e-12)
                if geometry_gradient_norm > 0.0
                else 0.0
            )
            case_count = len(self.cases)
            if self.history["case_index"][-case_count:] == list(range(case_count)):
                for key in JOINT_HISTORY_KEYS:
                    values = self.history.get(key, [])
                    if len(values) >= case_count:
                        self.stopping_history[key].append(
                            sum(values[-case_count:]) / case_count
                        )
            save_history_csv(self.history, os.path.join(self.save_dir, "history.csv"))

            if in_pretrain:
                all_cases_ready = all(value is not None for value in pretrain_initial_values)
                latest_by_case = {}
                monitor = pretrain_stop_cfg.get("monitor", "physical_loss")
                for idx, history_case_index in enumerate(self.history["case_index"]):
                    if history_case_index is not None:
                        latest_by_case[history_case_index] = self.history[monitor][idx]
                all_cases_reached = (
                    all_cases_ready
                    and len(latest_by_case) == len(self.cases)
                    and all(
                        _pretraining_should_stop(
                            {monitor: latest_by_case[idx]},
                            pretrain_initial_values[idx],
                            pretrain_stop_cfg,
                        )
                        for idx in range(len(self.cases))
                    )
                )
                if all_cases_ready and all_cases_reached:
                    relative_target = pretrain_stop_cfg.get("relative_target", 0.01)
                    in_pretrain = False
                    for p in self.T_net.parameters():
                        p.requires_grad = True
                    self._start_geometry_training(epoch + 1)
                    print(
                        f"\n[Pre-training] All PDE cases reached {monitor} <= "
                        f"{relative_target:.2%} of their initial values at epoch {epoch}. "
                        "Starting alternating JOINT training early.\n"
                    )

            if epoch % self.config["save_freq"] == 0:
                adaptive_weights = None
                if self.adaptive_enabled:
                    adaptive_weights = ", ".join(
                        [f"{k}: {current_weights.get(k, 0.0):.2e}" for k in self.reg_keys]
                    )
                for diagnostic_index, diagnostic_case in enumerate(self.cases):
                    diagnostic_u_net = self.u_nets[diagnostic_index]
                    with torch.set_grad_enabled(True):
                        loss_eval, comps_eval, tensors_eval = joint_loss(
                            diagnostic_u_net,
                            self.T_net,
                            x_int,
                            x_free,
                            x_fixed,
                            _case_dirichlet(diagnostic_case),
                            _case_required(diagnostic_case, "g_N_fixed_fn"),
                            _case_required(diagnostic_case, "f_fn"),
                            current_weights,
                            g_N_free_fn=_case_value(diagnostic_case, "g_N_free_fn"),
                            pde_type=self.config.get("pde_type", "pinn"),
                            phi_free_fn=self.data.phi_free_initial,
                            loss_type="inner" if in_pretrain else "joint",
                            return_tensors=True,
                        )
                        params_list = [
                            p for p in self.T_net.parameters() if p.requires_grad
                        ] + [
                            p for p in diagnostic_u_net.parameters() if p.requires_grad
                        ]
                        w_tensors = build_weighted_loss_tensors(
                            tensors_eval, current_weights
                        )
                        grad_norms = compute_gradient_norms(
                            w_tensors, params_list
                        )
                        diagnostic_l2 = 0.0
                        diagnostic_exact = _case_value(
                            diagnostic_case, "u_exact_fn"
                        )
                        if diagnostic_exact is not None:
                            y_eval = self.T_net(x_int)
                            predicted = diagnostic_u_net(y_eval).squeeze()
                            exact = diagnostic_exact(y_eval).squeeze()
                            diagnostic_l2 = torch.sqrt(
                                torch.mean((predicted - exact) ** 2)
                                / (torch.mean(exact**2) + 1e-8)
                            ).item()
                    diagnostic_name = _case_value(
                        diagnostic_case, "name", f"case_{diagnostic_index}"
                    )
                    print(
                        f"[Multi-PDE diagnostic] epoch={epoch} "
                        f"case={diagnostic_name}"
                    )
                    print_loss_diagnostics(
                        epoch,
                        loss_eval.item(),
                        diagnostic_l2,
                        w_tensors,
                        grad_norms,
                        adaptive_weights=adaptive_weights,
                        early_stopping_status=self.early_stopping.status(
                            epoch, self.stopping_history
                        ),
                        training_phase=(
                            "Pretraining" if in_pretrain else "Joint training"
                        ),
                    )

            if epoch % self.config["save_freq"] == 0 and epoch != 0:
                Y_free = self.T_net(x_free)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir)
                x_int_plot, _, _ = self.data.get_collocation_points(
                    50 * self.config["n_int"], self.config["n_bnd"], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_plot = x_int_plot.to(device)
                if _case_value(case, "u_exact_fn") is not None:
                    plot_solutions_comparison(
                        u_net,
                        self.T_net,
                        x_int_plot,
                        x_fixed,
                        x_free_target,
                        x_free,
                        _case_view(case),
                        self.save_dir,
                        epoch,
                    )
                self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)

            escape_status = self.early_stopping.status(epoch, self.stopping_history)
            _maybe_escape_stagnation(
                self,
                self.config,
                epoch,
                escape_status,
                [self.optimizer_u, self.optimizer_T],
                [self.T_net],
                active=not in_pretrain,
            )

            if self.early_stopping(epoch, self.stopping_history):
                if in_pretrain:
                    in_pretrain = False
                    for p in self.T_net.parameters():
                        p.requires_grad = True
                    self._start_geometry_training(epoch + 1)
                    print(f"\n[Pre-training] Stopping pre-training early at epoch {epoch}; starting joint training.\n")
                else:
                    Y_free = self.T_net(x_free)
                    plot_samples(x_free_target, Y_free, x_fixed, self.save_dir, epoch)
                    save_losses_history_figurs(self.history, self.save_dir)
                    save_weights_history_figure(self.history, self.save_dir)
                    self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)
                    stopped_early = True
                    break

        if not stopped_early and last_epoch >= start_epoch:
            if last_epoch % self.config["save_freq"] != 0:
                Y_free = self.T_net(x_free)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, last_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir)
                self.save_checkpoint(last_epoch, x_free_target, x_free, x_fixed)
            print(f"\n[Training] Maximum epoch {last_epoch} reached. Final outputs saved.\n")

        create_animation(self.save_dir)
        save_history(self.history, self.save_dir)

    def save_checkpoint(self, epoch, x_free_initial, x_free, x_fixed):
        save_multi_pde_checkpoint(
            self.save_dir,
            self.T_net,
            self.u_nets,
            self.optimizer_u,
            self.optimizer_T,
            self.scheduler_u,
            self.scheduler_T,
            p_nets=self.p_nets,
            optimizer_p=self.optimizer_p,
            scheduler_p=self.scheduler_p,
        )



class MappingTrainer_bilevel:
    def __init__(self, u_net, T_net, config, data_module):
        self.u_net = u_net
        self.T_net = T_net
        self.config = config
        self.data = data_module
        self.history = create_history(BILEVEL_HISTORY_KEYS)
        
        # Initialize Adaptive Weights Configuration
        self.adaptive_config = config.get('adaptive_regularization', {})
        self.adaptive_enabled = self.adaptive_config.get('enabled', False)
        
        if self.adaptive_enabled:
            self.reg_keys = self.adaptive_config.get('reg_keys', ['anchor', 'det_J', 'tangential_stretch_variance'])
            self.primary_keys = self.adaptive_config.get('primary_keys', ['pde', 'D_free', 'neumann', 'D_mismatch'])
            self.alpha = self.adaptive_config.get('alpha', 0.1)
            self.beta = self.adaptive_config.get('beta', 0.01)
            self.adaptive_update_freq = self.adaptive_config.get('update_freq', 10)
            self.adaptive_start_epoch = self.adaptive_config.get(
                'start_epoch',
                config.get('early_stopping', {}).get('min_epochs', 0),
            )
            self.min_scale = self.adaptive_config.get('min_scale', 1e-4)
            self.max_scale = self.adaptive_config.get('max_scale', 1.0)
            self.adaptive_scales = {key: 1.0 for key in self.reg_keys}
        else:
            self.reg_keys = ['anchor', 'det_J', 'tangential_stretch_variance']

        # Initialize weight history tracking anyway (so history structure remains consistent)
        initialize_weight_history(self.history, ['anchor', 'det_J', 'fold', 'component_separation', 'component_centroid', 'arc_length', 'jacobian_identity', 'tangential_stretch_variance'])

        # Differentiated learning rates: State (u_net) must adapt faster than Geometry (T_net)
        self.opt_inner = optim.Adam(u_net.parameters(), lr=config['lr'] * 1.0)
        self.opt_outer = optim.Adam([
            {'params': u_net.parameters(), 'lr': config['lr'] * 0.9},
            {'params': T_net.parameters(), 'lr': config['lr'] * 1.0}
        ], lr=config['lr'])#T_net.parameters(), lr=config['lr']*0.5)#T_net.parameters(), lr=config['lr'] * 0.8)
        self.sch_inner = optim.lr_scheduler.StepLR(self.opt_inner, step_size=2000, gamma=0.5)
        self.sch_outer = optim.lr_scheduler.StepLR(self.opt_outer, step_size=2000, gamma=0.5)

    
        self.K_inner = config.get('K_inner', 500)
        self.K_outer = config.get('K_outer', 1)
        print(self.K_inner, 'k_inner', self.K_outer, 'k_outer' )
        self.save_dir = config['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)

        # Initialize Early Stopping
        self.early_stopping = PlateauEarlyStopping(config.get('early_stopping', {}))

        # ── Optional wandb logging ────────────────────────────────────────
        self.use_wandb = config.get('wandb', False) and _WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=config.get('wandb_project', 'mapping-pinn'),
                name=config.get('wandb_run_name', os.path.basename(self.save_dir)),
                config=config,
                tags=['full_training', config.get('data_module', 'unknown')],
                reinit=True,
            )
        elif config.get('wandb', False) and not _WANDB_AVAILABLE:
            print("[WARNING] wandb requested but not installed. Run: pip install wandb")
    
    def train(self, epochs, start_epoch=0):
        device = _module_device(self.T_net)
        _, x_free, _ = self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed #, center=(-0.5,-2.0)
        )
        x_int, _, _ = self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed#, center=(-0.5,-2.0)
        )
        _,x_free_target,x_fixed= self.data.get_collocation_points(
            self.config['n_int'], self.config['n_bnd'], self.data.phi_free_target, self.data.phi_fixed
        )
        x_int = _training_tensor(x_int, device)
        x_free = _training_tensor(x_free, device)
        x_free_target = x_free_target.to(device)
        x_fixed = _training_tensor(x_fixed, device)
        fixed_dirichlet_scale = _fixed_dirichlet_scale(self.data.g_D_fn, x_fixed)

        # Ensure weight histories are initialized and have the correct length when resuming
        all_reg_keys = list(set(['anchor', 'det_J', 'fold', 'component_separation', 'component_centroid', 'arc_length', 'jacobian_identity', 'tangential_stretch_variance'] + (self.reg_keys if self.adaptive_enabled else [])))
        ensure_weight_history(self.history, all_reg_keys, self.config['weights'], start_epoch)
        
        # Visualize samples once at the beginning if starting from scratch
        if start_epoch == 0:
            Y_free=self.T_net(x_free)
            plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"))
            plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, start_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))

        stopped_early = False
        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, start_epoch + epochs):
            last_epoch = epoch
            
            # --- 0. Dynamic Resampling of Collocation Points ---
            resample_freq = self.config.get('resample_freq', 50)
            if epoch > start_epoch and epoch % resample_freq == 0:
                _, x_free_new, _ = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_new, _, _ = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                _, _, x_fixed_new = self.data.get_collocation_points(
                    self.config['n_int'], self.config['n_bnd'], self.data.phi_free_target, self.data.phi_fixed
                )
                x_int = _training_tensor(x_int_new, device)
                x_free = _training_tensor(x_free_new, device)
                x_fixed = _training_tensor(x_fixed_new, device)
                plot_samples(x_int, x_free, x_fixed, os.path.join(self.save_dir, "ref_collocation"), epoch)
            # --- 1. Compute Adaptive Loss Weights ---
            current_weights = _apply_staged_regularization(
                self.config['weights'], self.config, epoch
            )
            if self.adaptive_enabled and epoch >= self.adaptive_start_epoch:
                for key, scale in self.adaptive_scales.items():
                    current_weights[key] = self.config['weights'].get(key, 0.0) * scale
                if (
                    epoch % self.adaptive_update_freq == 0
                ):
                    _, _, probe_tensors = joint_loss(
                        self.u_net, self.T_net, x_int, x_free, x_fixed,
                        self.data.g_D_fn, self.data.g_N_fn, self.data.f_fn,
                        current_weights,
                        g_N_free_fn=getattr(self.data, 'g_N_free_fn', None),
                        pde_type=self.config.get('pde_type', 'pinn'),
                        phi_free_fn=self.data.phi_free_initial,
                        loss_type="outer",
                        return_tensors=True,
                    )
                    adaptive_params = [p for p in self.u_net.parameters() if p.requires_grad]
                    adaptive_params += [p for p in self.T_net.parameters() if p.requires_grad]
                    _apply_gradient_balanced_regularization(
                        current_weights,
                        self.config['weights'],
                        probe_tensors,
                        adaptive_params,
                        self.primary_keys,
                        self.reg_keys,
                        self.adaptive_scales,
                        self.alpha,
                        self.beta,
                        self.min_scale,
                        self.max_scale,
                    )
            
            # Record weights in history
            append_weights(self.history, all_reg_keys, current_weights)

            if epoch==start_epoch:
                # --- 2. INNER LOOP (Update State Network) ---
                for p in self.T_net.parameters(): p.requires_grad = False
                for p in self.u_net.parameters(): p.requires_grad = True
                
                for t in range(self.K_inner):
                    self.opt_inner.zero_grad()
                    loss_inner, comps_inner = joint_loss(
                        self.u_net, self.T_net, x_int, x_free, x_fixed, 
                        self.data.g_D_fn, self.data.g_N_fn, self.data.f_fn,
                        current_weights,
                        g_N_free_fn=getattr(self.data, 'g_N_free_fn', None),
                        pde_type=self.config.get('pde_type', 'pinn'),
                        phi_free_fn=self.data.phi_free_initial,
                        loss_type="inner"
                    )
                    loss_inner.backward()
                    self.opt_inner.step()
                self.sch_inner.step()

            # --- 3. OUTER LOOP (Update Mapping Network) ---
            for p in self.T_net.parameters(): p.requires_grad = True
            for p in self.u_net.parameters(): p.requires_grad =  True
            
            accepted_outer_step = False
            for s in range(self.K_outer):
                self.opt_outer.zero_grad()
                loss_outer, comps_outer = joint_loss(
                    self.u_net, self.T_net, x_int, x_free, x_fixed, 
                    self.data.g_D_fn, self.data.g_N_fn, self.data.f_fn,
                    current_weights,
                    g_N_free_fn=getattr(self.data, 'g_N_free_fn', None),
                    pde_type=self.config.get('pde_type', 'pinn'),
                    phi_free_fn=self.data.phi_free_initial,
                    loss_type="outer"
                )
                loss_outer.backward()
                accepted, proposed_min_det = _guarded_mapping_step(
                    self.T_net,
                    self.opt_outer,
                    x_int,
                    self.config,
                )
                if not accepted:
                    _report_rejected_mapping_step(
                        self, epoch, proposed_min_det
                    )
                else:
                    accepted_outer_step = True
            if accepted_outer_step:
                self.sch_outer.step()

            loss = loss_outer
            comps = comps_outer
            _add_relative_dirichlet_mismatch(comps, fixed_dirichlet_scale)

            # Calculate Relative L2 error against exact solution
            with torch.no_grad():
                y_int_eval = self.T_net(x_int)
                u_pred_eval = self.u_net(y_int_eval).squeeze()
                u_exact_eval = self.data.u_exact(y_int_eval).squeeze()
                l2_err = torch.sqrt(torch.mean((u_pred_eval - u_exact_eval)**2)/ (torch.mean(u_exact_eval**2) + 1e-8))
                
            # Record
            append_metrics(self.history, loss.item(), l2_err.item(), comps)
            self.history.setdefault("training_phase", []).append("Bilevel training")
            save_history_csv(self.history, os.path.join(self.save_dir, "history.csv"))
            
            if self.use_wandb:
                log_data = {
                    'epoch':           epoch,
                    'loss/total':      loss.item(),
                    'loss/pde':        comps['pde'],
                    'loss/D_free':     comps['D_free'],
                    'loss/neumann':    comps['neumann'],
                    'loss/D_mismatch': comps['D_mismatch'],
                    'loss/anchor':     comps['anchor'],
                    'loss/det_J':      comps['det_J'],
                    'l2_error':        l2_err.item(),
                    'lr':              self.scheduler.get_last_lr()[0],
                }
                for key in all_reg_keys:
                    log_data[f'weight/{key}'] = current_weights.get(key, 0.0)
                wandb.log(log_data, step=epoch)

            if epoch % self.config['save_freq'] == 0:
                # Compute gradient norm of each weighted loss component
                # We do this under a fresh grad graph to compute autograd.grad w.r.t parameters
                with torch.set_grad_enabled(True):
                    loss_eval, comps_eval, tensors_eval = joint_loss(
                        self.u_net, self.T_net, x_int, x_free, x_fixed, 
                        self.data.g_D_fn, self.data.g_N_fn, self.data.f_fn,
                        current_weights,
                        g_N_free_fn=getattr(self.data, 'g_N_free_fn', None),
                        pde_type=self.config.get('pde_type', 'pinn'),
                        phi_free_fn=self.data.phi_free_initial,
                        loss_type="outer",
                        return_tensors=True
                    )
                    
                    # Parameters updated by outer optimizer
                    params_list = [p for p in self.T_net.parameters() if p.requires_grad] + \
                                  [p for p in self.u_net.parameters() if p.requires_grad]
                                  
                    w_tensors = build_weighted_loss_tensors(tensors_eval, current_weights)
                    grad_norms = compute_gradient_norms(w_tensors, params_list)

                adaptive_weights = None
                if self.adaptive_enabled:
                    adaptive_weights = ", ".join([f"{k}: {current_weights.get(k, 0.0):.2e}" for k in self.reg_keys])
                print_loss_diagnostics(
                    epoch,
                    loss.item(),
                    l2_err.item(),
                    w_tensors,
                    grad_norms,
                    adaptive_weights,
                    self.early_stopping.status(epoch, self.history),
                    "Bilevel inner/outer training",
                )


            if epoch % self.config['save_freq'] == 0 and epoch!=0:
                Y_free=self.T_net(x_free)
                Y_int= self.T_net(x_int)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                # Save losses plots
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir) 
                x_int_plot, _, _ = self.data.get_collocation_points(
                    50*self.config['n_int'], self.config['n_bnd'], self.data.phi_free_initial, self.data.phi_fixed
                )
                x_int_plot = x_int_plot.to(device)
                plot_solutions_comparison(self.u_net, self.T_net, x_int_plot, x_fixed, x_free_target, x_free, self.data, self.save_dir, epoch)
                plot_samples(Y_int, Y_free, x_fixed, os.path.join(self.save_dir, "ref_collocation", "test"), epoch)
                self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)

            escape_status = self.early_stopping.status(epoch, self.history)
            _maybe_escape_stagnation(
                self,
                self.config,
                epoch,
                escape_status,
                [self.opt_inner, self.opt_outer],
                [self.T_net],
            )

            # Check early stopping condition
            if self.early_stopping(epoch, self.history):
                # Save final checkpoint and plot last state
                Y_free = self.T_net(x_free)
                plot_samples(x_free_target, Y_free, x_fixed, self.save_dir, epoch)
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir) 
                plot_solutions_comparison(self.u_net, self.T_net, x_int, x_fixed, x_free_target, x_free, self.data, self.save_dir, epoch)

                self.save_checkpoint(epoch, x_free_target, x_free, x_fixed)
                stopped_early = True
                break

        if not stopped_early and last_epoch >= start_epoch:
            if last_epoch % self.config['save_freq'] != 0:
                Y_free = self.T_net(x_free)
                plot_samples_v2(x_free_target, Y_free, x_fixed, self.save_dir, last_epoch, getattr(self.data, "N_FREE_COMPONENTS", 1))
                save_losses_history_figurs(self.history, self.save_dir)
                save_weights_history_figure(self.history, self.save_dir)
                plot_solutions_comparison(
                    self.u_net, self.T_net, x_int, x_fixed,
                    x_free_target, x_free, self.data, self.save_dir, last_epoch,
                )
                self.save_checkpoint(last_epoch, x_free_target, x_free, x_fixed)
            print(f"\n[Training] Maximum epoch {last_epoch} reached. Final outputs saved.\n")
        
        # Create GIF at the end
        create_animation(self.save_dir)

        save_history(self.history, self.save_dir)

        # ── wandb: close run ──────────────────────────────────────────────
        if self.use_wandb:
            wandb.finish()

    def save_checkpoint(self, epoch, x_free_initial, x_free, x_fixed):
        save_bilevel_checkpoint(
            self.save_dir,
            self.T_net,
            self.u_net,
            self.opt_inner,
            self.opt_outer,
            self.sch_inner,
            self.sch_outer,
        )


MappingTrainer_Joint = JointTrainer
