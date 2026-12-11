import torch


def build_weighted_loss_tensors(tensors, weights):
    fixed_neumann_weight = weights.get("neumann_fixed", weights.get("neumann", 10.0))
    return {
        "pde": tensors["pde"] * weights.get("pde", 1.0),
        "D_free": tensors["D_free"] * weights.get("D_free", 10.0),
        "neumann": tensors["neumann"] * fixed_neumann_weight,
        "D_mismatch": tensors["D_mismatch"] * weights.get("D_fixed", weights.get("D_mismatch", 10.0)),
        "anchor": tensors["anchor"] * weights.get("anchor", 100.0),
        "det_J": tensors["det_J"] * weights.get("det_J", 10.0),
        "fold": tensors["fold"] * weights.get("fold", 0.0),
        "component_separation": tensors["component_separation"]
        * weights.get("component_separation", 0.0),
        "component_centroid": tensors["component_centroid"]
        * weights.get("component_centroid", 0.0),
        "arc_length": tensors["arc_length"] * weights.get("arc_length", 0.0),
        "jacobian_identity": tensors["jacobian_identity"]
        * weights.get("jacobian_identity", 0.0),
        "tangential_stretch_variance": tensors["tangential_stretch_variance"]
        * weights.get("tangential_stretch_variance", 0.0),
    }


def compute_gradient_norms(weighted_tensors, parameters):
    grad_norms = {}
    for name, weighted_loss in weighted_tensors.items():
        if weighted_loss.requires_grad:
            grads = torch.autograd.grad(weighted_loss, parameters, retain_graph=True, allow_unused=True)
            squared_norms = [g.norm() ** 2 for g in grads if g is not None]
            if squared_norms:
                grad_norms[name] = torch.sqrt(sum(squared_norms)).item()
            else:
                grad_norms[name] = 0.0
        else:
            grad_norms[name] = 0.0
    return grad_norms


def _format_metric(value):
    if value is None:
        return "n/a"
    return f"{value:.5e}"


def _format_bool(value):
    return "yes" if value else "no"


def print_loss_diagnostics(
    epoch,
    total_loss,
    l2_error,
    weighted_tensors,
    grad_norms,
    adaptive_weights=None,
    early_stopping_status=None,
    training_phase=None,
):
    print("\n==================================================================================")
    print(f"Epoch {epoch} | Total Loss: {total_loss:.5e} | L2 Error: {l2_error:.5e}")
    if training_phase:
        print(f"Training Phase: {training_phase}")
    print("==================================================================================")

    weighted_total = max(sum(value.item() for value in weighted_tensors.values()), 1e-8)
    grad_total = max(sum(grad_norms.values()), 1e-8)

    print(f"{'Loss Component':<18} | {'Weighted Loss':<14} | {'Loss %':<8} | {'Grad Norm':<12} | {'Grad %':<8}")
    print("-" * 82)

    sorted_keys = sorted(weighted_tensors.keys(), key=lambda key: weighted_tensors[key].item(), reverse=True)
    for key in sorted_keys:
        weighted_value = weighted_tensors[key].item()
        loss_percent = (weighted_value / weighted_total) * 100
        grad_value = grad_norms[key]
        grad_percent = (grad_value / grad_total) * 100
        print(f"{key:<18} | {weighted_value:<14.5e} | {loss_percent:<7.2f}% | {grad_value:<12.5e} | {grad_percent:<7.2f}%")

    print("-" * 82)
    print(f"{'SUM':<18} | {weighted_total:<14.5e} | 100.00% | {grad_total:<12.5e} | 100.00%")

    if adaptive_weights:
        print("-" * 82)
        print(f"Adaptive Weights   | {adaptive_weights}")

    if early_stopping_status:
        print("-" * 82)
        if not early_stopping_status["enabled"]:
            print("Early Stopping     | disabled")
        else:
            eligible = _format_bool(early_stopping_status["eligible"])
            print(
                "Early Stopping     | "
                f"eligible: {eligible} "
                f"(min epoch {early_stopping_status['min_epochs']}) | "
                f"rule: {early_stopping_status['rule']}"
            )
            if early_stopping_status["plateau_enabled"]:
                ready = _format_bool(early_stopping_status["plateau_ready"])
                triggered = _format_bool(early_stopping_status["plateau_triggered"])
                print(
                    "  (A) Plateau      | "
                    f"{early_stopping_status['monitor']}: "
                    f"{_format_metric(early_stopping_status['monitor_value'])} | "
                    f"rel std: {_format_metric(early_stopping_status['plateau_rel_change'])} | "
                    f"threshold: {early_stopping_status['plateau_threshold']:.5e} | "
                    f"window: {early_stopping_status['window_size']} | "
                    f"ready: {ready} | stop: {triggered}"
                )
            if early_stopping_status["no_improvement_enabled"]:
                ready = _format_bool(early_stopping_status["no_improvement_ready"])
                triggered = _format_bool(early_stopping_status["no_improvement_triggered"])
                print(
                    "  (B) No Improvement | "
                    f"{early_stopping_status['no_improvement_monitor']}: "
                    f"{_format_metric(early_stopping_status['no_improvement_value'])} | "
                    f"window: {early_stopping_status['no_improvement_window_size']} | "
                    f"min relative improvement: {early_stopping_status['no_improvement_min_delta']:.5e} | "
                    f"ready: {ready} | stop: {triggered}"
                )
            if early_stopping_status["plateau_enabled"] or early_stopping_status["no_improvement_enabled"]:
                triggered = _format_bool(early_stopping_status["stagnation_triggered"])
                print(f"  A or B            | stop: {triggered}")
            if early_stopping_status["quality_enabled"]:
                triggered = _format_bool(early_stopping_status["quality_triggered"])
                print(
                    "  (C) Quality      | "
                    f"{early_stopping_status['quality_monitor']}: "
                    f"{_format_metric(early_stopping_status['quality_value'])} | "
                    f"target <= {early_stopping_status['quality_max']:.5e} | "
                    f"stop: {triggered}"
                )

    print("==================================================================================\n")
