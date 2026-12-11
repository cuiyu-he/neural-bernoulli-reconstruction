import csv
import json
import os


JOINT_HISTORY_KEYS = [
    "total",
    "pde",
    "D_free",
    "N_free",
    "neumann",
    "D_mismatch",
    "anchor",
    "det_J",
    "fold",
    "component_separation",
    "component_centroid",
    "min_det_J",
    "arc_length",
    "jacobian_identity",
    "tangential_stretch_variance",
    "physical_loss",
    "D_mismatch_relative",
]

BILEVEL_HISTORY_KEYS = JOINT_HISTORY_KEYS + ["inner_total", "outer_total"]


def create_history(keys):
    return {key: [] for key in keys}


def initialize_weight_history(history, keys):
    for key in keys:
        history.setdefault(f"w_{key}", [])


def ensure_weight_history(history, keys, weights, start_epoch):
    for key in keys:
        weight_key = f"w_{key}"
        fill_value = weights.get(key, 0.0)
        if weight_key not in history:
            history[weight_key] = [fill_value] * start_epoch
        elif len(history[weight_key]) < start_epoch:
            history[weight_key].extend([fill_value] * (start_epoch - len(history[weight_key])))


def append_weights(history, keys, weights):
    for key in keys:
        history.setdefault(f"w_{key}", []).append(weights.get(key, 0.0))


def append_metrics(history, loss_value, l2_error, components):
    epoch_index = len(history.get("total", []))
    history.setdefault("total", []).append(loss_value)
    history.setdefault("l2_error", []).append(l2_error)
    for key, value in components.items():
        series = history.setdefault(key, [None] * epoch_index)
        if len(series) < epoch_index:
            series.extend([None] * (epoch_index - len(series)))
        series.append(value)


def save_history(history, save_dir):
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f)
    save_history_csv(history, os.path.join(save_dir, "history.csv"))


def save_history_csv(history, csv_path):
    columns = _history_columns(history)
    if not columns:
        return

    row_count = max(len(value) for value in history.values() if isinstance(value, list))
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch"] + columns)
        writer.writeheader()
        for epoch in range(row_count):
            row = {"epoch": epoch}
            for column in columns:
                values = history.get(column, [])
                row[column] = values[epoch] if epoch < len(values) else ""
            writer.writerow(row)


def _history_columns(history):
    preferred = [
        "total",
        "pde",
        "D_free",
        "N_free",
        "neumann",
        "D_mismatch",
        "anchor",
        "det_J",
        "fold",
        "component_separation",
        "component_centroid",
        "min_det_J",
        "arc_length",
        "jacobian_identity",
        "tangential_stretch_variance",
        "physical_loss",
        "D_mismatch_relative",
        "regularization",
        "inner_total",
        "outer_total",
        "l2_error",
        "training_phase",
        "case_index",
        "case_name",
        "geometry_epoch",
        "T_physical_gradient_norm",
        "boundary_chamfer_before",
        "boundary_chamfer_after",
        "boundary_chamfer_reduction",
        "geometry_efficiency",
        "w_anchor",
        "w_det_J",
        "w_fold",
        "w_component_separation",
        "w_component_centroid",
        "w_jacobian_identity",
        "w_tangential_stretch_variance",
    ]
    columns = [key for key in preferred if isinstance(history.get(key), list)]
    remaining = [
        key
        for key, value in history.items()
        if isinstance(value, list) and key not in columns
    ]
    return columns + sorted(remaining)


def load_history(history_path):
    with open(history_path, "r") as f:
        history = json.load(f)
    aliases = {
        "spacing": "tangential_stretch_variance",
        "w_spacing": "w_tangential_stretch_variance",
    }
    for old_key, new_key in aliases.items():
        if old_key in history and new_key not in history:
            history[new_key] = history.pop(old_key)
    return history
