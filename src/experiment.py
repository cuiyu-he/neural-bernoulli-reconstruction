import datetime
import inspect
import importlib
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.networks import DomainMappingNetwork, StateNetwork


def resolve_device(config):
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return device


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data_module(config):
    return importlib.import_module(config["data_module"])


def set_reproducibility(config):
    seed = config.get("seed")
    if seed is None:
        return None

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if config.get("deterministic", False):
        torch.use_deterministic_algorithms(True)

    return seed


def build_networks(config, data_module):
    device = resolve_device(config)
    arch_type = config.get("arch_type", "mlp")
    hidden_dim = config.get("hidden_dim", 128)
    num_layers = config.get("num_layers", 5)
    spatial_dim = int(
        config.get("spatial_dim", getattr(data_module, "SPATIAL_DIM", 2))
    )

    if config.get("multi_pde", False):
        cases = getattr(data_module, "cases", None)
        if not cases:
            raise ValueError("multi_pde configs require data_module.cases")
        u_net = nn.ModuleList([
            StateNetwork(
                hidden_dim=hidden_dim,
                layers=num_layers,
                arch_type=arch_type,
                spatial_dim=spatial_dim,
            )
            for _ in cases
        ])
    else:
        u_net = StateNetwork(
            hidden_dim=hidden_dim,
            layers=num_layers,
            arch_type=arch_type,
            spatial_dim=spatial_dim,
        )
    phi_free_initial = getattr(data_module, "phi_free_initial", getattr(data_module, "phi_free_init", None))
    T_net = DomainMappingNetwork(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        phi_free=phi_free_initial,
        phi_fixed=getattr(data_module, "phi_fixed", None),
        arch_type=arch_type,
        spatial_dim=spatial_dim,
    )
    if config.get("multi_pde", False):
        p_net = nn.ModuleList([
            StateNetwork(
                hidden_dim=hidden_dim,
                layers=num_layers,
                arch_type=arch_type,
                spatial_dim=spatial_dim,
            )
            for _ in cases
        ])
    else:
        p_net = StateNetwork(
            hidden_dim=hidden_dim,
            layers=num_layers,
            arch_type=arch_type,
            spatial_dim=spatial_dim,
        )
    u_net = u_net.to(device)
    p_net = p_net.to(device)
    T_net = T_net.to(device)
    print(f"Using device: {device}")
    return u_net, p_net, T_net


def format_elapsed(elapsed_seconds):
    hours, remainder = divmod(elapsed_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return int(hours), int(minutes), seconds


def format_run_id(start_time):
    return datetime.datetime.fromtimestamp(start_time).strftime("%Y%m%d_%H%M%S")


def timestamp_save_dir(save_dir, run_id):
    parent = os.path.dirname(save_dir)
    name = os.path.basename(os.path.normpath(save_dir))
    timestamped_name = f"{name}_{run_id}"
    if parent:
        return os.path.join(parent, timestamped_name)
    return timestamped_name


def _format_mapping(mapping):
    if not mapping:
        return "_Not configured._"
    return "\n".join(f"- `{key}`: `{value}`" for key, value in mapping.items())


def _format_shape_function(data_module, function_name, title):
    function = getattr(data_module, function_name, None)
    if function is None:
        return f"### {title}\n\n_Not defined._\n"

    doc = inspect.getdoc(function) or "No description provided."
    try:
        source = inspect.getsource(function).strip()
    except OSError:
        source = "Source unavailable."

    return f"""### {title}

Function: `{function_name}`

{doc}

```python
{source}
```
"""


def _format_module_constants(data_module):
    constants = {}
    for name, value in vars(data_module).items():
        if name.isupper() and isinstance(value, (int, float, str, bool)):
            constants[name] = value
    return _format_mapping(constants)


def write_run_readme(config, config_path, data_module, save_dir, run_type="fresh", extra=None):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    extra = extra or {}

    model_settings = {
        "arch_type": config.get("arch_type", "mlp"),
        "hidden_dim": config.get("hidden_dim", 128),
        "num_layers": config.get("num_layers", 5),
        "spatial_dim": config.get(
            "spatial_dim", getattr(data_module, "SPATIAL_DIM", 2)
        ),
    }
    training_settings = {
        "seed": config.get("seed"),
        "deterministic": config.get("deterministic", False),
        "epochs": config.get("epochs"),
        "gamma_pretrain_epochs": config.get("gamma_pretrain_epochs", 0),
        "lr": config.get("lr"),
        "n_int": config.get("n_int"),
        "n_bnd": config.get("n_bnd"),
        "save_freq": config.get("save_freq"),
        "pde_type": config.get("pde_type", "pinn"),
    }

    readme = f"""# Run README

Generated at: `{timestamp}`

## Run

- Run type: `{run_type}`
- Config file: `{os.path.abspath(config_path)}`
- Save directory: `{os.path.abspath(save_dir)}`
- Data module: `{config.get("data_module")}`

## Shape Definitions

{_format_shape_function(data_module, "phi_free_initial", "Initial Free Boundary")}

{_format_shape_function(data_module, "phi_free_target", "Target Free Boundary")}

{_format_shape_function(data_module, "phi_fixed", "Fixed Boundary")}

## Problem Constants

{_format_module_constants(data_module)}

## Model Parameters

{_format_mapping(model_settings)}

## Training Parameters

{_format_mapping(training_settings)}

## Loss Weights

{_format_mapping(config.get("weights", {}))}

## Early Stopping

{_format_mapping(config.get("early_stopping", {}))}

## Adaptive Regularization

```yaml
{yaml.dump(config.get("adaptive_regularization", {}), default_flow_style=False).strip()}
```

## Additional Run Metadata

{_format_mapping(extra)}

## Full Configuration

```yaml
{yaml.dump(config, default_flow_style=False).strip()}
```
"""

    readme_path = os.path.join(save_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)
    return readme_path


def write_execution_log(config, config_path, save_dir, start_time, run_suffix="", run_id=None):
    start_time_str = datetime.datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
    end_time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed = datetime.datetime.now().timestamp() - start_time
    hours, minutes, seconds = format_elapsed(elapsed)

    test_name = os.path.splitext(os.path.basename(config_path))[0] + run_suffix
    date_str = run_id or format_run_id(start_time)
    log_dir = "log"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{test_name}_{date_str}.log")

    log_content = f"""============================================================
EXECUTION LOG: {test_name}
============================================================
Start time            : {start_time_str}
End time              : {end_time_str}
Elapsed time          : {hours}h {minutes}m {seconds:.2f}s
Save directory        : {os.path.abspath(save_dir)}
Config file           : {os.path.abspath(config_path)}
============================================================
CONFIGURATION DETAILS (YAML)
============================================================
{yaml.dump(config, default_flow_style=False)}
============================================================
"""
    with open(log_file_path, "w", encoding="utf-8") as log_file:
        log_file.write(log_content)
    return log_file_path
