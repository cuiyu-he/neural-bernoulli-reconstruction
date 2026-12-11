import os

import torch


CHECKPOINT_DIR_NAME = "checkpoints"


def checkpoint_dir(save_dir):
    return os.path.join(save_dir, CHECKPOINT_DIR_NAME)


def _ensure_checkpoint_dir(save_dir):
    weights_dir = checkpoint_dir(save_dir)
    os.makedirs(weights_dir, exist_ok=True)
    return weights_dir


def _resolve_weights_dir(weights_dir):
    nested_dir = checkpoint_dir(weights_dir)
    if os.path.isdir(nested_dir):
        return nested_dir
    return weights_dir


def save_joint_checkpoint(
    save_dir,
    T_net,
    u_net,
    optimizer,
    scheduler,
    p_net=None,
    optimizer_p=None,
    scheduler_p=None,
    optimizer_T=None,
    scheduler_T=None,
):
    weights_dir = _ensure_checkpoint_dir(save_dir)
    torch.save(T_net.state_dict(), os.path.join(weights_dir, "T_net.pth"))
    torch.save(u_net.state_dict(), os.path.join(weights_dir, "u_net.pth"))
    torch.save(optimizer.state_dict(), os.path.join(weights_dir, "optimizer.pth"))
    torch.save(scheduler.state_dict(), os.path.join(weights_dir, "scheduler.pth"))
    if p_net is not None:
        torch.save(p_net.state_dict(), os.path.join(weights_dir, "p_net.pth"))
    if optimizer_p is not None:
        torch.save(optimizer_p.state_dict(), os.path.join(weights_dir, "optimizer_p.pth"))
    if scheduler_p is not None:
        torch.save(scheduler_p.state_dict(), os.path.join(weights_dir, "scheduler_p.pth"))
    if optimizer_T is not None:
        torch.save(optimizer_T.state_dict(), os.path.join(weights_dir, "optimizer_T.pth"))
    if scheduler_T is not None:
        torch.save(scheduler_T.state_dict(), os.path.join(weights_dir, "scheduler_T.pth"))


def save_multi_pde_checkpoint(
    save_dir,
    T_net,
    u_nets,
    optimizer_u,
    optimizer_T,
    scheduler_u,
    scheduler_T,
    p_nets=None,
    optimizer_p=None,
    scheduler_p=None,
):
    weights_dir = _ensure_checkpoint_dir(save_dir)
    torch.save(T_net.state_dict(), os.path.join(weights_dir, "T_net.pth"))
    torch.save(u_nets.state_dict(), os.path.join(weights_dir, "u_nets.pth"))
    torch.save(optimizer_u.state_dict(), os.path.join(weights_dir, "optimizer_u.pth"))
    torch.save(optimizer_T.state_dict(), os.path.join(weights_dir, "optimizer_T.pth"))
    torch.save(scheduler_u.state_dict(), os.path.join(weights_dir, "scheduler_u.pth"))
    torch.save(scheduler_T.state_dict(), os.path.join(weights_dir, "scheduler_T.pth"))
    if p_nets is not None:
        torch.save(p_nets.state_dict(), os.path.join(weights_dir, "p_nets.pth"))
    if optimizer_p is not None:
        torch.save(optimizer_p.state_dict(), os.path.join(weights_dir, "optimizer_p.pth"))
    if scheduler_p is not None:
        torch.save(scheduler_p.state_dict(), os.path.join(weights_dir, "scheduler_p.pth"))


def save_bilevel_checkpoint(save_dir, T_net, u_net, opt_inner, opt_outer, sch_inner, sch_outer):
    weights_dir = _ensure_checkpoint_dir(save_dir)
    torch.save(T_net.state_dict(), os.path.join(weights_dir, "T_net.pth"))
    torch.save(u_net.state_dict(), os.path.join(weights_dir, "u_net.pth"))
    torch.save(opt_inner.state_dict(), os.path.join(weights_dir, "opt_inner.pth"))
    torch.save(opt_outer.state_dict(), os.path.join(weights_dir, "opt_outer.pth"))
    torch.save(sch_inner.state_dict(), os.path.join(weights_dir, "sch_inner.pth"))
    torch.save(sch_outer.state_dict(), os.path.join(weights_dir, "sch_outer.pth"))


def load_model_weights(T_net, u_net, weights_dir, p_net=None):
    weights_dir = _resolve_weights_dir(weights_dir)
    t_net_path = os.path.join(weights_dir, "T_net.pth")
    u_net_path = os.path.join(weights_dir, "u_net.pth")
    p_net_path = os.path.join(weights_dir, "p_net.pth")

    if os.path.exists(t_net_path):
        T_net.load_state_dict(torch.load(t_net_path, weights_only=True))
        print(f" T_net weights loaded from: {t_net_path}")
    else:
        print(f" Warning: T_net.pth not found in {weights_dir}")

    if os.path.exists(u_net_path):
        u_net.load_state_dict(torch.load(u_net_path, weights_only=True))
        print(f" u_net weights loaded from: {u_net_path}")
    else:
        print(f" Warning: u_net.pth not found in {weights_dir}")

    if p_net is not None:
        if os.path.exists(p_net_path):
            p_net.load_state_dict(torch.load(p_net_path, weights_only=True))
            print(f" p_net weights loaded from: {p_net_path}")
        else:
            print(" p_net.pth not found; using a newly initialized adjoint network")


def load_joint_optimizer_state(trainer, weights_dir):
    weights_dir = _resolve_weights_dir(weights_dir)
    optimizer_path = os.path.join(weights_dir, "optimizer.pth")
    scheduler_path = os.path.join(weights_dir, "scheduler.pth")

    if os.path.exists(optimizer_path):
        trainer.optimizer.load_state_dict(torch.load(optimizer_path, weights_only=True))
        print(f" Optimizer state loaded from: {optimizer_path}")
    if os.path.exists(scheduler_path):
        trainer.scheduler.load_state_dict(torch.load(scheduler_path, weights_only=True))
        print(f" Scheduler state loaded from: {scheduler_path}")
    optional_states = {
        "optimizer_p": "optimizer_p.pth",
        "scheduler_p": "scheduler_p.pth",
        "optimizer_T": "optimizer_T.pth",
        "scheduler_T": "scheduler_T.pth",
    }
    for attribute, filename in optional_states.items():
        path = os.path.join(weights_dir, filename)
        if hasattr(trainer, attribute) and os.path.exists(path):
            getattr(trainer, attribute).load_state_dict(
                torch.load(path, weights_only=True)
            )
            print(f" {attribute} state loaded from: {path}")


def load_multi_pde_weights(T_net, u_nets, weights_dir, p_nets=None):
    weights_dir = _resolve_weights_dir(weights_dir)
    t_net_path = os.path.join(weights_dir, "T_net.pth")
    u_nets_path = os.path.join(weights_dir, "u_nets.pth")
    p_nets_path = os.path.join(weights_dir, "p_nets.pth")
    T_net.load_state_dict(torch.load(t_net_path, weights_only=True))
    u_nets.load_state_dict(torch.load(u_nets_path, weights_only=True))
    print(f" T_net weights loaded from: {t_net_path}")
    print(f" u_nets weights loaded from: {u_nets_path}")
    if p_nets is not None:
        if os.path.exists(p_nets_path):
            p_nets.load_state_dict(torch.load(p_nets_path, weights_only=True))
            print(f" p_nets weights loaded from: {p_nets_path}")
        else:
            print(" p_nets.pth not found; using newly initialized adjoint networks")


def load_multi_pde_optimizer_state(trainer, weights_dir):
    weights_dir = _resolve_weights_dir(weights_dir)
    state_files = {
        "optimizer_u": "optimizer_u.pth",
        "optimizer_T": "optimizer_T.pth",
        "scheduler_u": "scheduler_u.pth",
        "scheduler_T": "scheduler_T.pth",
        "optimizer_p": "optimizer_p.pth",
        "scheduler_p": "scheduler_p.pth",
    }
    for attribute, filename in state_files.items():
        path = os.path.join(weights_dir, filename)
        if os.path.exists(path):
            getattr(trainer, attribute).load_state_dict(
                torch.load(path, weights_only=True)
            )
            print(f" {attribute} state loaded from: {path}")
