import os
import argparse
import time

from src.checkpointing import (
    load_joint_optimizer_state,
    load_model_weights,
    load_multi_pde_optimizer_state,
    load_multi_pde_weights,
)
from src.experiment import (
    build_networks,
    format_elapsed,
    format_run_id,
    load_config,
    load_data_module,
    set_reproducibility,
    timestamp_save_dir,
    write_execution_log,
    write_run_readme,
)
from src.history import load_history
from src.learner import AlternatingMultiPDEJointTrainer, JointTrainer
from utils.visualisation import save_losses_history_figurs

def main():
    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ellipse_to_circle.yaml', help='Path to the configuration file.')
    parser.add_argument('--weights_dir', type=str, default=None, help='Run directory or checkpoints directory containing T_net.pth and u_net.pth. By default, uses the config save_dir.')
    parser.add_argument('--add_epochs', type=int, default=5000, help='Number of additional epochs to train.')
    args = parser.parse_args()
    
    config = load_config(args.config)
    run_id = format_run_id(start_time)
    base_save_dir = config["save_dir"]

    seed = set_reproducibility(config)
    if seed is not None:
        print(f"Random seed set to: {seed}")
        
    # Override epochs with the number of additional epochs
    config['epochs'] = args.add_epochs
        
    weights_dir = args.weights_dir if args.weights_dir is not None else base_save_dir
    config["save_dir"] = (
        timestamp_save_dir(base_save_dir, run_id)
        if config.get("timestamp_output", True)
        else base_save_dir
    )
    
    data_module = load_data_module(config)

    u_net, p_net, T_net = build_networks(config, data_module)

    print("\n--- Loading previous weights ---")
    if config.get("multi_pde", False):
        load_multi_pde_weights(T_net, u_net, weights_dir, p_nets=p_net)
    else:
        load_model_weights(T_net, u_net, weights_dir, p_net=p_net)
    print("---------------------------------------\n")

    # Initialize Trainer
    trainer_cls = (
        AlternatingMultiPDEJointTrainer
        if config.get("multi_pde", False)
        else JointTrainer
    )
    trainer = trainer_cls(u_net, p_net, T_net, config, data_module)
    
    if config.get("resume_optimizer_state", True):
        if config.get("multi_pde", False):
            load_multi_pde_optimizer_state(trainer, weights_dir)
        else:
            load_joint_optimizer_state(trainer, weights_dir)
    else:
        print(" Optimizer and scheduler states will restart from the config.")
    
    # Load previous history to seamlessly append to the plots
    history_path = os.path.join(weights_dir, 'history.json')
    start_epoch = 0
    if os.path.exists(history_path):
        try:
            trainer.history = load_history(history_path)
            start_epoch = len(trainer.history.get('total', []))
            print(f"Previous training history loaded from {history_path}")
            print(f"   -> Resuming from epoch {start_epoch}")
        except Exception as e:
            print(f"Could not load training history: {e}")

    # Start Training
    readme_path = write_run_readme(
        config,
        args.config,
        data_module,
        config["save_dir"],
        run_type="resume",
        extra={
            "run_id": run_id,
            "base_save_dir": os.path.abspath(base_save_dir),
            "weights_dir": os.path.abspath(weights_dir),
            "start_epoch": start_epoch,
            "additional_epochs": args.add_epochs,
        },
    )
    print(f"Run README written to: {readme_path}")
    print(f"Resuming training for {args.add_epochs} additional epochs...")
    trainer.train(config['epochs'], start_epoch=start_epoch)

    SAVE_DIR = config['save_dir']
    save_losses_history_figurs(trainer.history, SAVE_DIR)

    elapsed_time = time.time() - start_time
    hours, minutes, seconds = format_elapsed(elapsed_time)
    
    print("\n" + "="*60)
    print("Resume training completed successfully!")
    print(f"Total execution time for this session: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"Results saved to: {SAVE_DIR}")
    print("="*60 + "\n")

    log_file_path = write_execution_log(config, args.config, SAVE_DIR, start_time, run_suffix="_continue", run_id=run_id)
        
    print(f"Resume log saved to: {log_file_path}\n")


if __name__ == "__main__":
    main()
