# Sample run:
#   cd ~/Documents/Bilevel_NN_TopologyOptimization
#   source ~/miniforge3/etc/profile.d/conda.sh
#   conda activate free-boundary-pinns
#   python main.py --config configs/smoke_test.yaml
#
# Example full run:
#   python main.py --config configs/ellipse_to_circle.yaml

import argparse
import os
import time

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
from src.learner import AlternatingMultiPDEJointTrainer, JointTrainer
from utils.visualisation import save_losses_history_figurs


def main():
    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/ellipse_to_circle.yaml')
    args = parser.parse_args()
    
    config = load_config(args.config)
    run_id = format_run_id(start_time)
    base_save_dir = config["save_dir"]
    config["save_dir"] = timestamp_save_dir(base_save_dir, run_id)

    seed = set_reproducibility(config)
    if seed is not None:
        print(f"Random seed set to: {seed}")
    data_module = load_data_module(config)

    u_net, p_net, T_net = build_networks(config, data_module)

    # Initialize Trainer
    trainer_cls = AlternatingMultiPDEJointTrainer if config.get("multi_pde", False) else JointTrainer
    trainer = trainer_cls(u_net, p_net, T_net, config, data_module)
    readme_path = write_run_readme(
        config,
        args.config,
        data_module,
        config["save_dir"],
        extra={
            "run_id": run_id,
            "base_save_dir": os.path.abspath(base_save_dir),
        },
    )
    print(f"Run README written to: {readme_path}")
    
    # Start Training
    trainer.train(config['epochs'])

    SAVE_DIR = config['save_dir']

    save_losses_history_figurs(trainer.history, SAVE_DIR)

    elapsed_time = time.time() - start_time
    hours, minutes, seconds = format_elapsed(elapsed_time)
    
    print("\n" + "="*60)
    print("Simulation completed successfully!")
    print(f"Total execution time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"Results saved to: {SAVE_DIR}")
    print("="*60 + "\n")

    log_file_path = write_execution_log(config, args.config, SAVE_DIR, start_time, run_id=run_id)
        
    print(f"Execution log saved to: {log_file_path}\n")


if __name__ == "__main__":
    main()
