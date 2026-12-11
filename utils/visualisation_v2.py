import matplotlib.pyplot as plt
import torch
import numpy as np
import os

def plot_domain_evolution_v2(T_net, x_free_initial, x_free, x_fixed, epoch, save_dir):
    """
    Version 2 visualization: mirror style from the level-set reference plot.
    """
    plt.figure(figsize=(8, 8))
    
    # 1. Fixed boundary (blue dotted line, matching the level-set style)
    r_fixed = torch.norm(x_fixed[0]).item()
    circle = plt.Circle((0, 0), r_fixed, color='blue', fill=False, linestyle=':', linewidth=2)
    plt.gca().add_artist(circle)
    
    # No artificial black targets: the final shape is determined only by the PDE.
    
    with torch.no_grad():
        dist_ref = torch.norm(x_free_initial[1:] - x_free_initial[:-1], dim=1)
        jumps = torch.where(dist_ref > 0.5)[0]
        
        def plot_segments(x, lw, color):
            start = 0
            for j in jumps:
                idx = j.item() + 1
                plt.plot(x[start:idx, 0], x[start:idx, 1], color=color, linewidth=lw)
                start = idx
            plt.plot(x[start:, 0], x[start:, 1], color=color, linewidth=lw)

        # 3. Physical shape (solid red line, matching the level-set style)
        y_free = T_net(x_free_initial).detach()
        plot_segments(y_free, 2.0, color='red')

    plt.axis('equal')
    plt.xlim(-2.2, 2.2)
    plt.ylim(-2.2, 2.2)
    plt.axis('off') # Hide axes for a purely visual comparison.
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"domain_epoch_{epoch}.png"), bbox_inches='tight', pad_inches=0)
    plt.close()
