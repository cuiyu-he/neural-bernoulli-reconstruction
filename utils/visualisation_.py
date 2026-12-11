import matplotlib.pyplot as plt
import os
import torch

import numpy as np
    
try:
    import imageio
except ImportError:
    imageio = None
    

import glob
import re
def save_weights_history_figure(history, SAVE_DIR):
    
    # Extract only the weight keys (which start with 'w_')
    weight_keys = [k for k in history.keys() if k.startswith('w_') and len(history[k]) > 0]
    if not weight_keys:
        return
        
    plt.figure(figsize=(8, 5))
    for key in weight_keys:
        plt.plot(history[key], label=key[2:])  # strip 'w_' prefix for the plot legend
        
    plt.xlabel('Epoch')
    plt.ylabel('Weight Value')
    plt.title('Adaptive Regularization Weights')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'weights_history.png'), dpi=300)
    plt.close()


def plot_domain_evolution(T_theta,x_free_initial, x_free_target, x_fixed_ref, epoch=0, save_dir='.', prefix='domain'):
    """
    Draws the free boundary and the fixed boundary to visualize domain evolution.
    """
    
    
    with torch.no_grad():
        y_free = T_theta(x_free_target).detach().cpu().numpy()
        y_fixed = T_theta(x_fixed_ref).detach().cpu().numpy()
        
    x_free_np = x_free_initial.detach().cpu().numpy()
    x_fixed_np = x_fixed_ref.detach().cpu().numpy()

    plt.figure(figsize=(6, 6))
    
    # Reference domains (dashed)
    plt.plot(x_free_np[:, 0], x_free_np[:, 1], 'k--', label='Ref Free Bnd')
    plt.plot(x_fixed_np[:, 0], x_fixed_np[:, 1], 'g--', label='Ref Fixed Bnd')
    
    # Mapped domains (solid)
    plt.plot(y_free[:, 0], y_free[:, 1], 'r-', label='Physical Free Bnd')
    plt.plot(y_fixed[:, 0], y_fixed[:, 1], 'b-', label='Physical Fixed Bnd')
    
    plt.legend()
    plt.title(f"Domain Evolution at Epoch {epoch}")
    plt.axis('equal')
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{prefix}_epoch_{epoch}.png"), dpi=300)
    plt.close()

def save_losses_history_figurs(history, SAVE_DIR):

    # 1. Global total loss
    plt.figure(figsize=(8, 5))
    plt.plot(history['total'], color='black', linewidth=1.5, label='Total Loss')
    plt.yscale('log')
    plt.xlabel('Epoch'); plt.ylabel('Loss (log scale)')
    plt.title('Total Training Loss — Ellipse → Circle')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_total.png'), dpi=300)
    plt.close()

    # 2. Individual loss components on one figure
    colors = {
        'pde':        '#e74c3c',
        'D_free':     '#3498db',
        'N_free':     '#e67e22',
        'neumann':    '#2ecc71',
        'D_mismatch': '#9b59b6',
        'anchor':     '#f39c12',
        'det_J':      '#1abc9c',
        'l2_error':   '#e84393',
        'tangential_stretch_variance':    '#34495e'
    }
    labels = {
        'pde':        'PDE residual  (L_pde)',
        'D_free':     'Free BC Dirichlet  (L_D_free)',
        'N_free':     'Free BC Neumann  (L_N_free)',
        'neumann':    'Fixed BC Neumann  (L_N)',
        'D_mismatch': 'Fixed BC Dirichlet  (L_D_mis)',
        'anchor':     'Anchor  (L_anchor)',
        'det_J':      'Jacobian det  (L_det)',
        'l2_error':   'Relative L2 Error',
        'tangential_stretch_variance': 'Tangential Stretch Variance'
    }

    # Use all keys that exist in history
    plot_keys = [k for k in ['pde', 'D_free', 'N_free', 'neumann', 'D_mismatch', 'anchor', 'det_J', 'l2_error', 'tangential_stretch_variance'] if k in history and len(history[k]) > 0]
    n_plots = len(plot_keys)
    n_rows = (n_plots + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.5 * n_rows))
    axes = axes.flatten()
    for ax, key in zip(axes[:n_plots], plot_keys):
        ax.plot(history[key], color=colors.get(key, 'gray'), linewidth=1.2)
        ax.set_yscale('log')
        ax.set_title(labels.get(key, key), fontsize=11)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(True, which='both', linestyle='--', alpha=0.4)
    # Hide unused axes
    for ax in axes[n_plots:]:
        ax.set_visible(False)
    plt.suptitle('Individual Loss Components', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_components.png'), dpi=300)
    plt.close()

    # 3. All on one overlaid plot
    plt.figure(figsize=(10, 6))
    plt.plot(history['total'], color='black', linewidth=2, label='Total')
    for key in plot_keys:
        plt.plot(history[key], color=colors.get(key, 'gray'), linewidth=1, alpha=0.8, label=labels.get(key, key))
    plt.yscale('log')
    plt.xlabel('Epoch'); plt.ylabel('Loss (log scale)')
    plt.title('All Losses Overlaid')
    plt.legend(fontsize=8)
    plt.grid(True, which='both', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'loss_all_overlaid.png'), dpi=300)
    plt.close()

    # 4. Save each individual loss component history as its own standalone figure file
    for key in plot_keys:
        plt.figure(figsize=(6, 4))
        plt.plot(history[key], color=colors.get(key, 'gray'), linewidth=1.5)
        plt.yscale('log')
        plt.title(labels.get(key, key), fontsize=12)
        plt.xlabel('Epoch')
        plt.ylabel('Loss (log scale)')
        plt.grid(True, which='both', linestyle='--', alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, f"loss_{key}.png"), dpi=300)
        plt.close()

def plot_samples(x_int, x_free, x_fixed, save_dir='.',epoch=0):
    """
    Visualizes the collocation points in the reference domain.
    """
    plt.figure(figsize=(6, 6))
    
    xi = x_int.detach().cpu().numpy()
    xf = x_free.detach().cpu().numpy()
    xd = x_fixed.detach().cpu().numpy()
    
    plt.scatter(xi[:, 0], xi[:, 1], s=1, c='gray', alpha=0.5, label='Interior')
    
    # Visual Fix: Connect the boundary points to reveal the true continuous shape
    import numpy as np
    xf_closed = np.vstack([xf, xf[0:1]])
    plt.plot(xf_closed[:, 0], xf_closed[:, 1], 'r-', linewidth=1, label='Free Bnd Line')
    plt.scatter(xf[:, 0], xf[:, 1], s=1, c='red', zorder=5, label='Free Bnd Pts')
    
    plt.scatter(xd[:, 0], xd[:, 1], s=1, c='blue', label='Fixed Bnd')
    
    plt.legend()
    plt.title("Collocation Points (Reference Domain)")
    plt.axis('equal')
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"collocation_points_epoch_{epoch}.png"), dpi=300)
    plt.close()
    print(f"Collocation points plot saved to {save_dir}/collocation_points_epoch_{epoch}.png")

def plot_samples_v2(x_ref, x_free, x_fixed, save_dir='.',epoch=0):
    """
    Visualizes the collocation points in the reference domain.
    """
    plt.figure(figsize=(12, 12))
    
    xi = x_ref.detach().cpu().numpy()
    xf = x_free.detach().cpu().numpy()
    xd = x_fixed.detach().cpu().numpy()
    
    #plt.scatter(xi[:, 0], xi[:, 1], s=0.5, c='blue', zorder=1, label='Interior')
    
    
    xi_closed = np.vstack([xi, xi[0:1]])
    xd_closed = np.vstack([xd, xd[0:1]])

    plt.plot(xi_closed[:, 0], xi_closed[:, 1], 'b-', linewidth=1.0, label='$\Gamma_{ free}$')
    plt.scatter(xf[:, 0], xf[:, 1], s=1.0, c='red', zorder=5, label='$\Gamma_{\Theta, free}$')
    
    plt.plot(xd_closed[:, 0], xd_closed[:, 1], 'k-', linewidth=1.0, label='$\Gamma_{ fixed}$')
    #plt.scatter(xd[:, 0], xd[:, 1], s=0.5, c='black', label='Fixed Bnd')
    
    plt.xlabel("x", fontsize=22)
    plt.ylabel("y", fontsize=22)


    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    
    plt.legend( 
        loc='upper left',
        bbox_to_anchor=(1.02, 1.05),
        fontsize=22
    )

    plt.title(
        "Domain evolution in epoch "+str(epoch),
        fontsize=28,
        #fontweight='bold'
        )

    plt.axis('equal')
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"Domain_Evolution_epoch_{epoch}.png"), dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Collocation points plot saved to {save_dir}/collocation_points_epoch_{epoch}.png")

def create_animation(save_dir, prefix='domain', duration=0.2):
    """
    Combines all 'domain_epoch_*.png' images into an animated GIF.
    """
    if imageio is None:
        return
    

    # Get all matching files
    files = glob.glob(os.path.join(save_dir, f"{prefix}_epoch_*.png"))
    
    # Sort files numerically by epoch number
    files.sort(key=lambda f: int(re.findall(r'\d+', f)[-1]))
    
    if not files:
        print("No images found to create animation.")
        return

    # Build the GIF
    images = []
    for filename in files:
        images.append(imageio.imread(filename))
    
    output_path = os.path.join(save_dir, f"{prefix}_evolution.gif")
    imageio.mimsave(output_path, images, duration=duration)
    print(f"Animation saved to {output_path}")

def plot_solutions_comparison(u_net, T_net, x_int, data_module, save_dir='.', epoch=0):
    """
    Plots the predicted solution, exact solution, and absolute error on the physical domain.
    """
    
    
    # 1. Evaluate networks to get predictions
    with torch.no_grad():
        y_int = T_net(x_int)
        u_pred = u_net(y_int).squeeze().detach().cpu().numpy()
        
        # 2. Get exact solution depending on the geometry module
        if hasattr(data_module, 'u_exact'):
            u_exact = data_module.u_exact(y_int).squeeze().detach().cpu().numpy()
        else:
            u_exact = data_module.g_D_fn(y_int).squeeze().detach().cpu().numpy()
            
        y_np = y_int.detach().cpu().numpy()
        
    error = np.abs(u_pred - u_exact)
    
    # 3. Create a 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Colormap limits to share between Prediction and Exact for fair comparison
    vmin = min(u_pred.min(), u_exact.min())
    vmax = max(u_pred.max(), u_exact.max())
    
    # Panel 1: Prediction
    sc1 = axes[0].scatter(y_np[:, 0], y_np[:, 1], c=u_pred, cmap='viridis', s=2, vmin=vmin, vmax=vmax)
    axes[0].set_title(r"$u_{pred}$", fontsize=12)
    axes[0].axis('equal')
    fig.colorbar(sc1, ax=axes[0])
    
    # Panel 2: Exact
    sc2 = axes[1].scatter(y_np[:, 0], y_np[:, 1], c=u_exact, cmap='viridis', s=2, vmin=vmin, vmax=vmax)
    axes[1].set_title(r"$u_{exact}$", fontsize=12)
    axes[1].axis('equal')
    fig.colorbar(sc2, ax=axes[1])
    
    # Panel 3: Absolute Error
    sc3 = axes[2].scatter(y_np[:, 0], y_np[:, 1], c=error, cmap='viridis', s=2, vmin=0.0)
    axes[2].set_title(r"$|u_{exact} - u_{pred}|$", fontsize=12)
    axes[2].axis('equal')
    fig.colorbar(sc3, ax=axes[2])
    
    plt.suptitle(f"Solution Comparison on Physical Domain (Epoch {epoch})", fontsize=14, y=0.98)
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"solution_comparison_epoch_{epoch}.png"), dpi=300)
    plt.close()
    print(f"Solution comparison plot saved to {save_dir}/solution_comparison_epoch_{epoch}.png")
