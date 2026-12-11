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

TITLE_FONTSIZE = 18
AXIS_LABEL_FONTSIZE = 18
LEGEND_FONTSIZE = 16
TICK_FONTSIZE = 14


def _set_equal_3d(ax, *point_sets):
    points = np.concatenate([points for points in point_sets if len(points)], axis=0)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = 0.5 * (lower + upper)
    radius = 0.5 * np.max(upper - lower)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def save_weights_history_figure(history, SAVE_DIR):
    
    # Extract only the weight keys (which start with 'w_')
    weight_keys = [k for k in history.keys() if k.startswith('w_') and len(history[k]) > 0]
    if not weight_keys:
        return
        
    plt.figure(figsize=(8, 5))
    for key in weight_keys:
        plt.plot(history[key], label=key[2:])  # strip 'w_' prefix for the plot legend
        
    plt.xlabel('Epoch', fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel('Weight Value', fontsize=AXIS_LABEL_FONTSIZE)
    plt.title('Adaptive Regularization Weights', fontsize=TITLE_FONTSIZE)
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=LEGEND_FONTSIZE)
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

    if x_free_np.shape[1] == 3:
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(*x_free_np.T, s=4, c='black', alpha=0.25, label='Ref Free Bnd')
        ax.scatter(*x_fixed_np.T, s=4, c='green', alpha=0.20, label='Ref Fixed Bnd')
        ax.scatter(*y_free.T, s=5, c='red', label='Physical Free Bnd')
        ax.scatter(*y_fixed.T, s=4, c='blue', alpha=0.20, label='Physical Fixed Bnd')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.legend(fontsize=9)
        ax.set_title(f"Domain Evolution at Epoch {epoch}", fontsize=TITLE_FONTSIZE)
        _set_equal_3d(ax, x_free_np, x_fixed_np, y_free, y_fixed)
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, f"{prefix}_epoch_{epoch}.png"), dpi=300)
        plt.close(fig)
        return

    plt.figure(figsize=(6, 6))
    
    # Reference domains (dashed)
    plt.plot(x_free_np[:, 0], x_free_np[:, 1], 'k--', label='Ref Free Bnd')
    plt.plot(x_fixed_np[:, 0], x_fixed_np[:, 1], 'g--', label='Ref Fixed Bnd')
    
    # Mapped domains (solid)
    plt.plot(y_free[:, 0], y_free[:, 1], 'r-', label='Physical Free Bnd')
    plt.plot(y_fixed[:, 0], y_fixed[:, 1], 'b-', label='Physical Fixed Bnd')
    
    plt.xlabel("x", fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("y", fontsize=AXIS_LABEL_FONTSIZE)
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.legend(fontsize=LEGEND_FONTSIZE)
    plt.title(f"Domain Evolution at Epoch {epoch}", fontsize=TITLE_FONTSIZE)
    plt.axis('equal')
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{prefix}_epoch_{epoch}.png"), dpi=300)
    plt.close()

def save_losses_history_figurs(history, SAVE_DIR):
    loss_plot_dir = os.path.join(SAVE_DIR, "loss_plots")
    os.makedirs(loss_plot_dir, exist_ok=True)

    colors = {
        'pde':        "#000000",
        'D_free':     '#ff0000',
        'N_free':     '#e67e22',
        'neumann':   '#0000ff',
        'D_mismatch': '#e84393',
        'anchor':     '#f39c12',
        'det_J':      '#1abc9c',
        'jacobian_identity': '#e84393',
        'tangential_stretch_variance':    '#34495e',
        'regularization': '#7f8c8d',
        'inner_total': '#ff0000',
        'outer_total': '#0000ff'
    }
    labels = {
        'pde':        'PDE residual',
        'D_free':     'Free-boundary Dirichlet loss',
        'N_free':     'Free BC Neumann',
        'neumann':    'Fixed-boundary Neumann loss',
        'D_mismatch': 'Fixed-boundary Dirichlet loss',
        'anchor':     'Anchor loss',
        'det_J':      'Jacobian determinant penalty',
        'jacobian_identity': 'Jacobian Identity',
        'tangential_stretch_variance': 'Tangential Stretch Variance',
        'regularization': 'Regularization',
        'total':      'Joint loss',
        'inner_total': 'Inner Total Loss',
        'outer_total': 'Outer Total Loss'
    }
    markers = {
    'pde':         'o',   # circle
    'D_free':      'x',   # cross
    'N_free':      's',   # square
    'neumann':     '^',   # triangle up
    'D_mismatch':  'v',   # triangle down
    'anchor':      'o',   # circle
    'det_J':       's',   # square
    'jacobian_identity': 'P',   # filled plus
    'tangential_stretch_variance':     '^',   # triangle up
    'regularization': 'h', # hexagon
    'total':       'd',   # thin diamond
    'inner_total': '<',   # triangle left
    'outer_total': '>'    # triangle right
    }
    derived_series = {}
    reg_terms = [('anchor', 'w_anchor'), ('det_J', 'w_det_J'), ('tangential_stretch_variance', 'w_tangential_stretch_variance')]
    reg_len = max((len(history.get(key, [])) for key, _ in reg_terms), default=0)
    if reg_len > 0:
        regularization = np.zeros(reg_len)
        for loss_key, weight_key in reg_terms:
            losses = np.asarray(history.get(loss_key, []), dtype=float)
            weights = np.asarray(history.get(weight_key, []), dtype=float)
            if len(losses) < reg_len:
                losses = np.pad(losses, (0, reg_len - len(losses)))
            if len(weights) < reg_len:
                weights = np.pad(weights, (0, reg_len - len(weights)))
            regularization += weights[:reg_len] * losses[:reg_len]
        derived_series['regularization'] = regularization.tolist()

    def first_joint_training_index():
        phases = history.get("training_phase", [])
        for idx, phase in enumerate(phases):
            if phase == "Joint training":
                return idx
        return 0 if not phases else None

    # Helper to plot a list of keys
    def plot_group(keys_to_plot, title, filename, start_index=0):
        if start_index is None:
            return
        plt.figure(figsize=(8, 5))
        plotted_any = False
        for key in keys_to_plot:
            series = derived_series.get(key, history.get(key, []))
            if len(series) > start_index:
                series = series[start_index:]
                epochs = np.arange(start_index, start_index + len(series))
                markevery = max(1, len(series) // 20)
                plt.plot(epochs, series, color=colors.get(key, 'gray'),marker=markers.get(key, 'o'),markevery=markevery, ms=3,  linewidth=1.5, label=labels.get(key, key))
                plotted_any = True
        
        if plotted_any:
            plt.yscale('log')
            plt.xlabel('Epoch', fontsize=AXIS_LABEL_FONTSIZE)
            plt.ylabel('Loss (log scale)', fontsize=AXIS_LABEL_FONTSIZE)
            plt.title(title, fontsize=TITLE_FONTSIZE)
            plt.xticks(fontsize=TICK_FONTSIZE)
            plt.yticks(fontsize=TICK_FONTSIZE)
            plt.grid(True, which='both', linestyle='--', alpha=0.5)
            plt.legend(fontsize=LEGEND_FONTSIZE)
            plt.tight_layout()
            plt.savefig(os.path.join(loss_plot_dir, filename), dpi=300)
        plt.close()

    # 1. Inner losses
    plot_group(['pde', 'D_free', 'neumann'],
               'State Equation and Boundary Losses',
               'fig_1_inner_losses.png')
               
    joint_start = first_joint_training_index()

    # 2. Joint loss components with regularization grouped into one weighted term
    plot_group(['pde', 'D_free', 'neumann', 'D_mismatch', 'regularization', 'total'],
               'Joint Training Loss Components',
               'fig_2_outer_physical_losses.png',
               start_index=joint_start)
               
    # 3. Individual regularization losses
    plot_group(
               ['anchor', 'det_J', 'arc_length', 'jacobian_identity', 'tangential_stretch_variance'],
               'Regularization Losses',
               'fig_3_regularizations.png',
               start_index=joint_start)
               
def plot_samples(x_int, x_free, x_fixed, save_dir='.',epoch=0):
    """
    Visualizes the collocation points in the reference domain.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    
    xi = x_int.detach().cpu().numpy()
    xf = x_free.detach().cpu().numpy()
    xd = x_fixed.detach().cpu().numpy()

    if xi.shape[1] == 3:
        plt.close(fig)
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(*xi.T, s=1, c='0.55', alpha=0.18, label='Interior points')
        ax.scatter(*xf.T, s=5, c='#D55E00', label='Free-boundary points')
        ax.scatter(*xd.T, s=5, c='#0072B2', alpha=0.35, label='Fixed-boundary points')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.legend(fontsize=9, markerscale=2)
        _set_equal_3d(ax, xi, xf, xd)
        fig.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        output_stem = os.path.join(save_dir, f"collocation_points_epoch_{epoch}")
        fig.savefig(f"{output_stem}.png", dpi=300, bbox_inches='tight')
        fig.savefig(f"{output_stem}.pdf", bbox_inches='tight')
        plt.close(fig)
        print(f"Collocation points plot saved to {output_stem}.png")
        return
    
    ax.scatter(
        xi[:, 0], xi[:, 1],
        s=1, c='0.55', alpha=0.5, marker='.',
        label='Interior points', rasterized=True,
    )
    
    # Visual Fix: Connect the boundary points to reveal the true continuous shape
    import numpy as np
    #xf_closed = np.vstack([xf, xf[0:1]])
    #plt.plot(xf_closed[:, 0], xf_closed[:, 1], 'r-', linewidth=1, label='Free Bnd Line')
    ax.scatter(
        xf[:, 0], xf[:, 1],
        s=2, c='#D55E00', marker='o', zorder=5,
        label='Free-boundary points',
    )
    
    ax.scatter(
        xd[:, 0], xd[:, 1],
        s=4, c='#0072B2', marker='x',
        label='Fixed-boundary points',
    )
    
    ax.legend(
        loc='upper right',
        fontsize=9,
        markerscale=3,
        frameon=False,
    )
    ax.set_xlabel(r'$x$', fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel(r'$y$', fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    ax.set_aspect('equal', adjustable='box')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    output_stem = os.path.join(save_dir, f"collocation_points_epoch_{epoch}")
    fig.savefig(f"{output_stem}.png", dpi=600, bbox_inches='tight')
    fig.savefig(f"{output_stem}.pdf", bbox_inches='tight')
    plt.close(fig)
    print(f"Collocation points plot saved to {save_dir}/collocation_points_epoch_{epoch}.png")

def plot_samples_v2(
    x_ref,
    x_free,
    x_fixed,
    save_dir='.',
    epoch=0,
    n_free_components=1,
):
    """
    Visualizes the collocation points in the reference domain.
    """
    xi = x_ref.detach().cpu().numpy()
    xf = x_free.detach().cpu().numpy()
    xd = x_fixed.detach().cpu().numpy()

    if xi.shape[1] == 3:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(*xi.T, s=6, c='blue', alpha=0.55, label='$\\Gamma_{free}^*$')
        ax.scatter(*xf.T, s=6, c='red', alpha=0.65, label='$\\Gamma_{\\Theta,free}$')
        ax.scatter(*xd.T, s=4, c='black', alpha=0.20, label='$\\Gamma_{fixed}$')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.legend(fontsize=11, markerscale=2)
        _set_equal_3d(ax, xi, xf, xd)
        fig.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        output_path = os.path.join(save_dir, f"Domain_Evolution_epoch_{epoch}.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Domain evolution plot saved to {output_path}")
        return

    plt.figure(figsize=(12, 12))
    
    #plt.scatter(xi[:, 0], xi[:, 1], s=0.5, c='blue', zorder=1, label='Interior')
    
    
    # Function to sort points radially around their center
    def sort_points(pts):
        cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        idx = np.argsort(angles)
        sorted_pts = pts[idx]
        return np.vstack([sorted_pts, sorted_pts[0:1]])
        
    xi_components = [
        sort_points(component)
        for component in np.array_split(xi, n_free_components)
        if len(component)
    ]
    xd_closed = sort_points(xd)

    for index, component in enumerate(xi_components):
        plt.plot(
            component[:, 0],
            component[:, 1],
            'b-',
            linewidth=1.5,
            label=r'$\Gamma_{ free}^*$' if index == 0 else None,
        )
    plt.scatter(xf[:, 0], xf[:, 1], s=1, c='red', zorder=5,  label=r'$\Gamma_{\Theta, free}$')
    
    plt.plot(xd_closed[:, 0], xd_closed[:, 1], 'k-', linewidth=1.5, label=r'$\Gamma_{ fixed}$')
    
    plt.xlabel("x", fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("y", fontsize=AXIS_LABEL_FONTSIZE)


    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    
    plt.legend( 
        loc='upper left',
        bbox_to_anchor=(1.02, 1.05),
        fontsize=LEGEND_FONTSIZE,
        markerscale=11
    )

    

    plt.axis('equal')
    
    os.makedirs(save_dir, exist_ok=True)

    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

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

def plot_solutions_comparison(u_net, T_net, x_int, X_FIXED, X_FREE_REF, X_FREE_CURRENT, data_module, save_dir='.', epoch=0):
    """
    Plots the predicted solution, exact solution, and absolute error on the physical domain.
    """
    
    # Function to sort points radially around their center
    def sort_points(pts, close=True):
        cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        idx = np.argsort(angles)
        sorted_pts = pts[idx]
        if close:
            return np.vstack([sorted_pts, sorted_pts[0:1]])
        return sorted_pts
    
    # 1. Evaluate networks to get predictions
    with torch.no_grad():
        y_int = T_net(x_int)
        y_free_current = T_net(X_FREE_CURRENT)
    
        u_pred = u_net(y_int).squeeze().detach().cpu().numpy()
        
        # 2. Get exact solution depending on the geometry module
        if hasattr(data_module, 'u_exact'):
            u_exact = data_module.u_exact(y_int).squeeze().detach().cpu().numpy()
        else:
            u_exact = data_module.g_D_fn(y_int).squeeze().detach().cpu().numpy()
            
        y_np = y_int.detach().cpu().numpy()
        target_free = X_FREE_REF.detach().cpu().numpy()
        current_free = y_free_current.detach().cpu().numpy()
        fixed_boundary = X_FIXED.detach().cpu().numpy()
        
    error = np.abs(u_exact - u_pred)

    if y_np.shape[1] == 3:
        fig = plt.figure(figsize=(19, 6))
        values = (u_pred, u_exact, error)
        titles = (r"$u_{pred}$", r"$u_{exact}$", r"$|u_{exact}-u_{pred}|$")
        colormaps = ('coolwarm', 'coolwarm', 'viridis')
        shared_min = min(u_pred.min(), u_exact.min())
        shared_max = max(u_pred.max(), u_exact.max())
        for index, (values_i, title, colormap) in enumerate(
            zip(values, titles, colormaps), start=1
        ):
            ax = fig.add_subplot(1, 3, index, projection='3d')
            limits = (
                {"vmin": shared_min, "vmax": shared_max}
                if index < 3
                else {"vmin": 0.0}
            )
            scatter = ax.scatter(
                *y_np.T, c=values_i, cmap=colormap, s=3, alpha=0.65, **limits
            )
            ax.scatter(*target_free.T, s=5, c='blue', alpha=0.35)
            ax.scatter(*current_free.T, s=5, c='red', alpha=0.45)
            ax.scatter(*fixed_boundary.T, s=3, c='black', alpha=0.10)
            ax.set_title(title, fontsize=TITLE_FONTSIZE)
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('z')
            _set_equal_3d(ax, y_np, target_free, current_free, fixed_boundary)
            fig.colorbar(scatter, ax=ax, shrink=0.65)
        fig.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        output_path = os.path.join(save_dir, f"solution_comparison_epoch_{epoch}.png")
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"Solution comparison plot saved to {output_path}")
        return

    n_free_components = int(getattr(data_module, "N_FREE_COMPONENTS", 1))
    target_free_closed = [
        sort_points(component)
        for component in np.array_split(target_free, n_free_components)
        if len(component)
    ]
    current_free_closed = [
        sort_points(component)
        for component in np.array_split(current_free, n_free_components)
        if len(component)
    ]
    fixed_boundary_closed = sort_points(fixed_boundary)

    def plot_boundaries(ax):
        for component in target_free_closed:
            ax.plot(component[:, 0], component[:, 1], 'b-', linewidth=1.4)
        for component in current_free_closed:
            ax.plot(component[:, 0], component[:, 1], 'r-', linewidth=1.4)
        ax.plot(fixed_boundary_closed[:, 0], fixed_boundary_closed[:, 1], 'k-', linewidth=1.4)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # 3. Create a 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Colormap limits to share between Prediction and Exact for fair comparison
    vmin = min(u_pred.min(), u_exact.min())
    vmax = max(u_pred.max(), u_exact.max())
    
    # Panel 1: Prediction
    sc1 = axes[0].scatter(y_np[:, 0], y_np[:, 1], c=u_pred, cmap='coolwarm', s=2, vmin=vmin, vmax=vmax)
    axes[0].set_title(r"$u_{pred}$", fontsize=TITLE_FONTSIZE)
    axes[0].axis('equal')
    fig.colorbar(sc1, ax=axes[0])
    plot_boundaries(axes[0])
    # Panel 2: Exact
    sc2 = axes[1].scatter(y_np[:, 0], y_np[:, 1], c=u_exact, cmap='coolwarm', s=2, vmin=vmin, vmax=vmax)
    axes[1].set_title(r"$u_{exact}$", fontsize=TITLE_FONTSIZE)
    axes[1].axis('equal')
    fig.colorbar(sc2, ax=axes[1])
    plot_boundaries(axes[1])
    # Panel 3: pointwise absolute error.
    sc3 = axes[2].scatter(y_np[:, 0], y_np[:, 1], c=error, cmap='viridis', s=2, vmin=0.0)
    axes[2].set_title(r"$|u_{exact} - u_{pred}|$", fontsize=TITLE_FONTSIZE)
    axes[2].axis('equal')
    fig.colorbar(sc3, ax=axes[2])
    plot_boundaries(axes[2])
    #plt.suptitle(f"Solution Comparison on Physical Domain (Epoch {epoch})", fontsize=14, y=0.98)
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"solution_comparison_epoch_{epoch}.png"), dpi=300)
    plt.close()
    print(f"Solution comparison plot saved to {save_dir}/solution_comparison_epoch_{epoch}.png")
