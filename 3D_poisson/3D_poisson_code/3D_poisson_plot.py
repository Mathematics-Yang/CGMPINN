from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import ScalarFormatter
import math
import os
import re

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "3D_poisson_plot"
PARAMETER_DIR = os.path.join(SCRIPT_DIR, "..", "3D_poisson_parameter")
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "3D_poisson_picture")


def save_figure(name, fig=None):
    """Save a figure as a 600-dpi PDF to PICTURE_DIR as <script>_<name>.pdf."""
    os.makedirs(PICTURE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^\w.-]+", "_", f"{SCRIPT_NAME}_{name}").strip("_")
    path = os.path.normpath(os.path.join(PICTURE_DIR, f"{safe_name}.pdf"))
    (fig if fig is not None else plt.gcf()).savefig(path, format="pdf", dpi=600, bbox_inches="tight")
    print(f"Figure saved to: {path}")



plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight'
})

# set random seed for reproducibility
torch.manual_seed(1224)
np.random.seed(1224)

# Manufactured Poisson equation on the unit cube with Dirichlet data
GAUSSIAN_RATE = 10.0


def solution_terms(coords: torch.Tensor) -> tuple:
    x, y, z = coords.split(1, dim=1)
    rho2 = (x - 0.5).square() + (y - 0.5).square() + (z - 0.5).square()
    wave = torch.sin(math.pi * x) * torch.sin(2 * math.pi * y) * torch.sin(3 * math.pi * z)
    return wave, torch.exp(-GAUSSIAN_RATE * rho2), rho2


def exact_solution(coords: torch.Tensor) -> torch.Tensor:
    """Exact solution in the cube and on all six boundary faces."""
    wave, gaussian, _ = solution_terms(coords)
    return wave + gaussian


# Define activation function
class TanhActivation(nn.Module):
    def forward(self, x):
        return torch.tanh(x)


# Generate test data
def generate_test_data(n_test):
    """Flatten the uniform grid in (x, y, z) order with z varying fastest."""
    axis = np.linspace(0.0, 1.0, n_test, dtype=np.float32)
    grid = np.meshgrid(axis, axis, axis, indexing="ij")
    return torch.from_numpy(np.stack(grid, axis=-1).reshape(-1, 3))


# Evaluate model
def evaluate_model(model, test_data, u_exact):
    model.eval()
    with torch.no_grad():
        u_pred = torch.cat([model(batch) for batch in test_data.split(16384)])
        error = (u_pred - u_exact).abs()
        l2_error = error.square().mean().sqrt().item()
        relative = l2_error / u_exact.square().mean().sqrt().item()
        linf_error = error.max().item()
    return l2_error, relative, linf_error, error.cpu().numpy(), u_pred.cpu().numpy()


# 1. PINN model
class PINN3D(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, coords):
        return self.layers(coords)

# 2. lbPINN model
class lbPINN3D(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)
        self.log_var_pde = nn.Parameter(torch.tensor(0.0))
        self.log_var_boundary = nn.Parameter(torch.tensor(0.0))

    def forward(self, coords):
        return self.layers(coords)

# 3. gPINN model
class gPINN3D(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation, grad_weight=0.01):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)
        self.grad_weight = grad_weight

    def forward(self, coords):
        return self.layers(coords)

# 4. LNN-PINN model
class LiquidResidualBlock(nn.Module):
    def __init__(self, width, activation):
        super().__init__()
        self.activation = activation
        self.linear = nn.Linear(width, width)
        self.alpha = nn.Parameter(torch.full((1, width), 0.9))
        self.beta = nn.Parameter(torch.full((1, width), 0.1))
        self.softplus = nn.Softplus()

    def forward(self, x):
        return self.activation(self.softplus(self.alpha) * x +
                               self.softplus(self.beta) * self.activation(self.linear(x)))


class LNN_PINN3D(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_blocks = nn.ModuleList([
            LiquidResidualBlock(hidden_dim, activation) for _ in range(n_layers - 1)
        ])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, coords):
        h = self.activation(self.input_layer(coords))
        for block in self.hidden_blocks:
            h = block(h)
        return self.output_layer(h)

# 5. STAR-PINN model
class LightweightPINNBlock3D(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, coords):
        return self.layers(coords)


class STAR_PINN3D(nn.Module):
    """Combine shallow subnetworks with trainable residual coefficients."""

    def __init__(self, input_dim, output_dim, hidden_dim, n_layers_per_block, activation, n_blocks=3):
        super().__init__()
        self.pinn_blocks = nn.ModuleList([
            LightweightPINNBlock3D(input_dim, output_dim, hidden_dim, n_layers_per_block, activation)
            for _ in range(n_blocks)
        ])
        self.adaptive_weights = nn.Parameter(torch.full((n_blocks - 1,), 0.5))

    def forward(self, coords):
        out = self.pinn_blocks[0](coords)
        for k in range(1, len(self.pinn_blocks)):
            out = self.pinn_blocks[k](coords) + torch.sigmoid(self.adaptive_weights[k - 1]) * out
        return out

# Model Loading Function
MODEL_NAMES = ("PINN", "lbPINN", "gPINN", "LNN-PINN", "STAR-PINN",
               "SA-PINN", "SelectNet", "CGMPINN")


def load_pinn_model(model_class, model_kwargs, weight_path, device="cpu"):
    """Load a trained solution with strict parameter and shape checks."""
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model = model_class(**model_kwargs).to(device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    return model, checkpoint


def recorded_loss(checkpoint):
    """Return each measured training loss at its original optimizer step."""
    history = checkpoint.get("loss_history", [])
    if not history:
        return None
    if isinstance(history[0], dict):
        history = [item["total"] for item in history]

    steps = checkpoint.get("loss_steps")
    if steps is None:
        params = checkpoint.get("hyper_parameters", {})
        adam = params.get("adam_epochs", 0)
        total = adam + params.get("lbfgs_max_iter", 0)
        if total and len(history) != total:
            # The archived runs logged step 1 of each stage and every 100th step.
            steps = sorted({1, adam + 1, *range(100, total + 1, 100)})
        else:
            steps = range(1, len(history) + 1)
    if len(steps) != len(history):
        raise ValueError("Loss values and iteration numbers have different lengths")
    return np.asarray(steps), np.asarray(history, dtype=float)


# Visualization Functions
# Fixed colors: the six original methods keep the colors of the other benchmarks.
METHOD_COLORS = {"PINN": "C0", "lbPINN": "C1", "gPINN": "C2", "LNN-PINN": "C3",
                 "STAR-PINN": "C4", "SA-PINN": "C6", "SelectNet": "C9", "CGMPINN": "C5"}


def plot_loss_histories(ax, histories):
    """Plot all loss curves at the iterations recorded for every method."""
    available = [series for series in histories if series is not None]
    common = set(available[0][0].tolist()) if available else set()
    for steps, _ in available[1:]:
        common &= set(steps.tolist())
    for name, series in zip(MODEL_NAMES, histories):
        if series is not None:
            steps, losses = series
            keep = np.isin(steps, sorted(common))
            ax.semilogy(steps[keep], losses[keep], label=name, linewidth=2,
                        color=METHOD_COLORS[name])


def plot_comparison_group(loss_histories_list, solution_results_list, test_data, u_exact_np):
    """Compare training losses and the central z slice of the solution."""
    axis = torch.unique(test_data[:, 0]).cpu().numpy()
    n_test = len(axis)
    mid = n_test // 2
    x_grid, y_grid = np.meshgrid(axis, axis, indexing='ij')
    u_exact_grid = u_exact_np.reshape(n_test, n_test, n_test)[:, :, mid]

    # 1. Loss Curve Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_loss_histories(ax, loss_histories_list)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss (Log Scale)", fontsize=12)
    ax.legend(fontsize=10)
    fig.tight_layout()
    save_figure("comparison_group_loss", fig)
    plt.show()
    plt.close(fig)

    # 2. Solution and Error Comparison
    n_models = len(MODEL_NAMES)
    fig, axes = plt.subplots(n_models, 3, figsize=(18, 4.6 * n_models))
    limits = dict(vmin=u_exact_grid.min(), vmax=u_exact_grid.max())
    for i, (name, result) in enumerate(zip(MODEL_NAMES, solution_results_list)):
        u_pred_grid = result['u_pred'].reshape(n_test, n_test, n_test)[:, :, mid]
        error_grid = np.abs(u_pred_grid - u_exact_grid)
        panels = [(u_pred_grid, f'{name} - Predicted', cm.jet, limits),
                  (u_exact_grid, f'Exact Solution at z = {axis[mid]:.2f}', cm.jet, limits),
                  (error_grid, f'{name} - Absolute Error', cm.viridis, dict(vmin=0))]
        for ax, (values, title, cmap, bounds) in zip(axes[i], panels):
            im = ax.pcolormesh(x_grid, y_grid, values, cmap=cmap, shading='gouraud', **bounds)
            ax.set(xlabel='x', ylabel='y', title=title, aspect='equal')
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    save_figure("comparison_group_solution", fig)
    plt.show()
    plt.close(fig)


def plot_error_analysis_group(solution_results_list, test_data, model_names=None):
    """Use all grid points for the distribution and each family of parallel slices."""
    if model_names is None:
        model_names = MODEL_NAMES
    axis = torch.unique(test_data[:, 0]).cpu().numpy()
    n_test = len(axis)
    fig, axes = plt.subplots(len(model_names), 4, figsize=(22, 4 * len(model_names)), squeeze=False)
    for row, name, result in zip(axes, model_names, solution_results_list):
        error = result['pointwise_error'].reshape(n_test, n_test, n_test)
        ax = row[0]
        ax.hist(error.ravel(), bins=50, color='steelblue', alpha=0.8, edgecolor='white')
        ax.axvline(error.mean(), color='red', linestyle='--', label=f'Mean: {error.mean():.2e}')
        ax.axvline(np.median(error), color='green', linestyle=':', label=f'Median: {np.median(error):.2e}')
        ax.set(xlabel='Absolute Error', ylabel='Frequency', title=f'{name} - Error Distribution')
        ax.ticklabel_format(style='sci', axis='x', scilimits=(-2, 2))
        ax.legend()
        for dim, (coord, color) in enumerate(zip('xyz', ['blue', 'green', 'purple'])):
            ax = row[dim + 1]
            slices = np.moveaxis(error, dim, 0).reshape(n_test, -1)
            rms = np.sqrt(np.mean(slices ** 2, axis=1))
            ax.plot(axis, slices.mean(axis=1), color=color, linewidth=2, label='Mean Error')
            ax.fill_between(axis, slices.min(axis=1), slices.max(axis=1),
                            color=color, alpha=0.18, label='Error Range')
            ax.plot(axis, rms, 'k--', linewidth=1.5, label='RMS Error')
            ax.set(xlabel=coord, ylabel='Absolute Error', title=f'{name} - Slices along {coord}')
            ax.ticklabel_format(style='sci', axis='y', scilimits=(-2, 2))
            ax.grid(True, alpha=0.3)
            ax.legend()
    fig.tight_layout()
    save_figure("error_analysis_group", fig)
    plt.show()
    plt.close(fig)


def plot_comparison_group_plus(loss_histories_list, solution_results_list, test_data):
    """(a) training loss of all methods; (b)-(d) error of CGMPINN on the test grid."""
    axis = torch.unique(test_data[:, 0]).cpu().numpy()
    n_test = len(axis)
    error_flat = solution_results_list[MODEL_NAMES.index("CGMPINN")]["pointwise_error"].ravel()
    error = error_flat.reshape(n_test, n_test, n_test)
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    ax1 = axes[0]
    plot_loss_histories(ax1, loss_histories_list)
    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("Loss (Log Scale)", fontsize=12)
    ax1.set_yscale("log")
    ax1.set_title("(a) Model Training Loss Comparison", fontsize=14)
    ax1.legend(fontsize=10, loc='upper right')
    ax1.margins(x=0)

    ax2 = axes[1]
    ax2.hist(error_flat, bins=50, color='steelblue', edgecolor='black', alpha=0.7, density=True)
    ax2.axvline(error_flat.mean(), color='r', linestyle='--', linewidth=2,
                label=f'Mean: {error_flat.mean():.2e}')
    ax2.axvline(np.median(error_flat), color='orange', linestyle=':', linewidth=2,
                label=f'Median: {np.median(error_flat):.2e}')
    ax2.set_xlabel('Absolute Error', fontsize=12)
    ax2.set_ylabel('Probability Density', fontsize=12)
    ax2.set_title('(b) CGMPINN - Error Distribution', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    x_formatter = ScalarFormatter(useMathText=True)
    x_formatter.set_scientific(True)
    x_formatter.set_powerlimits((-2, 3))
    ax2.xaxis.set_major_formatter(x_formatter)

    # Mean and maximum of the absolute error over each plane x = const and y = const.
    panels = [(axes[2], 0, 'b', 'blue', 'Position $x$', '(c) CGMPINN - Error Evolution'),
              (axes[3], 1, 'g', 'green', 'Position $y$', '(d) CGMPINN - Error Distribution')]
    for ax, dim, line, color, xlabel, title in panels:
        planes = np.moveaxis(error, dim, 0).reshape(n_test, -1)
        mean_error, max_error = planes.mean(axis=1), planes.max(axis=1)
        ax.plot(axis, mean_error, f'{line}-', linewidth=2, label='Mean Error')
        ax.fill_between(axis, mean_error, max_error, alpha=0.3, color=color, label='Max Error')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel('Absolute Error (Log Scale)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(fontsize=10, loc='upper right')
        ax.set_yscale('log')
        ax.set_xlim(axis[0], axis[-1])
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.90, wspace=0.25)
    save_figure("comparison_group_plus", fig)
    plt.show()
    plt.close(fig)


# Main Evaluation Script
def main():
    # 1. Hyperparameter Settings
    INPUT_DIM = 3
    OUTPUT_DIM = 1
    HIDDEN_DIM = 80
    N_LAYERS = 4
    N_LAYERS_PER_BLOCK = 2
    N_BLOCKS = 3
    GRAD_WEIGHT = 0.01
    N_TEST = 41

    # 2. Generate Test Data
    test_data = generate_test_data(N_TEST)
    u_exact = exact_solution(test_data)
    u_exact_np = u_exact.numpy()
    common = dict(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM, hidden_dim=HIDDEN_DIM,
                  activation=TanhActivation())
    dense = dict(common, n_layers=N_LAYERS)
    # SA-PINN, SelectNet and CGMPINN use the same solution network as PINN.
    configurations = {
        "PINN": (PINN3D, dense),
        "lbPINN": (lbPINN3D, dense),
        "gPINN": (gPINN3D, dict(dense, grad_weight=GRAD_WEIGHT)),
        "LNN-PINN": (LNN_PINN3D, dense),
        "STAR-PINN": (STAR_PINN3D, dict(common, n_layers_per_block=N_LAYERS_PER_BLOCK, n_blocks=N_BLOCKS)),
        "SA-PINN": (PINN3D, dense),
        "SelectNet": (PINN3D, dense),
        "CGMPINN": (PINN3D, dense),
    }

    # 3. Load each model once and evaluate the saved parameters.
    histories, results = [], []
    print(f"{'Model':<14}{'Time (s)':>12}{'L2':>14}{'Relative L2':>16}{'L-inf':>14}{'Loss':>14}")
    for name in MODEL_NAMES:
        suffix = name.lower().replace("-", "_")
        path = os.path.join(PARAMETER_DIR, f"3D_poisson_tanh_adam2lbfgs_{suffix}.pth")
        model_class, kwargs = configurations[name]
        model, checkpoint = load_pinn_model(model_class, kwargs, path)
        histories.append(recorded_loss(checkpoint))
        l2, relative, linf, error, prediction = evaluate_model(model, test_data, u_exact)
        results.append({"u_pred": prediction, "pointwise_error": error})
        seconds = checkpoint.get("training_time")
        total = checkpoint.get("final_total_loss")
        time_text = f"{seconds:.1f}" if seconds is not None else "N/A"
        loss_text = f"{total:.4e}" if total is not None else "N/A"
        print(f"{name:<14}{time_text:>12}{l2:>14.4e}{relative:>16.4e}{linf:>14.4e}{loss_text:>14}")
        if histories[-1] is None:
            print(f"{name} has no recorded loss history. Skipping its loss curve.")

    # 4. Plot predictions and errors.
    plot_comparison_group(histories, results, test_data, u_exact_np)
    plot_error_analysis_group(results, test_data)
    plot_comparison_group_plus(histories, results, test_data)


if __name__ == "__main__":
    main()
