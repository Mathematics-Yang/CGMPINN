from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import cm
import matplotlib.pyplot as plt
import time
import os
import re
from copy import deepcopy
import math

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "1D_allen_cahn_SelectNet"
PARAMETER_DIR = os.path.join(SCRIPT_DIR, "..", "1D_allen_cahn_parameter")
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "1D_allen_cahn_picture")


def save_figure(name, fig=None):
    """Save a figure as a 600-dpi PDF to PICTURE_DIR as <script>_<name>.pdf."""
    os.makedirs(PICTURE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^\w.-]+", "_", f"{SCRIPT_NAME}_{name}").strip("_")
    path = os.path.normpath(os.path.join(PICTURE_DIR, f"{safe_name}.pdf"))
    (fig if fig is not None else plt.gcf()).savefig(path, format="pdf", dpi=600, bbox_inches="tight")
    print(f"Figure saved to: {path}")


# set random seeds for reproducibility
torch.manual_seed(1224)
np.random.seed(1224)

# Allen-Cahn equation parameters: u_t - D*u_xx + u^3 - u = f
D = 1e-4         # Diffusion coefficient
REACTION = 1.0   # Reaction coefficient
SPACE_DOMAIN = (-1.0, 1.0)  # Spatial domain [-1, 1] (periodic)
TIME_DOMAIN = (0.0, 1.0)    # Temporal domain [0, 1]

KAPPA0 = 1.0        # interface sharpness at t = 0
KAPPA1 = 10.0       # interface sharpness at t = 1
N_X, N_T = 512, 201  # test grid


def kappa(t):
    return KAPPA0 + (KAPPA1 - KAPPA0) * t


def allen_cahn_exact(x, t):
    """Exact solution u(x, t); works for torch tensors and numpy arrays."""
    if isinstance(x, torch.Tensor):
        return torch.tanh(kappa(t) * torch.cos(np.pi * x))
    return np.tanh(kappa(t) * np.cos(np.pi * x))


def allen_cahn_source(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Source term f = u_t - D u_xx + u^3 - u of the exact solution (closed form, differentiable)."""
    c = torch.cos(np.pi * x)
    s = torch.sin(np.pi * x)
    k = kappa(t)
    u = torch.tanh(k * c)
    sech2 = 1.0 - u ** 2
    u_t = sech2 * (KAPPA1 - KAPPA0) * c
    u_xx = -np.pi ** 2 * k * sech2 * (2.0 * k * u * s ** 2 + c)
    return u_t - D * u_xx + REACTION * u ** 3 - REACTION * u


def allen_cahn_initial_condition(x: torch.Tensor) -> torch.Tensor:
    """u(x, 0) = tanh(KAPPA0 cos(pi x))"""
    return torch.tanh(KAPPA0 * torch.cos(np.pi * x))


def periodic_embedding(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """(x, t) -> (cos(pi x), sin(pi x), t): enforces 2-periodicity in x exactly."""
    return torch.cat([torch.cos(np.pi * x), torch.sin(np.pi * x), t], dim=1)


# Uniform test grid
def reference_axes() -> tuple:
    """1D axes of the test grid: x (N_X,), t (N_T,)."""
    return np.linspace(-1.0, 1.0, N_X), np.linspace(0.0, 1.0, N_T)


def reference_grid_shape() -> tuple:
    """(n_x, n_t) of the test grid, i.e. the shape used to reshape flattened test data."""
    return N_X, N_T


def reference_test_data() -> tuple:
    """Test points, flattened with meshgrid(x, t, indexing='ij'): (N_X*N_T, 1) float32 tensors."""
    x, t = reference_axes()
    x_grid, t_grid = torch.meshgrid(torch.tensor(x, dtype=torch.float32),
                                    torch.tensor(t, dtype=torch.float32), indexing='ij')
    return x_grid.reshape(-1, 1), t_grid.reshape(-1, 1)


def reference_exact_solution() -> torch.Tensor:
    """Exact u on the test grid, aligned with reference_test_data(): (N_X*N_T, 1) float32 tensor."""
    x_test, t_test = reference_test_data()
    return allen_cahn_exact(x_test, t_test)


# Periodic input embedding (x, t) -> (cos(pi x), sin(pi x), t), applied before the first layer
# of every model (identical for all methods). It enforces periodicity in x exactly, so the
# periodic boundary loss below is kept (same code path) but becomes trivially ~0.
USE_PERIODIC_EMBEDDING = True

def network_input_dim(input_dim: int) -> int:
    """Number of input features of the first layer"""
    return 3 if USE_PERIODIC_EMBEDDING else input_dim

def build_network_input(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Network input: periodic embedding (cos(pi x), sin(pi x), t) or raw (x, t)"""
    if USE_PERIODIC_EMBEDDING:
        return periodic_embedding(x, t)
    return torch.cat([x, t], dim=1)

# Define activation function
class TanhActivation(nn.Module):
    def forward(self, x):
        return torch.tanh(x)

# 1. SelectNet model
class SelectNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.layers(build_network_input(x, t))

    def residuals(self, data):
        interior, initial, boundary_t = data
        coords = interior.detach().requires_grad_(True)
        x, t = coords.split(1, dim=1)
        u = self(x, t)
        grad = torch.autograd.grad(u.sum(), coords, create_graph=True)[0]
        u_t = grad[:, 1:2]
        u_xx = torch.autograd.grad(grad[:, 0].sum(), coords, create_graph=True)[0][:, :1]
        pde = u_t - D * u_xx + REACTION * u.pow(3) - REACTION * u - allen_cahn_source(x, t)

        x0, t0 = initial.split(1, dim=1)
        ic = self(x0, t0) - allen_cahn_initial_condition(x0)

        # Pair both periodic conditions at the same boundary times.
        left = torch.full_like(boundary_t, -1.0, requires_grad=True)
        right = torch.full_like(boundary_t, 1.0, requires_grad=True)
        u_left, u_right = self(left, boundary_t), self(right, boundary_t)
        ux_left = torch.autograd.grad(u_left.sum(), left, create_graph=True)[0]
        ux_right = torch.autograd.grad(u_right.sum(), right, create_graph=True)[0]
        return pde, ic, u_left - u_right, ux_left - ux_right


class SelectionNet(nn.Module):
    """Two ReLU layers followed by a bounded selection weight."""

    def __init__(self, input_dim, width=20, min_value=0.5, max_value=5.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1), nn.Sigmoid())
        self.min_value = min_value
        self.max_value = max_value
        # Start with unit weights for all samples.
        nn.init.zeros_(self.net[-2].weight)
        nn.init.constant_(self.net[-2].bias,
                          -math.log((max_value - 1.0) / (1.0 - min_value)))

    def forward(self, coords):
        return self.min_value + (self.max_value - self.min_value) * self.net(coords)


def weighted_fraction(weights, residual):
    """Maximize the selected error fraction with the solution held fixed."""
    squared = residual.detach().square()
    return (weights * squared).sum() / (squared.sum() + 1e-12)


class SelectionWeights(nn.Module):
    """Use one selector for the PDE and one for both initial and periodic data."""

    def __init__(self, width, penalty):
        super().__init__()
        self.pde = SelectionNet(2, width)
        self.ibc = SelectionNet(2, width)
        self.penalty = penalty

    @staticmethod
    def coordinates(data):
        interior, initial, times = data
        # Each pair of periodic endpoints represents one sample for normalization.
        periodic = torch.cat((torch.full_like(times, -1.0), times), dim=1)
        return interior, initial, periodic

    @torch.no_grad()
    def sample_weights(self, data):
        interior, initial, periodic = self.coordinates(data)
        return self.pde(interior), self.ibc(initial), self.ibc(periodic)

    def update(self, data, residuals, optimizers):
        interior, initial, periodic = self.coordinates(data)
        pde, ic, value, derivative = residuals
        pde_optimizer, ibc_optimizer = optimizers

        pde_optimizer.zero_grad(set_to_none=True)
        w = self.pde(interior)
        pde_loss = -weighted_fraction(w, pde) + (w.mean() - 1).square() / self.penalty
        pde_loss.backward()
        pde_optimizer.step()

        ibc_optimizer.zero_grad(set_to_none=True)
        wi, wb = self.ibc(initial), self.ibc(periodic)
        score = (weighted_fraction(wi, ic) + weighted_fraction(wb, value) +
                 weighted_fraction(wb, derivative))
        mean_weight = torch.cat((wi, wb)).mean()
        ibc_loss = -score + (mean_weight - 1).square() / self.penalty
        ibc_loss.backward()
        ibc_optimizer.step()


def total_loss(residuals, weights):
    pde, ic, value, derivative = residuals
    wd, wi, wb = weights
    return ((wd * pde.square()).mean() + (wi * ic.square()).mean() +
            (wb * value.square()).mean() + (wb * derivative.square()).mean())


# 2. Generate training and testing data
def generate_data(n_pde, n_initial, n_boundary, n_test=None):
    x = torch.rand(n_pde, 1) * 2 - 1
    t = torch.rand(n_pde, 1)
    interior = torch.cat((x, t), dim=1)
    x_initial = torch.rand(n_initial, 1) * 2 - 1
    initial = torch.cat((x_initial, torch.zeros_like(x_initial)), dim=1)
    boundary_t = torch.rand(n_boundary, 1)
    return (interior, initial, boundary_t), reference_test_data()


# 3. Training function (Adam)
def train_with_optimizer(model, data, selectors, loss_history, epochs, lr, selector_lr):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    selector_optimizers = (
        optim.Adam(selectors.pde.parameters(), lr=selector_lr),
        optim.Adam(selectors.ibc.parameters(), lr=selector_lr),
    )
    for step in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        residuals = model.residuals(data)
        selectors.update(data, residuals, selector_optimizers)
        loss = total_loss(residuals, selectors.sample_weights(data))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Adam loss at step {step}")
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if step % 1000 == 0 or step == epochs:
            print(f"Adam {step}/{epochs} | Total loss {loss.item():.4e}")


# 4. Training function (L-BFGS)
def train_with_lbfgs(model, data, selectors, loss_history, max_iter, lr):
    model.train()
    # The selector networks and the training points stay fixed during L-BFGS.
    selectors.requires_grad_(False)
    fixed_weights = selectors.sample_weights(data)
    optimizer = optim.LBFGS(model.parameters(), lr=lr, max_iter=1, max_eval=10,
                            history_size=100, line_search_fn="strong_wolfe")
    last_loss = float("nan")

    def closure():
        nonlocal last_loss
        optimizer.zero_grad(set_to_none=True)
        loss = total_loss(model.residuals(data), fixed_weights)
        loss.backward()
        last_loss = loss.item()
        return loss

    for step in range(1, max_iter + 1):
        optimizer.step(closure)
        if not np.isfinite(last_loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(f"Non-finite L-BFGS update at step {step}")
        loss_history.append(last_loss)
        if step % 1000 == 0 or step == max_iter:
            print(f"L-BFGS {step}/{max_iter} | Total loss {last_loss:.4e}")


# 5. Two-stage training function (Adam→L-BFGS)
def train_adam_lbfgs(model, data, selectors, loss_history, adam_epochs, lbfgs_max_iter,
                     lr_adam, lr_lbfgs, selector_lr):
    train_with_optimizer(model, data, selectors, loss_history, adam_epochs, lr_adam, selector_lr)
    train_with_lbfgs(model, data, selectors, loss_history, lbfgs_max_iter, lr_lbfgs)


# 6. Evaluation function (with multiple error metrics)
def evaluate_model(model, test_data, u_exact):
    model.eval()
    with torch.no_grad():
        u_pred = model(*test_data)
        error = (u_pred - u_exact).abs()
        l2_error = error.square().mean().sqrt().item()
        relative = l2_error / u_exact.square().mean().sqrt().item()
        linf_error = error.max().item()
    return l2_error, relative, linf_error, error.cpu().numpy(), u_pred.cpu().numpy()


# 7. Visualization Functions
def plot_loss_curves_by_activation(activation_loss_histories: dict, optim_labels: list) -> None:
    for activation_name, loss_histories in activation_loss_histories.items():
        plt.figure(figsize=(10, 6))
        for loss_history, label in zip(loss_histories, optim_labels):
            plt.plot(loss_history, label=label, linewidth=2)
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Loss (Log Scale)', fontsize=12)
        plt.yscale('log')
        plt.title(f'Training Loss Comparison (Activation: {activation_name})', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_figure(f"loss_curves_{activation_name}")
        plt.show()

def plot_solutions_by_activation_and_optimizer(
    activation_results: dict,
    test_data: tuple,
    u_exact_np: np.ndarray,
    optim_labels: list
) -> None:
    x_test, t_test = test_data
    n_x, n_t = reference_grid_shape()

    for activation_name, results in activation_results.items():
        fig, axes = plt.subplots(3, 3, figsize=(20, 14))
        fig.suptitle(f'Solution Comparison - Activation: {activation_name}', fontsize=24, y=0.99)

        for idx, optim_label in enumerate(optim_labels):
            u_pred = results[optim_label]['u_pred']

            u_pred_grid = u_pred.reshape(n_x, n_t)
            u_exact_grid = u_exact_np.reshape(n_x, n_t)
            error_grid = np.abs(u_pred_grid - u_exact_grid)
            x_grid = x_test.reshape(n_x, n_t)
            t_grid = t_test.reshape(n_x, n_t)

            ax1 = axes[idx, 0]
            im1 = ax1.pcolormesh(t_grid, x_grid, u_pred_grid, cmap=cm.jet, shading='gouraud')
            ax1.set_xlabel('Time (t)', fontsize=10)
            ax1.set_ylabel('Position (x)', fontsize=10)
            ax1.set_title(f'{optim_label} - Predicted', fontsize=12)
            plt.colorbar(im1, ax=ax1, shrink=0.6, aspect=5)

            ax2 = axes[idx, 1]
            im2 = ax2.pcolormesh(t_grid, x_grid, u_exact_grid, cmap=cm.jet, shading='gouraud')
            ax2.set_title('Exact Solution', fontsize=12)
            plt.colorbar(im2, ax=ax2, shrink=0.6, aspect=5)
            ax2.set_xlabel('Time (t)', fontsize=10)
            ax2.set_ylabel('Position (x)', fontsize=10)

            ax3 = axes[idx, 2]
            im3 = ax3.pcolormesh(t_grid, x_grid, error_grid, cmap=cm.viridis, shading='gouraud')
            ax3.set_xlabel('Time (t)', fontsize=10)
            ax3.set_ylabel('Position (x)', fontsize=10)
            ax3.set_title(f'{optim_label} - Absolute Error', fontsize=12)
            plt.colorbar(im3, ax=ax3, shrink=0.6, aspect=5)

        plt.tight_layout()
        plt.subplots_adjust(top=0.95)
        save_figure(f"solutions_{activation_name}")
        plt.show()

# 8. Main Function (Execution Flow)
def train_1D_allen_cahn_SelectNet():
    # 1. Hyperparameter Settings
    torch.set_num_threads(20)
    n_layers = 4
    input_dim = 2
    output_dim = 1
    hidden_dim = 80
    n_pde = 8000
    n_initial = 512
    n_boundary = 400
    n_test = None            # Fixed 512 x 201 test grid
    lr_adam = 0.001
    lr_lbfgs_config = {'Tanh': 1.0}
    lr_adam_lbfgs = 0.8
    epochs_adam = 20000
    max_iter_lbfgs = 20000
    adam_lbfgs_adam_epochs = 8000
    adam_lbfgs_lbfgs_iter = 12000
    selector_width = 20
    selector_lr = 1e-4
    penalty = 0.01

    # Activation Functions Dictionary
    activations = {'Tanh': TanhActivation()}
    activation_names = list(activations.keys())
    optim_labels = ['Adam (SelectNet)', 'L-BFGS (SelectNet)', 'Adam→L-BFGS (SelectNet)']

    # 2. Generate Data
    print("Generating training and testing data...")
    data, test_data = generate_data(n_pde, n_initial, n_boundary, n_test)
    u_exact = reference_exact_solution()
    u_exact_np = u_exact.numpy()

    # 3. Initialize Storage Variables
    activation_loss_histories = {}
    activation_results = {}
    activation_training_times = {}

    # 4. Train All Optimizers for Each Activation Function
    for activation_name, activation_fn in activations.items():
        print("\n" + "="*80)
        print(f"Starting Training - Activation Function: {activation_name}")
        print("="*80)
        current_loss_histories = []
        current_results = {}
        current_training_times = []
        lr_lbfgs = lr_lbfgs_config[activation_name]

        # Use identical initial parameters and collocation points for all three runs.
        initial_model = SelectNet(input_dim, output_dim, hidden_dim, n_layers, activation_fn)
        initial_selectors = SelectionWeights(selector_width, penalty)

        for idx, label in enumerate(optim_labels):
            model = deepcopy(initial_model)
            selectors = deepcopy(initial_selectors)
            history = []
            print(f"Training {SCRIPT_NAME} with {label}")
            start = time.perf_counter()

            if idx == 0:
                train_with_optimizer(model, data, selectors, history, epochs_adam, lr_adam, selector_lr)
            elif idx == 1:
                # With no Adam phase, L-BFGS keeps the initial weights fixed.
                train_with_lbfgs(model, data, selectors, history, max_iter_lbfgs, lr_lbfgs)
            else:
                train_adam_lbfgs(model, data, selectors, history, adam_lbfgs_adam_epochs,
                                 adam_lbfgs_lbfgs_iter, lr_adam, lr_adam_lbfgs, selector_lr)
            training_time = time.perf_counter() - start

            # Evaluate the objective at the final parameters after the last update.
            l2, relative, linf, _, prediction = evaluate_model(model, test_data, u_exact)
            residuals = model.residuals(data)
            final_loss = total_loss(residuals, selectors.sample_weights(data)).detach().item()
            del residuals
            if not np.isfinite([l2, relative, linf, final_loss]).all():
                raise FloatingPointError(f"Non-finite result for {label}")
            current_loss_histories.append(history)
            current_training_times.append(training_time)
            current_results[label] = {
                "l2_error": l2, "l2_relative_error": relative, "linf_error": linf,
                "final_total_loss": final_loss, "training_time": training_time, "u_pred": prediction,
            }

            # Save the Adam→L-BFGS model for comparison and error analysis.
            if idx == 2:
                complete_save_dict = {
                    'model_state_dict': model.state_dict(),
                    'loss_history': history,
                    'final_total_loss': final_loss,
                    'training_time': training_time,
                    'activation_name': activation_name,
                    'hyper_parameters': {
                        'n_layers': n_layers,
                        'hidden_dim': hidden_dim,
                        'adam_epochs': adam_lbfgs_adam_epochs,
                        'lbfgs_max_iter': adam_lbfgs_lbfgs_iter
                    }
                }
                os.makedirs(PARAMETER_DIR, exist_ok=True)
                filename = f"1D_allen_cahn_{activation_name.lower()}_adam2lbfgs_selectnet.pth"
                save_path = os.path.join(PARAMETER_DIR, filename)
                torch.save(complete_save_dict, save_path)
                print(f"Model saved to: {save_path}")

        activation_loss_histories[activation_name] = current_loss_histories
        activation_results[activation_name] = current_results
        activation_training_times[activation_name] = current_training_times

    # 5. Results Visualization
    plot_loss_curves_by_activation(activation_loss_histories, optim_labels)
    plot_solutions_by_activation_and_optimizer(activation_results, test_data, u_exact_np, optim_labels)

    # 6. Print Comprehensive Comparison Table
    print("\n" + "="*120)
    print("Allen-Cahn Equation - SelectNet Comprehensive Comparison Table")
    print("="*120)
    header = (f"{'Activation':<10} {'Optimizer':<26} {'Training Time(s)':<12} {'Standard L2 Error':<12} "
              f"{'L2 Relative Error':<12} {'L∞ Error':<12} {'Final Total Loss':<12}")
    print(header)
    print("-"*120)
    for activation_name in activation_names:
        for idx, optim_label in enumerate(optim_labels):
            results = activation_results[activation_name][optim_label]
            train_time = activation_training_times[activation_name][idx]
            print(
                f"{activation_name:<10} "
                f"{optim_label:<26} "
                f"{train_time:<12.2f} "
                f"{results['l2_error']:<12.2e} "
                f"{results['l2_relative_error']:<12.2e} "
                f"{results['linf_error']:<12.2e} "
                f"{results['final_total_loss']:<12.2e}"
            )

    # 7. Print Best Performance Ranking by L2 Error
    print("\n" + "="*100)
    print("Best Performance of Each Optimizer (Sorted by Standard L2 Error)")
    print("="*100)
    for activation_name in activation_names:
        print(f"\n【{activation_name}】")
        optim_results = []
        for optim_label, results in activation_results[activation_name].items():
            train_time = activation_training_times[activation_name][optim_labels.index(optim_label)]
            optim_results.append({
                'optimizer': optim_label,
                'train_time': train_time,
                'l2_error': results['l2_error'],
                'linf_error': results['linf_error'],
                'final_loss': results['final_total_loss']
            })
        # Sort by L2 error in ascending order
        optim_results_sorted = sorted(optim_results, key=lambda x: x['l2_error'])
        for i, res in enumerate(optim_results_sorted, 1):
            print(
                f"  Rank {i}: {res['optimizer']:<26} | Training Time: {res['train_time']:.2f}s | "
                f"L2 Error: {res['l2_error']:.2e} | L∞ Error: {res['linf_error']:.2e} | "
                f"Final Loss: {res['final_loss']:.2e}"
            )

    return activation_results


# Execute Main Function
if __name__ == "__main__":
    train_1D_allen_cahn_SelectNet()
