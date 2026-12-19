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

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "1D_allen_cahn_gPINN"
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

# 1. gPINN model
class gPINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation, grad_weight=0.01):
        super().__init__()
        self.activation = activation
        self.grad_weight = grad_weight
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        return self.layers(input_tensor)

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u,
            inputs=t,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u,
            inputs=x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x,
            inputs=x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

    def compute_high_order_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u, u_t, u_x, u_xx = self.compute_gradients(x, t)
        f = u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)

        f_x = torch.autograd.grad(
            outputs=f, inputs=x, grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        f_t = torch.autograd.grad(
            outputs=f, inputs=t, grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        return u_t, u_x, u_xx, f, f_x, f_t

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, f, _, _ = self.compute_high_order_gradients(x, t)
        return torch.mean(f ** 2)

    def grad_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, _, f_x, f_t = self.compute_high_order_gradients(x, t)
        grad_loss_x = torch.mean(f_x ** 2)
        grad_loss_t = torch.mean(f_t ** 2)
        return self.grad_weight * (grad_loss_x + grad_loss_t)

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = allen_cahn_initial_condition(x)
        initial_residual = u_pred - u_exact
        return torch.mean(initial_residual ** 2)

    def boundary_loss(self, t: torch.Tensor) -> torch.Tensor:
        x_left = -torch.ones_like(t, requires_grad=True)
        u_left = self.forward(x_left, t)
        u_x_left = torch.autograd.grad(
            outputs=u_left, inputs=x_left, grad_outputs=torch.ones_like(u_left),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        x_right = torch.ones_like(t, requires_grad=True)
        u_right = self.forward(x_right, t)
        u_x_right = torch.autograd.grad(
            outputs=u_right, inputs=x_right, grad_outputs=torch.ones_like(u_right),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        bc1_residual = u_left - u_right  # u(-1,t) = u(1,t)
        bc2_residual = u_x_left - u_x_right  # ∂u/∂x(-1,t) = ∂u/∂x(1,t)

        return torch.mean(bc1_residual ** 2) + torch.mean(bc2_residual ** 2)

    def final_total_loss(self, pde_data, initial_data, boundary_data) -> tuple[float, float, float, float, float]:
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde, t_pde).item()
            initial_loss_val = self.initial_loss(x_initial, t_initial).item()
            boundary_loss_val = self.boundary_loss(t_boundary).item()
            grad_loss_val = self.grad_loss(x_pde, t_pde).item()
            total_loss_val = pde_loss_val + initial_loss_val + boundary_loss_val + grad_loss_val

        return total_loss_val, pde_loss_val, initial_loss_val, boundary_loss_val, grad_loss_val

# 2. generate training and testing data
def generate_data(
    n_pde: int,
    n_initial: int,
    n_boundary: int,
    n_test: int
) -> tuple:
    # PDE interior points: x ∈ [-1,1], t ∈ [0,1]
    x_pde = (torch.rand(n_pde, 1) * 2 - 1).requires_grad_(True)
    t_pde = torch.rand(n_pde, 1).requires_grad_(True)
    pde_data = (x_pde, t_pde)

    # Initial condition points: t=0, x ∈ [-1,1]
    x_initial = (torch.rand(n_initial, 1) * 2 - 1).requires_grad_(True)
    t_initial = torch.zeros_like(x_initial, requires_grad=True)
    initial_data = (x_initial, t_initial)

    # Boundary condition points: t ∈ [0,1] (for x=-1 and x=1 boundaries)
    t_boundary = torch.rand(n_boundary, 1).requires_grad_(True)
    boundary_data = t_boundary

    # Test data: 512 x 201 uniform grid; n_test is unused
    x_test_flat, t_test_flat = reference_test_data()
    test_data = (x_test_flat, t_test_flat)

    return pde_data, initial_data, boundary_data, test_data

# 3. training function (Adam, with gradient loss)
def train_with_optimizer(
    model: gPINN,
    optimizer: optim.Optimizer,
    epochs: int,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list
) -> None:
    x_pde, t_pde = pde_data
    x_initial, t_initial = initial_data
    t_boundary = boundary_data

    model.train()

    for epoch in range(epochs):
        pde_loss = model.pde_loss(x_pde, t_pde)
        initial_loss = model.initial_loss(x_initial, t_initial)
        boundary_loss = model.boundary_loss(t_boundary)
        grad_loss = model.grad_loss(x_pde, t_pde)
        total_loss = pde_loss + initial_loss + boundary_loss + grad_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 1000 == 0:
            print(
                f'Epoch {epoch+1:4d} | Total Loss: {total_loss.item():.2e} | '
                f'PDE Loss: {pde_loss.item():.2e} | Initial Condition Loss: {initial_loss.item():.2e} | '
                f'Boundary Condition Loss: {boundary_loss.item():.2e} | Gradient Loss: {grad_loss.item():.2e}'
            )

# 4. training function (L-BFGS, with gradient loss)
def train_with_lbfgs(
    model: gPINN,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list,
    lr: float,
    max_iter: int
) -> None:
    x_pde, t_pde = pde_data
    x_initial, t_initial = initial_data
    t_boundary = boundary_data

    model.train()
    pde_loss_val = initial_loss_val = boundary_loss_val = grad_loss_val = 0.0

    def closure() -> torch.Tensor:
        nonlocal pde_loss_val, initial_loss_val, boundary_loss_val, grad_loss_val
        optimizer.zero_grad()
        pde_loss = model.pde_loss(x_pde, t_pde)
        initial_loss = model.initial_loss(x_initial, t_initial)
        boundary_loss = model.boundary_loss(t_boundary)
        grad_loss = model.grad_loss(x_pde, t_pde)
        total_loss = pde_loss + initial_loss + boundary_loss + grad_loss
        total_loss.backward()

        pde_loss_val = pde_loss.item()
        initial_loss_val = initial_loss.item()
        boundary_loss_val = boundary_loss.item()
        grad_loss_val = grad_loss.item()
        return total_loss

    optimizer = optim.LBFGS(
        model.parameters(),
        max_iter=1,
        max_eval=10,
        line_search_fn='strong_wolfe',
        lr=lr
    )

    for iter_idx in range(max_iter):
        total_loss = optimizer.step(closure)
        current_loss = total_loss.item()
        loss_history.append(current_loss)

        if (iter_idx + 1) % 500 == 0 or iter_idx == 0:
            print(
                f'Iteration {iter_idx+1}/{max_iter} | Total Loss: {current_loss:.2e} | '
                f'PDE Loss: {pde_loss_val:.2e} | Initial Condition Loss: {initial_loss_val:.2e} | '
                f'Boundary Condition Loss: {boundary_loss_val:.2e} | Gradient Loss: {grad_loss_val:.2e}'
            )

# 5. Two-stage training function (Adam→L-BFGS)
def train_adam_lbfgs(
    model: gPINN,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list,
    adam_epochs: int,
    lr_lbfgs: float,
    lbfgs_max_iter: int
) -> None:
    print("\n=== Stage 1: Adam Global Exploration ===")
    optimizer_adam = optim.Adam(model.parameters(), lr=0.001)
    train_with_optimizer(
        model=model,
        optimizer=optimizer_adam,
        epochs=adam_epochs,
        pde_data=pde_data,
        initial_data=initial_data,
        boundary_data=boundary_data,
        loss_history=loss_history
    )

    print("\n=== Stage 2: L-BFGS Local Refinement ===")
    train_with_lbfgs(
        model=model,
        pde_data=pde_data,
        initial_data=initial_data,
        boundary_data=boundary_data,
        loss_history=loss_history,
        lr=lr_lbfgs,
        max_iter=lbfgs_max_iter
    )

# 6. Evaluation function
def evaluate_model(
    model: gPINN,
    test_data: tuple,
    u_exact: torch.Tensor
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    x_test, t_test = test_data
    model.eval()
    with torch.no_grad():
        u_pred = model(x_test, t_test)
        l2_error = torch.sqrt(torch.mean((u_pred - u_exact) ** 2)).item()
        u_exact_l2_norm = torch.sqrt(torch.mean(u_exact ** 2)).item()
        l2_relative_error = l2_error / u_exact_l2_norm if u_exact_l2_norm > 1e-10 else float('inf')
        linf_error = torch.max(torch.abs(u_pred - u_exact)).item()
        pointwise_error = torch.abs(u_pred - u_exact).numpy()
        u_pred_np = u_pred.numpy()

    return l2_error, l2_relative_error, linf_error, pointwise_error, u_pred_np

# 7. Visualization functions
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
        fig.suptitle(f'Solution Comparison - Activation: {activation_name} (gPINN)', fontsize=24, y=0.99)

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

# 8. Main function (Execution flow)
def train_1D_allen_cahn_gPINN():
    # 1. Hyperparameter settings
    n_layers = 4
    input_dim = 2
    output_dim = 1
    hidden_dim = 80
    grad_weight = 0.01  # Gradient loss weight
    n_pde = 8000
    n_initial = 512
    n_boundary = 400
    n_test = None            # unused: test points = 512 x 201 uniform grid
    lr_lbfgs_config = {'Tanh': 1.0}
    lr_adam_lbfgs = 0.8
    epochs_adam = 20000
    max_iter_lbfgs = 20000
    adam_lbfgs_adam_epochs = 8000
    adam_lbfgs_lbfgs_iter = 12000

    # Activation functions dictionary
    activations = {'Tanh': TanhActivation()}
    activation_names = list(activations.keys())
    optim_labels = ['Adam (gPINN)', 'L-BFGS (gPINN)', 'Adam→L-BFGS (gPINN)']

    # 2. Generate data
    print("Generating training and testing data...")
    pde_data, initial_data, boundary_data, test_data = generate_data(
        n_pde=n_pde,
        n_initial=n_initial,
        n_boundary=n_boundary,
        n_test=n_test
    )
    x_test, t_test = test_data

    # Exact solution on the test grid
    u_exact = reference_exact_solution()
    u_exact_np = u_exact.numpy()

    # 3. Initialize storage variables
    activation_loss_histories = {}
    activation_results = {}
    activation_training_times = {}

    # 4. Train all optimizers for each activation function
    for activation_name, activation_fn in activations.items():
        print("\n" + "="*80)
        print(f"Starting training - Activation: {activation_name} | Allen-Cahn parameters: D={D}, reaction={REACTION}")
        print("="*80)

        current_loss_histories = []
        current_results = {}
        current_training_times = []

        # 4.1 Adam training
        print(f"\n--- {activation_name} + Adam (gPINN) ---")
        model_adam = gPINN(input_dim, output_dim, hidden_dim, n_layers, activation_fn, grad_weight=grad_weight)
        optimizer_adam = optim.Adam(model_adam.parameters(), lr=0.001)
        loss_history_adam = []
        start_time = time.time()
        train_with_optimizer(
            model=model_adam,
            optimizer=optimizer_adam,
            epochs=epochs_adam,
            pde_data=pde_data,
            initial_data=initial_data,
            boundary_data=boundary_data,
            loss_history=loss_history_adam
        )
        train_time = time.time() - start_time
        current_training_times.append(train_time)

        # Evaluate Adam
        l2_err, l2_rel_err, linf_err, _, u_pred = evaluate_model(model_adam, test_data, u_exact)
        final_total, final_pde, final_initial, final_boundary, final_grad = model_adam.final_total_loss(pde_data, initial_data, boundary_data)
        current_results['Adam (gPINN)'] = {
            'l2_error': l2_err,
            'l2_relative_error': l2_rel_err,
            'linf_error': linf_err,
            'final_total_loss': final_total,
            'final_pde_loss': final_pde,
            'final_initial_loss': final_initial,
            'final_boundary_loss': final_boundary,
            'final_grad_loss': final_grad,
            'u_pred': u_pred
        }
        current_loss_histories.append(loss_history_adam)
        print(f"Adam training time: {train_time:.2f}s | L2 error: {l2_err:.2e} | L∞ error: {linf_err:.2e}")

        # 4.2 L-BFGS training
        print(f"\n--- {activation_name} + L-BFGS (gPINN) ---")
        model_lbfgs = gPINN(input_dim, output_dim, hidden_dim, n_layers, activation_fn, grad_weight=grad_weight)
        loss_history_lbfgs = []
        start_time = time.time()
        train_with_lbfgs(
            model=model_lbfgs,
            pde_data=pde_data,
            initial_data=initial_data,
            boundary_data=boundary_data,
            loss_history=loss_history_lbfgs,
            lr=lr_lbfgs_config[activation_name],
            max_iter=max_iter_lbfgs
        )
        train_time = time.time() - start_time
        current_training_times.append(train_time)

        # Evaluate L-BFGS
        l2_err, l2_rel_err, linf_err, _, u_pred = evaluate_model(model_lbfgs, test_data, u_exact)
        final_total, final_pde, final_initial, final_boundary, final_grad = model_lbfgs.final_total_loss(pde_data, initial_data, boundary_data)
        current_results['L-BFGS (gPINN)'] = {
            'l2_error': l2_err,
            'l2_relative_error': l2_rel_err,
            'linf_error': linf_err,
            'final_total_loss': final_total,
            'final_pde_loss': final_pde,
            'final_initial_loss': final_initial,
            'final_boundary_loss': final_boundary,
            'final_grad_loss': final_grad,
            'u_pred': u_pred
        }
        current_loss_histories.append(loss_history_lbfgs)
        print(f"L-BFGS training time: {train_time:.2f}s | L2 error: {l2_err:.2e} | L∞ error: {linf_err:.2e}")

        # 4.3 Adam→L-BFGS training
        print(f"\n--- {activation_name} + Adam→L-BFGS (gPINN) ---")
        model_adam_lbfgs = gPINN(input_dim, output_dim, hidden_dim, n_layers, activation_fn, grad_weight=grad_weight)
        loss_history_adam_lbfgs = []
        start_time = time.time()
        train_adam_lbfgs(
            model=model_adam_lbfgs,
            pde_data=pde_data,
            initial_data=initial_data,
            boundary_data=boundary_data,
            loss_history=loss_history_adam_lbfgs,
            lr_lbfgs=lr_adam_lbfgs,
            adam_epochs=adam_lbfgs_adam_epochs,
            lbfgs_max_iter=adam_lbfgs_lbfgs_iter
        )
        train_time = time.time() - start_time
        current_training_times.append(train_time)

        # Evaluate Adam→L-BFGS
        l2_err, l2_rel_err, linf_err, _, u_pred = evaluate_model(model_adam_lbfgs, test_data, u_exact)
        final_total, final_pde, final_initial, final_boundary, final_grad = model_adam_lbfgs.final_total_loss(pde_data, initial_data, boundary_data)
        current_results['Adam→L-BFGS (gPINN)'] = {
            'l2_error': l2_err,
            'l2_relative_error': l2_rel_err,
            'linf_error': linf_err,
            'final_total_loss': final_total,
            'final_pde_loss': final_pde,
            'final_initial_loss': final_initial,
            'final_boundary_loss': final_boundary,
            'final_grad_loss': final_grad,
            'u_pred': u_pred
        }
        current_loss_histories.append(loss_history_adam_lbfgs)

        # Save Tanh+Adam→LBFGS model
        if activation_name == 'Tanh':
            save_path = os.path.join(PARAMETER_DIR, "1D_allen_cahn_tanh_adam2lbfgs_gpinn.pth")
            os.makedirs(PARAMETER_DIR, exist_ok=True)
            complete_save_dict = {
                'model_state_dict': model_adam_lbfgs.state_dict(),
                'loss_history': loss_history_adam_lbfgs,
                'final_total_loss': final_total,
                'training_time': train_time,
                'activation_name': activation_name,
                'hyper_parameters': {
                    'n_layers': n_layers,
                    'hidden_dim': hidden_dim,
                    'adam_epochs': adam_lbfgs_adam_epochs,
                    'lbfgs_max_iter': adam_lbfgs_lbfgs_iter
                }
            }
            torch.save(complete_save_dict, save_path)
            print(f"✅ Tanh+Adam→L-BFGS gPINN model saved to: {save_path}")

        print(f"Adam→L-BFGS training time: {train_time:.2f}s | L2 error: {l2_err:.2e} | L∞ error: {linf_err:.2e}")

        # Save current activation function results
        activation_loss_histories[activation_name] = current_loss_histories
        activation_results[activation_name] = current_results
        activation_training_times[activation_name] = current_training_times

    # 5. Results visualization
    plot_loss_curves_by_activation(activation_loss_histories, optim_labels)
    plot_solutions_by_activation_and_optimizer(activation_results, test_data, u_exact_np, optim_labels)

    # 6. Print comprehensive comparison table (including gradient loss)
    print("\n" + "="*140)
    print("1D Allen-Cahn Equation - gPINN Comprehensive Comparison Table (Including Gradient Loss)")
    print("="*140)
    header = (f"{'Activation':<10} {'Optimizer':<15} {'Training Time(s)':<12} {'Standard L2 Error':<12} "
              f"{'L2 Relative Error':<12} {'L∞ Error':<12} {'Final Total Loss':<12} {'Final Gradient Loss':<12}")
    print(header)
    print("-"*140)
    for activation_name in activation_names:
        for idx, optim_label in enumerate(optim_labels):
            results = activation_results[activation_name][optim_label]
            train_time = activation_training_times[activation_name][idx]
            print(
                f"{activation_name:<10} "
                f"{optim_label:<15} "
                f"{train_time:<12.2f} "
                f"{results['l2_error']:<12.2e} "
                f"{results['l2_relative_error']:<12.2e} "
                f"{results['linf_error']:<12.2e} "
                f"{results['final_total_loss']:<12.2e} "
                f"{results['final_grad_loss']:<12.2e}"
            )

    # 7. Print best performance for each activation function
    print("\n" + "="*120)
    print("Best performance for each optimizer (sorted by standard L2 error)")
    print("="*120)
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
                'final_loss': results['final_total_loss'],
                'final_grad_loss': results['final_grad_loss']
            })
        # Sort by L2 error in ascending order
        optim_results_sorted = sorted(optim_results, key=lambda x: x['l2_error'])
        for i, res in enumerate(optim_results_sorted, 1):
            print(
                f"  Rank {i}: {res['optimizer']:<12} | Training Time: {res['train_time']:.2f}s | "
                f"L2 Error: {res['l2_error']:.2e} | L∞ Error: {res['linf_error']:.2e} | "
                f"Final Loss: {res['final_loss']:.2e} | Final Gradient Loss: {res['final_grad_loss']:.2e}"
            )

# Execute main function
if __name__ == "__main__":
    train_1D_allen_cahn_gPINN()
