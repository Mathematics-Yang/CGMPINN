from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import ScalarFormatter
from sklearn.mixture import GaussianMixture
import os
import string
import re

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "1D_allen_cahn_plot"
PARAMETER_DIR = os.path.join(SCRIPT_DIR, "..", "1D_allen_cahn_parameter")
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "1D_allen_cahn_picture")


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

# set random seeds for reproducibility
torch.manual_seed(1224)
np.random.seed(1224)

# Problem-specific constants: Allen-Cahn equation u_t - D*u_xx + u^3 - u = f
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


def load_reference_solution() -> tuple:
    """x (N_X,), t (N_T,), u (N_T, N_X) of the exact solution on the test grid."""
    x, t = reference_axes()
    u = allen_cahn_exact(x[None, :], t[:, None])
    return x, t, u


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


# Periodic input embedding (x, t) -> (cos(pi x), sin(pi x), t) before the first layer
# (must match the training scripts)
USE_PERIODIC_EMBEDDING = True

def network_input_dim(input_dim: int) -> int:
    """Number of input features of the first layer"""
    return 3 if USE_PERIODIC_EMBEDDING else input_dim

def build_network_input(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Network input: periodic embedding (cos(pi x), sin(pi x), t) or raw (x, t)"""
    if USE_PERIODIC_EMBEDDING:
        return periodic_embedding(x, t)
    return torch.cat([x, t], dim=1)

# Hyperparameters
N_LAYERS = 4
N_LAYERS_PER_BLOCK = 2
N_BLOCKS = 3
INPUT_DIM = 2  # x + t
OUTPUT_DIM = 1
HIDDEN_DIM = 80
N_TEST = None  # unused: test points = 512 x 201 uniform grid
GRAD_WEIGHT = 0.01

# Basic component definitions
class TanhActivation(nn.Module):
    def forward(self, x):
        return torch.tanh(x)

# Test data for the 1D Allen-Cahn equation
def generate_test_data(n_test: int) -> tuple:
    """Test points = 512 x 201 uniform grid; n_test is unused"""
    return reference_test_data()

# Evaluation function for 1D Allen-Cahn equation
def evaluate_model(model, test_data: tuple, u_exact: torch.Tensor) -> tuple:
    x_test, t_test = test_data
    model.eval()
    with torch.no_grad():
        u_pred = model(x_test, t_test)
        # Standard L2 error
        l2_error = torch.sqrt(torch.mean((u_pred - u_exact) ** 2)).item()
        # L2 relative error
        u_exact_l2_norm = torch.sqrt(torch.mean(u_exact ** 2)).item()
        l2_relative_error = l2_error / u_exact_l2_norm if u_exact_l2_norm > 1e-10 else float('inf')
        # L∞ error (maximum absolute error)
        linf_error = torch.max(torch.abs(u_pred - u_exact)).item()
        # Pointwise error and predictions
        pointwise_error = torch.abs(u_pred - u_exact).numpy()
        u_pred_np = u_pred.numpy()
    return l2_error, l2_relative_error, linf_error, pointwise_error, u_pred_np

# 1. Basic PINN model for 1D Allen-Cahn equation
class PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        # Build network
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        return self.layers(input_tensor)

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u, u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)
        return torch.mean(pde_residual ** 2)

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = allen_cahn_initial_condition(x)
        return torch.mean((u_pred - u_exact) ** 2)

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

# 2. lbPINN model (adaptive loss weights) for 1D Allen-Cahn equation
class lbPINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        # Build network
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

        # Adaptive weight parameters (3 loss terms: PDE, initial, boundary)
        self.log_var_pde = nn.Parameter(torch.tensor(0.0))
        self.log_var_initial = nn.Parameter(torch.tensor(0.0))
        self.log_var_boundary = nn.Parameter(torch.tensor(0.0))
        self.reg_coeff = 0.5

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        return self.layers(input_tensor)

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

    def pde_residual(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u, u_t, u_x, u_xx = self.compute_gradients(x, t)
        return u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)

    def initial_residual(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = allen_cahn_initial_condition(x)
        return u_pred - u_exact

    def boundary_residual(self, t: torch.Tensor) -> torch.Tensor:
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

        bc1_residual = u_left - u_right
        bc2_residual = u_x_left - u_x_right
        return torch.cat([bc1_residual, bc2_residual], dim=0)

    def adaptive_loss(self, pde_data, initial_data, boundary_data) -> tuple:
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        pde_res = self.pde_residual(x_pde, t_pde)
        initial_res = self.initial_residual(x_initial, t_initial)
        boundary_res = self.boundary_residual(t_boundary)

        # Adaptive weights
        raw_weight_pde = 0.5 * torch.exp(-self.log_var_pde)
        raw_weight_initial = 0.5 * torch.exp(-self.log_var_initial)
        raw_weight_boundary = 0.5 * torch.exp(-self.log_var_boundary)

        # Weighted losses
        loss_pde = raw_weight_pde * torch.mean(pde_res ** 2)
        loss_initial = raw_weight_initial * torch.mean(initial_res ** 2)
        loss_boundary = raw_weight_boundary * torch.mean(boundary_res ** 2)

        # Regularization term
        reg_term = self.reg_coeff * (
            F.softplus(self.log_var_pde) +
            F.softplus(self.log_var_initial) +
            F.softplus(self.log_var_boundary)
        )

        # Total loss
        total_loss = loss_pde + loss_initial + loss_boundary + reg_term
        return total_loss, loss_pde, loss_initial, loss_boundary

# 3. gPINN model (gradient constraint enhancement) for 1D Allen-Cahn equation
class gPINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation, grad_weight=0.01):
        super().__init__()
        self.activation = activation
        self.grad_weight = grad_weight
        # Build network
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        return self.layers(input_tensor)

    def compute_high_order_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        # PDE residual and its gradients
        res = u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)

        res_x = torch.autograd.grad(
            outputs=res, inputs=x, grad_outputs=torch.ones_like(res),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        res_t = torch.autograd.grad(
            outputs=res, inputs=t, grad_outputs=torch.ones_like(res),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        return u_t, u_x, u_xx, res, res_x, res_t

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, res, _, _ = self.compute_high_order_gradients(x, t)
        return torch.mean(res ** 2)

    def grad_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, _, res_x, res_t = self.compute_high_order_gradients(x, t)
        grad_loss = torch.mean(res_x ** 2) + torch.mean(res_t ** 2)
        return self.grad_weight * grad_loss

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = allen_cahn_initial_condition(x)
        return torch.mean((u_pred - u_exact) ** 2)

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

        bc1_residual = u_left - u_right
        bc2_residual = u_x_left - u_x_right

        return torch.mean(bc1_residual ** 2) + torch.mean(bc2_residual ** 2)

# 4. LNN-PINN model (Lightweight Liquid Residual Gating Block) for 1D Allen-Cahn equation
class LiquidResidualBlock(nn.Module):
    """Lightweight Liquid Residual Gating Block (core of LNN-PINN)"""
    def __init__(self, hidden_dim, activation):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.linear = nn.Linear(hidden_dim, hidden_dim)

        # Learnable gating parameters
        self.alpha = nn.Parameter(torch.ones(1, hidden_dim) * 0.9)
        self.beta = nn.Parameter(torch.ones(1, hidden_dim) * 0.1)
        self.softplus = nn.Softplus()

    def forward(self, x):
        residual = x
        new_features = self.linear(x)
        new_features = self.activation(new_features)

        # Liquid gating fusion
        alpha = self.softplus(self.alpha)
        beta = self.softplus(self.beta)
        gated_features = alpha * residual + beta * new_features

        output = self.activation(gated_features)
        return output

class LNN_PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.input_layer = nn.Linear(network_input_dim(input_dim), hidden_dim)
        self.hidden_blocks = nn.ModuleList()
        for _ in range(n_layers - 1):
            self.hidden_blocks.append(LiquidResidualBlock(hidden_dim, activation))
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        x = self.input_layer(input_tensor)
        x = self.activation(x)
        for block in self.hidden_blocks:
            x = block(x)
        x = self.output_layer(x)
        return x

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

# 5. STAR-PINN model (Stacked Adaptive Residual PINN) for 1D Allen-Cahn equation
class LightweightPINNBlock(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class STAR_PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers_per_block, activation, n_blocks=3):
        super().__init__()
        self.n_blocks = n_blocks
        self.activation = activation

        # Create stacked lightweight PINN blocks
        self.pinn_blocks = nn.ModuleList([
            LightweightPINNBlock(input_dim, output_dim, hidden_dim, n_layers_per_block, activation)
            for _ in range(n_blocks)
        ])

        # Adaptive residual weights
        self.adaptive_weights = nn.Parameter(torch.ones(n_blocks - 1) * 0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)

        # Output of the first block
        current_output = self.pinn_blocks[0](input_tensor)

        # Subsequent blocks: residual fusion
        for i in range(1, self.n_blocks):
            block_output = self.pinn_blocks[i](input_tensor)
            alpha = torch.sigmoid(self.adaptive_weights[i-1])
            current_output = block_output + alpha * current_output

        return current_output

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

# 6. CGMPINN model(Curriculum-Guided GMM PINN) for 1D Allen-Cahn equation
class GMMCurriculumWeight:
    def __init__(self, n_components=4, update_interval=200, epsilon=1e-6, beta=1.0, tau_saturation=0.8, use_variance_factor=True):
        self.n_components = n_components
        self.update_interval = update_interval
        self.epsilon = epsilon
        self.beta = beta
        self.tau_saturation = tau_saturation
        self.use_variance_factor = use_variance_factor
        self.gmm = GaussianMixture(n_components=n_components, random_state=1224)
        self._last_valid_weights = None

    def compute_weights(self, residuals: torch.Tensor, tau: float) -> torch.Tensor:
        res_np = residuals.detach().cpu().numpy().reshape(-1, 1)

        try:
            self.gmm.fit(res_np)
            gamma = self.gmm.predict_proba(res_np)
            sigma_sq = self.gmm.covariances_.flatten()

            # Compute component difficulty
            res_squared = res_np.flatten() ** 2
            component_difficulty = np.array([
                np.sum(gamma[:, j] * res_squared) / (np.sum(gamma[:, j]) + self.epsilon)
                for j in range(self.n_components)
            ])

            # Normalize difficulty
            diff_min, diff_max = component_difficulty.min(), component_difficulty.max()
            if diff_max - diff_min > self.epsilon:
                normalized_diff = (component_difficulty - diff_min) / (diff_max - diff_min)
            else:
                normalized_diff = np.zeros_like(component_difficulty)

            # Curriculum learning weights
            easy_weight = np.exp(-self.beta * normalized_diff)
            hard_weight = np.exp(-self.beta * (1 - normalized_diff))
            curriculum_weight = (1 - tau) * easy_weight + tau * hard_weight

            # Variance factor
            if self.use_variance_factor:
                variance_factor = 1 / (sigma_sq + self.epsilon)
                variance_factor = variance_factor / variance_factor.max()
                effective_variance_factor = (1 - tau) * variance_factor + tau * 1.0
                component_weights = curriculum_weight * effective_variance_factor
            else:
                component_weights = curriculum_weight

            # Sample weights
            point_weights = np.sum(gamma * component_weights[np.newaxis, :], axis=1)
            self._last_valid_weights = point_weights.copy()
        except Exception as e:
            print(f"GMM training failed: {e}")
            if self._last_valid_weights is not None and len(self._last_valid_weights) == len(res_np):
                point_weights = self._last_valid_weights
            else:
                point_weights = np.ones(len(res_np))

        # Normalize weights
        point_weights = point_weights / (point_weights.mean() + self.epsilon)
        return torch.tensor(point_weights.reshape(-1, 1), dtype=torch.float32).to(residuals.device)

class ReLoBRaLoWeights:
    def __init__(self, n_losses=3, alpha=0.999, temperature=1.0, rho=0.99, device='cpu'):
        self.n_losses = n_losses
        self.alpha = alpha
        self.temperature = temperature
        self.rho = rho
        self.device = device
        self.loss_history = [[] for _ in range(n_losses)]
        self.ema_losses = None
        self.initial_losses = None
        self.weights = torch.ones(n_losses, device=device, dtype=torch.float32)

    def update(self, losses):
        losses_tensor = torch.tensor(losses, device=self.device, dtype=torch.float32)

        for i, loss in enumerate(losses):
            self.loss_history[i].append(loss)

        # Initialization
        if self.initial_losses is None:
            self.initial_losses = losses_tensor.clone()
            self.ema_losses = losses_tensor.clone()
            return

        # Update EMA losses
        self.ema_losses = self.alpha * self.ema_losses + (1 - self.alpha) * losses_tensor

        # Random lookback
        if np.random.rand() < self.rho:
            reference = self.ema_losses
        else:
            lookback_idx = np.random.randint(0, max(1, len(self.loss_history[0]) - 1))
            reference = torch.tensor(
                [self.loss_history[i][lookback_idx] for i in range(self.n_losses)],
                device=self.device, dtype=torch.float32
            )

        # Calculate relative changes and weights
        relative_losses = losses_tensor / (reference + 1e-8)
        scaled_losses = relative_losses / self.temperature
        self.weights = self.n_losses * torch.softmax(scaled_losses, dim=0)

class CGMPINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation, use_curriculum=True, gmm_kwargs=None, relobralo_kwargs=None):
        super().__init__()
        self.activation = activation
        self.use_curriculum = use_curriculum
        self.current_tau = 0.0
        self.latest_pde_loss = None
        self.latest_initial_loss = None
        self.latest_boundary_loss = None

        # Build network
        layers = [nn.Linear(network_input_dim(input_dim), hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

        # GMM curriculum learning initialization
        gmm_kwargs = gmm_kwargs or {}
        self.curriculum_weight = GMMCurriculumWeight(**gmm_kwargs)
        self.sample_weights = None

        # ReLoBRaLo initialization (3 loss terms for Allen-Cahn equation)
        relobralo_kwargs = relobralo_kwargs or {}
        self.relobralo = ReLoBRaLoWeights(**relobralo_kwargs)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = build_network_input(x, t)
        correction = self.layers(input_tensor)
        # Hard-enforce u(x, 0) = tanh(KAPPA0*cos(pi*x)) while keeping the
        # Allen-Cahn solution bounded through a tanh output parameterization.
        return torch.tanh(KAPPA0 * torch.cos(np.pi * x) + t * correction)

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple:
        u = self.forward(x, t)
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u, u_t, u_x, u_xx

    def update_curriculum_weights(self, x: torch.Tensor, t: torch.Tensor) -> None:
        if not self.use_curriculum:
            return
        u, u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)
        self.sample_weights = self.curriculum_weight.compute_weights(pde_residual, self.current_tau)

    def set_training_progress(self, current_step: int, total_steps: int) -> None:
        if total_steps == 0:
            self.current_tau = 0.0
        else:
            tau_base = total_steps * self.curriculum_weight.tau_saturation
            self.current_tau = min(current_step / tau_base, 1.0)

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u, u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t - D * u_xx + REACTION * u ** 3 - REACTION * u - allen_cahn_source(x, t)

        if self.use_curriculum and self.sample_weights is not None:
            weighted_residual = self.sample_weights.detach() * (pde_residual ** 2)
            pde_loss_val = torch.mean(weighted_residual)
        else:
            pde_loss_val = torch.mean(pde_residual ** 2)

        self.latest_pde_loss = pde_loss_val.item()
        return pde_loss_val

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = allen_cahn_initial_condition(x)
        initial_loss_val = torch.mean((u_pred - u_exact) ** 2)
        self.latest_initial_loss = initial_loss_val.item()
        return initial_loss_val

    def boundary_loss(self, t: torch.Tensor) -> torch.Tensor:
        x_left = -torch.ones_like(t, requires_grad=True).to(next(self.parameters()).device)
        u_left = self.forward(x_left, t)
        u_x_left = torch.autograd.grad(
            outputs=u_left, inputs=x_left, grad_outputs=torch.ones_like(u_left),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        x_right = torch.ones_like(t, requires_grad=True).to(next(self.parameters()).device)
        u_right = self.forward(x_right, t)
        u_x_right = torch.autograd.grad(
            outputs=u_right, inputs=x_right, grad_outputs=torch.ones_like(u_right),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        bc1_residual = u_left - u_right
        bc2_residual = u_x_left - u_x_right

        boundary_loss_val = torch.mean(bc1_residual ** 2) + torch.mean(bc2_residual ** 2)
        self.latest_boundary_loss = boundary_loss_val.item()
        return boundary_loss_val

    def compute_weighted_total_loss(self, pde_data, initial_data, boundary_data) -> torch.Tensor:
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        pde_loss_val = self.pde_loss(x_pde, t_pde)
        initial_loss_val = self.initial_loss(x_initial, t_initial)
        boundary_loss_val = self.boundary_loss(t_boundary)

        # Update ReLoBRaLo weights (3 loss terms)
        current_losses = [self.latest_pde_loss, self.latest_initial_loss, self.latest_boundary_loss]
        self.relobralo.update(current_losses)
        weights = self.relobralo.weights.detach()

        return weights[0] * pde_loss_val + weights[1] * initial_loss_val + weights[2] * boundary_loss_val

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


# Visualization function for 1D Allen-Cahn equation
def plot_comparison_group(loss_histories_list, solution_results_list, test_data, u_exact_np):
    """Comparison plot for 1D Allen-Cahn equation"""
    model_names = MODEL_NAMES
    x_test, t_test = test_data
    n_x, n_t = reference_grid_shape()

    extent = (*TIME_DOMAIN, *SPACE_DOMAIN)
    u_exact_grid = u_exact_np.reshape(n_x, n_t)

    # 1. Loss curve comparison
    plt.figure(figsize=(12, 6))
    plot_loss_histories(plt.gca(), loss_histories_list)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Loss (Log Scale)", fontsize=12)
    plt.yscale("log")
    plt.legend(fontsize=10)
    plt.tight_layout()
    save_figure("comparison_group_loss")
    plt.close()

    # 2. Solution and error comparison (2D heatmap)
    n_models = min(len(solution_results_list), len(model_names))
    fig, axes = plt.subplots(n_models, 3, figsize=(18, 4 * n_models))

    for idx in range(n_models):
        result = solution_results_list[idx]
        u_pred = result["u_pred"]
        pointwise_error = result["pointwise_error"]

        # Reshape to grid
        u_pred_grid = u_pred.reshape(n_x, n_t)
        error_grid = pointwise_error.reshape(n_x, n_t)

        # Solution comparison (heatmap)
        ax1 = axes[idx, 0]
        im1 = ax1.imshow(u_pred_grid, extent=extent, cmap=cm.jet, origin="lower", aspect="auto")
        ax1.set_xlabel("Time (t)", fontsize=10)
        ax1.set_ylabel("Position (x)", fontsize=10)
        ax1.set_title(f"{model_names[idx]} - Prediction", fontsize=12)
        plt.colorbar(im1, ax=ax1, shrink=0.8)

        # Exact solution
        ax2 = axes[idx, 1]
        im2 = ax2.imshow(u_exact_grid, extent=extent, cmap=cm.jet, origin="lower", aspect="auto")
        ax2.set_xlabel("Time (t)", fontsize=10)
        ax2.set_ylabel("Position (x)", fontsize=10)
        ax2.set_title("Exact Solution", fontsize=12)
        plt.colorbar(im2, ax=ax2, shrink=0.8)

        # Error map
        ax3 = axes[idx, 2]
        im3 = ax3.imshow(error_grid, extent=extent, cmap=cm.RdBu_r, origin="lower", aspect="auto")
        ax3.set_xlabel("Time (t)", fontsize=10)
        ax3.set_ylabel("Position (x)", fontsize=10)
        ax3.set_title(f"{model_names[idx]} - Absolute Error", fontsize=12)
        plt.colorbar(im3, ax=ax3, shrink=0.8)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    save_figure("comparison_group_solution")
    plt.close()

def plot_error_analysis_group(solution_results_list, test_data, model_names=None):
    if model_names is None:
        model_names = MODEL_NAMES
    n_models = min(len(solution_results_list), len(model_names))

    x_test_flat, t_test_flat = test_data
    n_x, n_t = reference_grid_shape()


    x_vals, t_vals = reference_axes()

    fig, axes = plt.subplots(n_models, 3, figsize=(18, 4 * n_models))

    for idx in range(n_models):
        result = solution_results_list[idx]
        error_flat = result["pointwise_error"]
        current_model = model_names[idx]

        error_grid = error_flat.reshape(n_x, n_t)

        # left column: Error distribution histogram
        ax1 = axes[idx, 0] if n_models > 1 else axes[0]
        ax1.hist(error_flat, bins=50, color='steelblue',
                 edgecolor='black', alpha=0.7, density=True)
        ax1.axvline(error_flat.mean(), color='r', linestyle='--',
                    linewidth=2, label=f'Mean: {error_flat.mean():.2e}')
        ax1.axvline(np.median(error_flat), color='orange', linestyle=':',
                    linewidth=2, label=f'Median: {np.median(error_flat):.2e}')
        ax1.set_xlabel('Absolute Error', fontsize=12)
        ax1.set_ylabel('Probability Density', fontsize=12)
        ax1.set_title(f'{current_model} - Error Distribution', fontsize=13)
        ax1.legend(fontsize=10)
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)
        x_formatter = ScalarFormatter(useMathText=True)
        x_formatter.set_scientific(True)
        x_formatter.set_powerlimits((-2, 3))
        ax1.xaxis.set_major_formatter(x_formatter)

        # middle column: Error evolution over time
        ax2 = axes[idx, 1] if n_models > 1 else axes[1]
        # Calculate mean and max error for each time point
        error_mean_over_t = np.mean(error_grid, axis=0)
        error_max_over_t = np.max(error_grid, axis=0)

        ax2.plot(t_vals, error_mean_over_t, 'b-', linewidth=2, label='Mean Error')
        ax2.fill_between(t_vals, error_mean_over_t, error_max_over_t,
                         alpha=0.3, color='blue', label='Max Error Range')
        ax2.set_xlabel('Time $t$', fontsize=12)
        ax2.set_ylabel('Error (Log Scale)', fontsize=12)
        ax2.set_title(f'{current_model} - Error Evolution', fontsize=13)
        ax2.legend(fontsize=10)
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        # right column: Error distribution over space
        ax3 = axes[idx, 2] if n_models > 1 else axes[2]
        error_mean_over_x = np.mean(error_grid, axis=1)
        error_max_over_x = np.max(error_grid, axis=1)

        ax3.plot(x_vals, error_mean_over_x, 'g-', linewidth=2, label='Mean Error')
        ax3.fill_between(x_vals, error_mean_over_x, error_max_over_x,
                         alpha=0.3, color='green', label='Max Error Range')
        ax3.set_xlabel('Position $x$', fontsize=12)
        ax3.set_ylabel('Error', fontsize=12)
        ax3.set_title(f'{current_model} - Error Distribution', fontsize=13)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    save_figure("error_analysis_group")
    plt.close()

def plot_comparison_group_plus(loss_histories_list, solution_results_list, test_data, u_exact_np):
    model_names = MODEL_NAMES
    x_test, t_test = test_data
    n_x, n_t = reference_grid_shape()
    cgmpinn_result = solution_results_list[model_names.index("CGMPINN")]
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    ax1 = axes[0]
    plot_loss_histories(ax1, loss_histories_list)
    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("Loss (Log Scale)", fontsize=12)
    ax1.set_yscale("log")
    ax1.set_title("(a) Model Training Loss Comparison", fontsize=14)
    ax1.legend(fontsize=10, loc='upper right')
    ax1.margins(x=0)

    error_flat = cgmpinn_result["pointwise_error"]
    x_test_flat, t_test_flat = test_data
    error_grid = error_flat.reshape(n_x, n_t)
    x_vals, t_vals = reference_axes()
    error_mean_over_t = np.mean(error_grid, axis=0)
    error_max_over_t = np.max(error_grid, axis=0)
    error_mean_over_x = np.mean(error_grid, axis=1)
    error_max_over_x = np.max(error_grid, axis=1)

    ax2 = axes[1]
    ax2.hist(error_flat, bins=50, color='steelblue', edgecolor='black', alpha=0.7, density=True)
    ax2.axvline(error_flat.mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {error_flat.mean():.2e}')
    ax2.axvline(np.median(error_flat), color='orange', linestyle=':', linewidth=2, label=f'Median: {np.median(error_flat):.2e}')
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

    ax3 = axes[2]
    ax3.plot(t_vals, error_mean_over_t, 'b-', linewidth=2, label='Mean Error')
    ax3.fill_between(t_vals, error_mean_over_t, error_max_over_t, alpha=0.3, color='blue', label='Max Error')
    ax3.set_xlabel('Time $t$', fontsize=12)
    ax3.set_ylabel('Absolute Error (Log Scale)', fontsize=12)
    ax3.set_title('(c) CGMPINN - Error Evolution', fontsize=14)
    ax3.legend(fontsize=10, loc='upper right')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)

    ax4 = axes[3]
    ax4.plot(x_vals, error_mean_over_x, 'g-', linewidth=2, label='Mean Error')
    ax4.fill_between(x_vals, error_mean_over_x, error_max_over_x, alpha=0.3, color='green', label='Max Error')
    ax4.set_xlabel('Position $x$', fontsize=12)
    ax4.set_ylabel('Absolute Error (Log Scale)', fontsize=12)
    ax4.set_title('(d) CGMPINN - Error Distribution', fontsize=14)
    ax4.legend(fontsize=10, loc='upper right')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.90, wspace=0.25)
    save_figure("comparison_group_plus")
    plt.close()

def find_interface_position(x_np: np.ndarray, u_np: np.ndarray) -> float:
    """Right interface of the Allen-Cahn solution: first +/- zero crossing for x >= 0 (linear interpolation)"""
    mask = x_np >= 0
    xs, us = x_np[mask], u_np[mask]
    idx = np.where((us[:-1] > 0) & (us[1:] <= 0))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    return xs[i] - us[i] * (xs[i + 1] - xs[i]) / (us[i + 1] - us[i])

def plot_ac_tracking_and_balance(loss_histories_list, solution_results_list, test_data, u_exact_np, models_dict, n_times=50, n_x=500):
    model_names = MODEL_NAMES

    fig, axes = plt.subplots(1, 4, figsize=(32, 6))

    ax1 = axes[0]
    plot_loss_histories(ax1, loss_histories_list)
    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("Loss (Log Scale)", fontsize=12)
    ax1.set_yscale("log")
    ax1.set_title("(a) Model Training Loss Comparison", fontsize=13)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # Reference solution on its own grid
    x_ref, t_ref, u_ref = load_reference_solution()
    t_indices = np.unique(np.linspace(0, len(t_ref) - 1, n_times).astype(int))
    t_vals_list = t_ref[t_indices]
    x_vals = torch.linspace(SPACE_DOMAIN[0], SPACE_DOMAIN[1], n_x).reshape(-1, 1)
    x_np = x_vals.numpy().flatten()

    # (b) Interface (zero crossing) tracking: metastable interface near x = 0.5
    interface_ref = [find_interface_position(x_ref, u_ref[k]) for k in t_indices]

    model_interface_data = {}
    for name, model in models_dict.items():
        model.eval()
        interface_pred = []
        for t_val in t_vals_list:
            t_tensor = torch.full_like(x_vals, float(t_val))
            with torch.no_grad():
                u_pred = model(x_vals, t_tensor).numpy().flatten()
            interface_pred.append(find_interface_position(x_np, u_pred))
        model_interface_data[name] = interface_pred

    ax2 = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict) + 1))
    ax2.plot(t_vals_list, interface_ref, 'k-', linewidth=2.5, label='Exact', marker='o', markersize=2)
    for idx, (name, interface_pred) in enumerate(model_interface_data.items()):
        ax2.plot(t_vals_list, interface_pred, '--', color=colors[idx+1], linewidth=1.5, label=name)
    ax2.set_xlabel('Time $t$', fontsize=12)
    ax2.set_ylabel('Interface Position $x_I$ ($x>0$)', fontsize=12)
    ax2.set_title('(b) Interface Tracking', fontsize=13)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # (c) Relative L2 error over time on the reference grid
    ax3 = axes[2]
    n_x_ref, n_t_ref = reference_grid_shape()
    u_exact_grid = u_exact_np.reshape(n_x_ref, n_t_ref)
    ref_norm_t = np.sqrt(np.mean(u_exact_grid ** 2, axis=0)) + 1e-12
    for idx, result in enumerate(solution_results_list[:len(model_names)]):
        u_pred_grid = result["u_pred"].reshape(n_x_ref, n_t_ref)
        rel_err_t = np.sqrt(np.mean((u_pred_grid - u_exact_grid) ** 2, axis=0)) / ref_norm_t
        ax3.plot(t_ref, rel_err_t, color=colors[idx+1], linewidth=1.5, label=model_names[idx])
    ax3.set_xlabel('Time $t$', fontsize=12)
    ax3.set_ylabel('Relative $L_2$ Error (Log Scale)', fontsize=12)
    ax3.set_title('(c) Relative $L_2$ Error Evolution', fontsize=13)
    ax3.set_yscale('log')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # (d) Term balance of CGMPINN at a fixed time: u_t = D u_xx + (u - u^3) + f
    target_model = models_dict["CGMPINN"]
    ax4 = axes[3]

    t_fixed = 0.5
    x_tensor = x_vals.clone().requires_grad_(True)
    t_tensor = torch.full_like(x_tensor, t_fixed).requires_grad_(True)

    u = target_model(x_tensor, t_tensor)
    u_t = torch.autograd.grad(u, t_tensor, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x_tensor, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_tensor, torch.ones_like(u_x), create_graph=True)[0]

    u_t_np = u_t.detach().numpy().flatten()
    diffusion_term = (D * u_xx).detach().numpy().flatten()                            # D * u_xx
    reaction_term = (REACTION * u - REACTION * u ** 3).detach().numpy().flatten()     # u - u^3
    source_term = allen_cahn_source(x_tensor, t_tensor).detach().numpy().flatten()   # f

    ax4.plot(x_np, u_t_np, 'k-', linewidth=2, label=r'$\partial u/\partial t$')
    ax4.plot(x_np, source_term, 'g:', linewidth=2, label=r'$f$ (Source)')
    ax4.plot(x_np, diffusion_term, 'b-.', linewidth=2, label=r'$\nu \partial^2 u/\partial x^2$ (Diff)')
    ax4.plot(x_np, reaction_term, 'r--', linewidth=2, label=r'$u - u^3$ (React)')

    ax4.fill_between(x_np, 0, reaction_term, alpha=0.1, color='red')
    ax4.fill_between(x_np, 0, diffusion_term, alpha=0.1, color='blue')

    ax4.set_xlabel('Position $x$', fontsize=12)
    ax4.set_ylabel('Term Magnitude', fontsize=12)
    ax4.set_title(f'(d) Term Balance at t={t_fixed}', fontsize=13)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.90, wspace=0.20)
    save_figure(f"ac_tracking_and_balance_nt{n_times}_nx{n_x}")
    plt.close()

def plot_ac_term_balance_detailed(model, model_name="CGMPINN", time_points=(0.25, 0.5, 1.0), n_x=300):
    x_vals = torch.linspace(SPACE_DOMAIN[0], SPACE_DOMAIN[1], n_x).reshape(-1, 1).requires_grad_(True)
    n_times = len(time_points)
    fig, axes = plt.subplots(2, n_times, figsize=(6*n_times, 8))

    subplot_labels = [f"({c})" for c in string.ascii_lowercase[:2*n_times]]
    label_idx = 0

    model = model.cpu()
    x_ref, t_ref, u_ref = load_reference_solution()

    for i, t_val in enumerate(time_points):
        t_tensor = torch.full_like(x_vals, t_val).requires_grad_(True)

        u = model(x_vals, t_tensor)
        u_t = torch.autograd.grad(u, t_tensor, torch.ones_like(u), create_graph=True)[0]
        u_x = torch.autograd.grad(u, x_vals, torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_vals, torch.ones_like(u_x), create_graph=True)[0]

        x_np = x_vals.detach().numpy().flatten()
        u_np = u.detach().numpy().flatten()
        u_t_np = u_t.detach().numpy().flatten()

        # Allen-Cahn terms: u_t - D * u_xx + u^3 - u = f
        diffusion_term = (D * u_xx).detach().numpy().flatten()
        reaction_term = (REACTION * u - REACTION * u ** 3).detach().numpy().flatten()
        source_term = allen_cahn_source(x_vals, t_tensor).detach().numpy().flatten()
        residual = u_t_np - diffusion_term - reaction_term - source_term

        # Row 1: Term Contributions
        # Rearranged for visualization: u_t = Diffusion + Reaction + Source
        ax1 = axes[0, i] if n_times > 1 else axes[0]
        ax1.plot(x_np, u_t_np, 'k-', linewidth=2, label=r'$u_t$')
        ax1.plot(x_np, diffusion_term, 'b-.', linewidth=2, label=r'$\nu u_{xx}$')
        ax1.plot(x_np, reaction_term, 'r--', linewidth=2, label=r'$u - u^3$')
        ax1.plot(x_np, source_term, 'g:', linewidth=2, label=r'$f$')

        ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
        ax1.set_xlabel('$x$', fontsize=12)
        ax1.set_ylabel('Term Value', fontsize=12)
        ax1.set_title(f'{subplot_labels[label_idx]} $t = {t_val}$: Term Balance', fontsize=12)
        label_idx += 1
        ax1.legend(fontsize=9, loc='upper right')

        # Row 2: Solution (with reference) and Total Residual
        ax2 = axes[1, i] if n_times > 1 else axes[1]
        ax2_twin = ax2.twinx()

        line1, = ax2.plot(x_np, u_np, 'g-', linewidth=2.5, label='Solution $u$')
        k_ref = int(np.argmin(np.abs(t_ref - t_val)))
        line0, = ax2.plot(x_ref, u_ref[k_ref], 'k:', linewidth=1.5, label='Exact')
        ax2.set_ylabel('$u(x,t)$', fontsize=12, color='green')
        ax2.tick_params(axis='y', labelcolor='green')

        line2, = ax2_twin.plot(x_np, residual, 'orange', linestyle='--', linewidth=1.5, label='PDE Residual')
        ax2_twin.set_ylabel('Residual Error', fontsize=12, color='orange')
        ax2_twin.tick_params(axis='y', labelcolor='orange')

        ax2_twin.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax2_twin.ticklabel_format(style='scientific', axis='y', scilimits=(-1, 1))

        ax2.set_xlabel('$x$', fontsize=12)
        ax2.set_title(f'{subplot_labels[label_idx]} $t = {t_val}$: Solution & Residual', fontsize=12)
        label_idx += 1

        lines = [line1, line0, line2]
        labels = [line.get_label() for line in lines]
        ax2.legend(lines, labels, fontsize=9, loc='upper right')

    plt.tight_layout()
    save_figure(f"ac_term_balance_detailed_{model_name}")
    plt.close()

# Main execution function
def main():
    # 1. Build the same test grid and periodic embedding used for training.
    test_data = generate_test_data(N_TEST)
    u_exact = reference_exact_solution()
    u_exact_np = u_exact.numpy()

    # 2. Configure the eight solution networks.
    common = dict(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM, hidden_dim=HIDDEN_DIM,
                  activation=TanhActivation())
    dense = dict(common, n_layers=N_LAYERS)
    # SA-PINN and SelectNet share the PINN solution architecture at inference.
    configurations = {
        "PINN": (PINN, dense),
        "lbPINN": (lbPINN, dense),
        "gPINN": (gPINN, dict(dense, grad_weight=GRAD_WEIGHT)),
        "LNN-PINN": (LNN_PINN, dense),
        "STAR-PINN": (STAR_PINN, dict(common, n_layers_per_block=N_LAYERS_PER_BLOCK, n_blocks=N_BLOCKS)),
        "SA-PINN": (PINN, dense),
        "SelectNet": (PINN, dense),
        "CGMPINN": (CGMPINN, dict(dense, relobralo_kwargs={"n_losses": 3})),
    }

    # 3. Load each model once and evaluate the saved parameters.
    models, histories, results = {}, [], []
    print(f"{'Model':<14}{'Time (s)':>12}{'L2':>14}{'Relative L2':>16}{'L-inf':>14}{'Loss':>14}")
    for name in MODEL_NAMES:
        suffix = name.lower().replace("-", "_")
        path = os.path.join(PARAMETER_DIR, f"1D_allen_cahn_tanh_adam2lbfgs_{suffix}.pth")
        model_class, kwargs = configurations[name]
        model, checkpoint = load_pinn_model(model_class, kwargs, path)
        models[name] = model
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

    # 4. Plot predictions, errors, interface tracking, and the term balance.
    plot_comparison_group(histories, results, test_data, u_exact_np)
    plot_error_analysis_group(results, test_data)
    plot_comparison_group_plus(histories, results, test_data, u_exact_np)
    for n_times in (50, 100):
        plot_ac_tracking_and_balance(histories, results, test_data, u_exact_np, models,
                                     n_times=n_times, n_x=500)
    plot_ac_term_balance_detailed(models["CGMPINN"], model_name="CGMPINN",
                                  time_points=(0.25, 0.5, 1.0), n_x=300)


if __name__ == "__main__":
    main()
