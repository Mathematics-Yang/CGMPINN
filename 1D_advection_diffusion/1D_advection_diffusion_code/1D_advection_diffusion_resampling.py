from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import time
from sklearn.mixture import GaussianMixture
import os
import re

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "1D_advection_diffusion_resampling"
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "1D_advection_diffusion_picture")


def save_figure(name, fig=None):
    """Save a figure as a 600-dpi PDF to PICTURE_DIR as <script>_<name>.pdf."""
    os.makedirs(PICTURE_DIR, exist_ok=True)
    safe_name = re.sub(r"[^\w.-]+", "_", f"{SCRIPT_NAME}_{name}").strip("_")
    path = os.path.normpath(os.path.join(PICTURE_DIR, f"{safe_name}.pdf"))
    (fig if fig is not None else plt.gcf()).savefig(path, format="pdf", dpi=600, bbox_inches="tight")
    print(f"Figure saved to: {path}")


# set random seeds for reproducibility
def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

# advective-diffusion equation parameters
BETA = 1.0
NU = 1e-2
SPACE_DOMAIN = (-1.0, 1.0)
TIME_DOMAIN = (0.0, 1.0)

class TanhActivation(nn.Module):
    def forward(self, x):
        return torch.tanh(x)

# PINN model
class PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = torch.cat([x, t], dim=1)
        return self.layers(input_tensor)

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return u_t, u_x, u_xx

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t + BETA * u_x - NU * u_xx
        return torch.mean(pde_residual ** 2)

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = -torch.sin(np.pi * x)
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

        bc1_residual = u_left - u_right
        bc2_residual = u_x_left - u_x_right

        return torch.mean(bc1_residual ** 2) + torch.mean(bc2_residual ** 2)

    def final_total_loss(self, pde_data, initial_data, boundary_data) -> tuple[float, float, float, float]:
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde, t_pde).item()
            initial_loss_val = self.initial_loss(x_initial, t_initial).item()
            boundary_loss_val = self.boundary_loss(t_boundary).item()
            total_loss_val = pde_loss_val + initial_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, initial_loss_val, boundary_loss_val

# Lightweight PINN block (basic module of STAR-PINN)
class LightweightPINNBlock(nn.Module):
    """Lightweight PINN block for stacking in STAR-PINN"""
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation):
        super().__init__()
        self.activation = activation
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

# STAR-PINN model
class STAR_PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers_per_block, activation, n_blocks=3):
        super().__init__()
        self.n_blocks = n_blocks  # Number of stacked PINN blocks
        self.activation = activation

        # Create stacked lightweight PINN blocks
        self.pinn_blocks = nn.ModuleList([
            LightweightPINNBlock(input_dim, output_dim, hidden_dim, n_layers_per_block, activation)
            for _ in range(n_blocks)
        ])

        # Adaptive residual weights (trainable)
        self.adaptive_weights = nn.Parameter(torch.ones(n_blocks - 1) * 0.5)  # α1, α2,...α(n_blocks-1)

    # Forward pass: stacked residual fusion + adapt to x,t dual inputs
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = torch.cat([x, t], dim=1)

        current_output = self.pinn_blocks[0](input_tensor)

        for i in range(1, self.n_blocks):
            block_output = self.pinn_blocks[i](input_tensor)
            # Adaptive weight fusion (weights constrained in [0,1] range)
            alpha = torch.sigmoid(self.adaptive_weights[i-1])  # Ensure weights are non-negative and reasonable
            current_output = block_output + alpha * current_output

        return current_output

    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return u_t, u_x, u_xx

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t + BETA * u_x - NU * u_xx
        return torch.mean(pde_residual ** 2)

    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        u_pred = self.forward(x, t0)
        u_exact = -torch.sin(np.pi * x)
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

    def final_total_loss(self, pde_data, initial_data, boundary_data) -> tuple[float, float, float, float]:
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde, t_pde).item()
            initial_loss_val = self.initial_loss(x_initial, t_initial).item()
            boundary_loss_val = self.boundary_loss(t_boundary).item()
            total_loss_val = pde_loss_val + initial_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, initial_loss_val, boundary_loss_val

class AdaptiveLossWeights:
    """
    self-adaptive loss weights base class
    """
    def __init__(self, n_losses=3, device='cpu'):
        super().__init__()
        self.n_losses = n_losses  # number of loss components
        self.device = device      # device for storing weights
        self.weights = torch.ones(n_losses, device=device, dtype=torch.float32)  # initial weights (equal)

class ReLoBRaLoWeights(AdaptiveLossWeights):
    def __init__(self, n_losses=3, alpha=0.999, temperature=1.0,
                 rho=0.99, device='cpu'):
        super().__init__(n_losses, device)
        self.alpha = alpha           # EMA decay factor
        self.temperature = temperature  # softmax temperature
        self.rho = rho               # random backtracking probability

        # sort of historical losses for random backtracking
        self.loss_history = [[] for _ in range(n_losses)]
        self.ema_losses = None
        self.initial_losses = None

    def update(self, losses):
        losses_tensor = torch.tensor(losses, device=self.device, dtype=torch.float32)

        for i, loss in enumerate(losses):
            self.loss_history[i].append(loss)

        # initialization: set initial losses and EMA to the first observed losses
        if self.initial_losses is None:
            self.initial_losses = losses_tensor.clone()
            self.ema_losses = losses_tensor.clone()
            return

        # update EMA losses
        self.ema_losses = self.alpha * self.ema_losses + (1 - self.alpha) * losses_tensor

        # compute reference losses for weight calculation
        if np.random.rand() < self.rho:
            reference = self.ema_losses
        else:
            # choose a random historical loss for each component
            lookback_idx = np.random.randint(0, max(1, len(self.loss_history[0]) - 1))
            reference = torch.tensor(
                [self.loss_history[i][lookback_idx] for i in range(self.n_losses)],
                device=self.device, dtype=torch.float32
            )

        relative_losses = losses_tensor / (reference + 1e-8)
        scaled_losses = relative_losses / self.temperature
        self.weights = self.n_losses * torch.softmax(scaled_losses, dim=0)

# GMM Curriculum Learning Weight Calculator (from easy to hard)
class GMMCurriculumWeight:
    def __init__(self, n_components=4, update_interval=200, epsilon=1e-6,
                 beta=1.0,   # CL intensity factor
                 tau_saturation=0.8,
                 use_variance_factor=False,
                 random_state=1224):
        """
        Initialize GMM Curriculum Learning Weight Calculator (from easy to hard)
        :param n_components: Number of Gaussian components K
        :param update_interval: Weight update interval
        :param epsilon: Small value to prevent division by zero
        :param beta: Intensity coefficient for curriculum learning (larger beta = sharper difficulty transition)
        :param tau_saturation: Tau saturation point (default 0.8, tau reaches 1 at 80% of total steps)
        :param use_variance_factor: Whether to use variance factor for weight optimization
        :param random_state: Random seed of the GMM initialization
        """
        self.n_components = n_components
        self.update_interval = update_interval
        self.epsilon = epsilon
        self.beta = beta
        self.tau_saturation = tau_saturation
        self.use_variance_factor = use_variance_factor
        self.gmm = GaussianMixture(n_components=n_components, random_state=random_state)
        self._last_valid_weights = None  # Initialize valid weight cache

    def compute_weights(self, residuals: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Calculate weights based on residuals and training progress (core: tau controls transition from easy to hard)
        :param residuals: PDE residual tensor (n_pde, 1)
        :param tau: Training progress (0=initial, 1=final)
        :return: Weight tensor for each collocation point (n_pde, 1)
        """
        res_np = residuals.detach().cpu().numpy().reshape(-1, 1)

        try:
            # 1. Fit residual distribution with GMM
            self.gmm.fit(res_np)
            gamma = self.gmm.predict_proba(res_np)  # (n_pde, K) posterior probability
            sigma_sq = self.gmm.covariances_.flatten()  # (K,) variance of each component

            # 2. Calculate component difficulty using posterior probability weighting (more accurate difficulty assessment)
            res_squared = res_np.flatten() ** 2
            component_difficulty = np.array([
                np.sum(gamma[:, j] * res_squared) / (np.sum(gamma[:, j]) + self.epsilon)
                for j in range(self.n_components)
            ])

            # 3. Normalize difficulty to [0, 1] (handle edge cases to prevent division by zero)
            diff_min, diff_max = component_difficulty.min(), component_difficulty.max()
            if diff_max - diff_min > self.epsilon:
                normalized_diff = (component_difficulty - diff_min) / (diff_max - diff_min)
            else:
                normalized_diff = np.zeros_like(component_difficulty)

            # 4. Curriculum learning weights (larger beta increases discrimination)
            easy_weight = np.exp(-self.beta * normalized_diff)  # Easy sample weight: low difficulty → high weight
            hard_weight = np.exp(-self.beta * (1 - normalized_diff))  # Hard sample weight: high difficulty → high weight

            # 5. Smooth transition controlled by tau (from easy to hard)
            curriculum_weight = (1 - tau) * easy_weight + tau * hard_weight

            # 6. Optional variance factor (improves stability in early training, weakens with increasing tau)
            if self.use_variance_factor:
                variance_factor = 1 / (sigma_sq + self.epsilon)
                variance_factor = variance_factor / variance_factor.max()  # Normalize variance factor
                effective_variance_factor = (1 - tau) * variance_factor + tau * 1.0  # Smoothly weaken variance influence
                component_weights = curriculum_weight * effective_variance_factor
            else:
                component_weights = curriculum_weight

            # 7. Sample weights = weighted sum of posterior probability × component weights
            point_weights = np.sum(gamma * component_weights[np.newaxis, :], axis=1)
            self._last_valid_weights = point_weights.copy()  # Update valid weight cache

        except Exception as e:
            print(f"GMM training failed: {e}")
            # Exception handling: use last valid weights or all-one weights
            if self._last_valid_weights is not None and len(self._last_valid_weights) == len(res_np):
                point_weights = self._last_valid_weights
            else:
                point_weights = np.ones(len(res_np))

        # 8. Normalize weights (ensure mean=1, preserve overall loss scale)
        point_weights = point_weights / (point_weights.mean() + self.epsilon)

        # Convert to torch tensor and return (match input device)
        return torch.tensor(point_weights.reshape(-1, 1), dtype=torch.float32).to(residuals.device)

# CGMPINN model
class CGMPINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers, activation,
                 use_curriculum=True, gmm_kwargs=None,
                 use_relobralo=True, relobralo_kwargs=None):
        super().__init__()
        self.activation = activation
        self.use_curriculum = use_curriculum  # Curriculum learning switch
        self.use_relobralo = use_relobralo    # ReLoBRaLo adaptive weight switch
        self.total_train_steps = 0  # Record total training steps (for tau calculation)
        self.current_tau = 0.0     # Current training progress

        # Build network structure
        layers = [nn.Linear(input_dim, hidden_dim), self.activation]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), self.activation])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.layers = nn.Sequential(*layers)

        # Initialize curriculum learning weight calculator
        if self.use_curriculum:
            gmm_kwargs = gmm_kwargs or {}
            self.curriculum_weight = GMMCurriculumWeight(**gmm_kwargs)
            self.sample_weights = None

        # Cache latest loss components
        self.latest_pde_loss = None
        self.latest_initial_loss = None
        self.latest_boundary_loss = None

        # Initialize ReLoBRaLo adaptive loss weight calculator
        if self.use_relobralo:
            relobralo_kwargs = relobralo_kwargs or {}
            model_device = next(self.parameters()).device
            relobralo_kwargs['device'] = model_device
            self.relobralo = ReLoBRaLoWeights(**relobralo_kwargs)

    def update_curriculum_weights(self, x: torch.Tensor, t: torch.Tensor) -> None:
        """Update curriculum learning weights"""
        if not self.use_curriculum:
            return
        # Calculate advection-diffusion equation residuals
        u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t + BETA * u_x - NU * u_xx
        # Calculate weights based on current training progress tau
        self.sample_weights = self.curriculum_weight.compute_weights(pde_residual, self.current_tau)

    def set_training_progress(self, current_step: int, total_steps: int) -> None:
        """Set training progress tau = current_step / total_steps"""
        if not self.use_curriculum:
            return
        if total_steps == 0:
            self.current_tau = 0.0
        else:
            tau_base = total_steps * self.curriculum_weight.tau_saturation
            self.current_tau = min(current_step / tau_base, 1.0)

    # Forward propagation
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        input_tensor = torch.cat([x, t], dim=1)
        return self.layers(input_tensor)

    # Compute partial derivatives
    def compute_gradients(self, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = self.forward(x, t)
        # First-order time derivative u_t
        u_t = torch.autograd.grad(
            outputs=u, inputs=t, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        # First-order spatial derivative u_x
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        # Second-order spatial derivative u_xx
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        return u_t, u_x, u_xx

    # Advection-diffusion equation PDE loss
    def pde_loss(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Advection-diffusion equation loss: u_t + βu_x - νu_xx = 0"""
        u_t, u_x, u_xx = self.compute_gradients(x, t)
        pde_residual = u_t + BETA * u_x - NU * u_xx

        if self.use_curriculum and self.sample_weights is not None:
            weighted_residual = self.sample_weights.detach() * (pde_residual ** 2)
            pde_loss_val = torch.mean(weighted_residual)
        else:
            pde_loss_val = torch.mean(pde_residual ** 2)

        self.latest_pde_loss = pde_loss_val.item()
        return pde_loss_val

    # Initial condition loss
    def initial_loss(self, x: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
        """Initial condition: u(x, 0) = -sin(πx)"""
        u_pred = self.forward(x, t0)
        u_exact = -torch.sin(np.pi * x)  # Analytical initial condition
        initial_residual = u_pred - u_exact
        initial_loss_val = torch.mean(initial_residual ** 2)

        self.latest_initial_loss = initial_loss_val.item()
        return initial_loss_val

    # Boundary condition loss (periodic boundary conditions)
    def boundary_loss(self, t: torch.Tensor) -> torch.Tensor:
        """
        Periodic boundary conditions:
        1. u(-1, t) = u(1, t)
        2. ∂u/∂x(-1, t) = ∂u/∂x(1, t)
        """
        # Left boundary x=-1
        x_left = -torch.ones_like(t, requires_grad=True)
        u_left = self.forward(x_left, t)
        # Compute first-order derivative at left boundary
        u_x_left = torch.autograd.grad(
            outputs=u_left, inputs=x_left, grad_outputs=torch.ones_like(u_left),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        # Right boundary x=1
        x_right = torch.ones_like(t, requires_grad=True)
        u_right = self.forward(x_right, t)
        # Compute first-order derivative at right boundary
        u_x_right = torch.autograd.grad(
            outputs=u_right, inputs=x_right, grad_outputs=torch.ones_like(u_right),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        # Boundary residuals
        bc1_residual = u_left - u_right  # u(-1,t) = u(1,t)
        bc2_residual = u_x_left - u_x_right  # ∂u/∂x(-1,t) = ∂u/∂x(1,t)

        boundary_loss_val = torch.mean(bc1_residual ** 2) + torch.mean(bc2_residual ** 2)
        self.latest_boundary_loss = boundary_loss_val.item()

        return boundary_loss_val

    def compute_weighted_total_loss(self, pde_data, initial_data, boundary_data) -> torch.Tensor:
        """Compute weighted total loss"""
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        pde_loss_val = self.pde_loss(x_pde, t_pde)
        initial_loss_val = self.initial_loss(x_initial, t_initial)
        boundary_loss_val = self.boundary_loss(t_boundary)

        if self.use_relobralo:
            current_losses = [self.latest_pde_loss, self.latest_initial_loss, self.latest_boundary_loss]
            self.relobralo.update(current_losses)
            weights = self.relobralo.weights.detach()
            return (
                weights[0] * pde_loss_val +
                weights[1] * initial_loss_val +
                weights[2] * boundary_loss_val
            )
        else:
            return pde_loss_val + initial_loss_val + boundary_loss_val

    # Compute final total loss (for evaluation)
    def final_total_loss(self, pde_data, initial_data, boundary_data) -> tuple[float, float, float, float]:
        """Calculate final total loss and its components"""
        x_pde, t_pde = pde_data
        x_initial, t_initial = initial_data
        t_boundary = boundary_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde, t_pde).item()
            initial_loss_val = self.initial_loss(x_initial, t_initial).item()
            boundary_loss_val = self.boundary_loss(t_boundary).item()

            if self.use_relobralo:
                weights = self.relobralo.weights.detach().cpu().numpy()
                total_loss_val = (
                    weights[0] * pde_loss_val +
                    weights[1] * initial_loss_val +
                    weights[2] * boundary_loss_val
                )
            else:
                total_loss_val = pde_loss_val + initial_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, initial_loss_val, boundary_loss_val

# Generate training and testing data
def generate_data(
    n_pde: int,
    n_initial: int,
    n_boundary: int,
    n_test: int
) -> tuple:
    # PDE collocation points: x∈[-1,1], t∈[0,1]
    x_pde = (torch.rand(n_pde, 1) * 2 - 1).detach().requires_grad_(True)
    t_pde = torch.rand(n_pde, 1).detach().requires_grad_(True)
    pde_data = (x_pde, t_pde)

    # Initial condition collocation points: x∈[-1,1], t=0
    x_initial = (torch.rand(n_initial, 1) * 2 - 1).detach().requires_grad_(True)
    t_initial = torch.zeros(n_initial, 1).detach().requires_grad_(True)
    initial_data = (x_initial, t_initial)

    # Boundary condition collocation points: t∈[0,1]
    t_boundary = torch.rand(n_boundary, 1).detach().requires_grad_(True)
    boundary_data = t_boundary

    # Test data: grid over x∈[-1,1], t∈[0,1] (no gradients required)
    x_test = torch.linspace(SPACE_DOMAIN[0], SPACE_DOMAIN[1], n_test).reshape(-1, 1)
    t_test = torch.linspace(TIME_DOMAIN[0], TIME_DOMAIN[1], n_test).reshape(-1, 1)
    x_test_grid, t_test_grid = torch.meshgrid(x_test.squeeze(), t_test.squeeze(), indexing='ij')
    x_test_flat = x_test_grid.reshape(-1, 1)
    t_test_flat = t_test_grid.reshape(-1, 1)
    test_data = (x_test_flat, t_test_flat)

    return pde_data, initial_data, boundary_data, test_data

# Adam training function (PINN and STAR-PINN)
def train_with_optimizer(
    model: PINN | STAR_PINN,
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
        total_loss = pde_loss + initial_loss + boundary_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 1000 == 0:
            print(
                f'Epoch {epoch+1:4d} | Total Loss: {total_loss.item():.2e} | '
                f'PDE Loss: {pde_loss.item():.2e} | Initial Condition Loss: {initial_loss.item():.2e} | '
                f'Boundary Condition Loss: {boundary_loss.item():.2e}'
            )

# L-BFGS training function (PINN and STAR-PINN)
def train_with_lbfgs(
    model: PINN | STAR_PINN,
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
    pde_loss_val = initial_loss_val = boundary_loss_val = 0.0

    def closure() -> torch.Tensor:
        nonlocal pde_loss_val, initial_loss_val, boundary_loss_val
        optimizer.zero_grad()
        pde_loss = model.pde_loss(x_pde, t_pde)
        initial_loss = model.initial_loss(x_initial, t_initial)
        boundary_loss = model.boundary_loss(t_boundary)
        total_loss = pde_loss + initial_loss + boundary_loss
        total_loss.backward()

        pde_loss_val = pde_loss.item()
        initial_loss_val = initial_loss.item()
        boundary_loss_val = boundary_loss.item()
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
                f'Boundary Condition Loss: {boundary_loss_val:.2e}'
            )

# Adam training function (CGMPINN)
def train_cgmpinn_with_optimizer(
    model: CGMPINN,
    optimizer: optim.Optimizer,
    epochs: int,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list,
    step_offset: int = 0,
    global_total_steps: int | None = None
) -> int:
    x_pde, t_pde = pde_data
    x_initial, t_initial = initial_data
    model.train()

    if global_total_steps is None:
        global_total_steps = epochs

    for epoch in range(epochs):
        global_step = step_offset + epoch + 1
        model.set_training_progress(global_step, global_total_steps)

        if model.use_curriculum and epoch % model.curriculum_weight.update_interval == 0:
            model.update_curriculum_weights(x_pde, t_pde)
            print(f"  → Epoch {epoch+1} (Global step {global_step}), curriculum weights updated (tau={model.current_tau:.3f})")

        total_loss = model.compute_weighted_total_loss(pde_data, initial_data, boundary_data)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 1000 == 0:
            curr_info = f" (tau={model.current_tau:.3f})" if model.use_curriculum else ""
            relobralo_info = ""

            pde_loss = model.latest_pde_loss if model.latest_pde_loss is not None else 0.0
            initial_loss = model.latest_initial_loss if model.latest_initial_loss is not None else 0.0
            boundary_loss = model.latest_boundary_loss if model.latest_boundary_loss is not None else 0.0

            if model.use_relobralo:
                weights = model.relobralo.weights.detach().cpu().numpy()
                relobralo_info = f" | ReLoBRaLo Weights(PDE/IC/BC): [{weights[0]:.3f}, {weights[1]:.3f}, {weights[2]:.3f}]"
            print(
                f'Epoch {epoch+1:4d}{curr_info}{relobralo_info} | Total Loss: {total_loss.item():.2e} | '
                f'PDE Loss: {pde_loss:.2e} | Initial Loss: {initial_loss:.2e} | '
                f'Boundary Loss: {boundary_loss:.2e}'
            )

    return step_offset + epochs

# L-BFGS training function (CGMPINN)
def train_cgmpinn_with_lbfgs(
    model: CGMPINN,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list,
    lr: float,
    max_iter: int,
    step_offset: int = 0,
    global_total_steps: int | None = None
) -> int:
    x_pde, t_pde = pde_data
    x_initial, t_initial = initial_data
    model.train()

    if global_total_steps is None:
        global_total_steps = max_iter

    pde_loss_val = initial_loss_val = boundary_loss_val = 0.0

    if model.use_curriculum:
        model.update_curriculum_weights(x_pde, t_pde)

    def closure() -> torch.Tensor:
        nonlocal pde_loss_val, initial_loss_val, boundary_loss_val
        optimizer.zero_grad()
        total_loss = model.compute_weighted_total_loss(pde_data, initial_data, boundary_data)
        total_loss.backward()

        pde_loss_val = model.latest_pde_loss if model.latest_pde_loss is not None else 0.0
        initial_loss_val = model.latest_initial_loss if model.latest_initial_loss is not None else 0.0
        boundary_loss_val = model.latest_boundary_loss if model.latest_boundary_loss is not None else 0.0

        return total_loss

    optimizer = optim.LBFGS(
        model.parameters(), max_iter=1, max_eval=10,
        line_search_fn='strong_wolfe', lr=lr
    )

    for iter_idx in range(max_iter):
        global_step = step_offset + iter_idx + 1
        model.set_training_progress(global_step, global_total_steps)

        total_loss = optimizer.step(closure)

        if model.use_curriculum and (iter_idx % model.curriculum_weight.update_interval == 0):
            model.update_curriculum_weights(x_pde, t_pde)
            print(f"  → Iteration {iter_idx+1} (Global step {global_step}), curriculum weights updated (tau={model.current_tau:.3f})")

        loss_history.append(total_loss.item())

        if (iter_idx + 1) % 500 == 0 or iter_idx == 0:
            curr_info = f" (tau={model.current_tau:.3f})" if model.use_curriculum else ""
            relobralo_info = ""
            if model.use_relobralo:
                weights = model.relobralo.weights.detach().cpu().numpy()
                relobralo_info = f" | ReLoBRaLo Weights(PDE/IC/BC): [{weights[0]:.3f}, {weights[1]:.3f}, {weights[2]:.3f}]"
            print(
                f'Iteration {iter_idx+1}/{max_iter}{curr_info}{relobralo_info} | Total Loss: {total_loss.item():.2e} | '
                f'PDE Loss: {pde_loss_val:.2e} | Initial Loss: {initial_loss_val:.2e} | '
                f'Boundary Loss: {boundary_loss_val:.2e}'
            )

    return step_offset + max_iter

# Two-stage training function (Adam→L-BFGS); with a resampling interval, the interior
# points are redrawn during the Adam stage, and L-BFGS uses the fixed set pde_data
def train_adam_lbfgs(
    model: nn.Module,
    pde_data: tuple,
    initial_data: tuple,
    boundary_data: torch.Tensor,
    loss_history: list,
    adam_epochs: int,
    lr_lbfgs: float,
    lbfgs_max_iter: int,
    data_kwargs: dict,
    resample_interval: int | None = None
) -> None:
    is_cgmpinn = isinstance(model, CGMPINN)
    global_total_steps = adam_epochs + lbfgs_max_iter
    interval = resample_interval if resample_interval is not None else adam_epochs

    print("\n=== Stage 1: Adam Global Exploration ===")
    optimizer_adam = optim.Adam(model.parameters(), lr=0.001)
    pde_points = pde_data
    for current_step in range(0, adam_epochs, interval):
        if current_step > 0:
            pde_points = generate_data(**data_kwargs)[0]  # redraw the interior points
        epochs = min(interval, adam_epochs - current_step)
        if is_cgmpinn:
            train_cgmpinn_with_optimizer(
                model=model, optimizer=optimizer_adam, epochs=epochs,
                pde_data=pde_points, initial_data=initial_data, boundary_data=boundary_data,
                loss_history=loss_history, step_offset=current_step, global_total_steps=global_total_steps
            )
        else:
            train_with_optimizer(
                model=model, optimizer=optimizer_adam, epochs=epochs,
                pde_data=pde_points, initial_data=initial_data, boundary_data=boundary_data,
                loss_history=loss_history
            )

    print("\n=== Stage 2: L-BFGS Local Refinement ===")
    if is_cgmpinn:
        train_cgmpinn_with_lbfgs(
            model=model, pde_data=pde_data, initial_data=initial_data, boundary_data=boundary_data,
            loss_history=loss_history, lr=lr_lbfgs, max_iter=lbfgs_max_iter,
            step_offset=adam_epochs, global_total_steps=global_total_steps
        )
    else:
        train_with_lbfgs(
            model=model, pde_data=pde_data, initial_data=initial_data, boundary_data=boundary_data,
            loss_history=loss_history, lr=lr_lbfgs, max_iter=lbfgs_max_iter
        )

# Evaluation function
def evaluate_model(
    model: nn.Module,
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

# Construct the network of the given method
def build_model(
    method: str,
    seed: int,
    n_layers: int,
    hidden_dim: int,
    gmm_kwargs: dict,
    relobralo_kwargs: dict,
    input_dim: int = 2,
    output_dim: int = 1
) -> nn.Module:
    if method == 'PINN':
        return PINN(input_dim, output_dim, hidden_dim, n_layers, TanhActivation())
    if method == 'STAR-PINN':
        return STAR_PINN(input_dim, output_dim, hidden_dim, n_layers, TanhActivation())
    return CGMPINN(
        input_dim, output_dim, hidden_dim, n_layers,
        activation=TanhActivation(), use_curriculum=True,
        gmm_kwargs=dict(gmm_kwargs, random_state=seed),
        use_relobralo=True, relobralo_kwargs=dict(relobralo_kwargs)
    )

# Train and evaluate one method with one random seed
def run_single(
    method: str,
    seed: int,
    resample_interval: int | None,
    n_layers: int,
    hidden_dim: int,
    gmm_kwargs: dict,
    relobralo_kwargs: dict,
    data_kwargs: dict,
    adam_epochs: int,
    lbfgs_max_iter: int,
    lr_lbfgs: float
) -> dict:
    set_seed(seed)
    pde_data, initial_data, boundary_data, test_data = generate_data(**data_kwargs)

    # Calculate analytical solution
    x_test, t_test = test_data
    u_exact = -torch.exp(-NU * np.pi**2 * t_test) * torch.sin(np.pi * (x_test - BETA * t_test))

    # The third network is trained, so that the initialization for a given seed
    # is that of the Adam→L-BFGS model in the training script of the method
    for _ in range(3):
        model = build_model(method, seed, n_layers, hidden_dim, gmm_kwargs, relobralo_kwargs)

    loss_history = []
    start_time = time.time()
    train_adam_lbfgs(
        model=model, pde_data=pde_data, initial_data=initial_data, boundary_data=boundary_data,
        loss_history=loss_history, adam_epochs=adam_epochs, lr_lbfgs=lr_lbfgs,
        lbfgs_max_iter=lbfgs_max_iter, data_kwargs=data_kwargs, resample_interval=resample_interval
    )
    training_time = time.time() - start_time

    l2_err, l2_rel_err, linf_err, _, _ = evaluate_model(model, test_data, u_exact)
    final_total = model.final_total_loss(pde_data, initial_data, boundary_data)[0]
    print(f"Training time: {training_time:.2f}s | L2 error: {l2_err:.2e} | "
          f"Relative L2 error: {l2_rel_err:.2e} | L∞ error: {linf_err:.2e}")
    return {
        'l2_error': l2_err, 'l2_relative_error': l2_rel_err, 'linf_error': linf_err,
        'final_total_loss': final_total, 'training_time': training_time, 'loss_history': loss_history
    }

# Mean and sample standard deviation over the runs with a finite error
def summarize(values: list) -> tuple[float, float, int]:
    finite = [v for v in values if np.isfinite(v)]
    mean = float(np.mean(finite)) if finite else float('nan')
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else float('nan')
    return mean, std, len(finite)

# Visualization function
def plot_loss_curves(results: dict, methods: list, collocations: dict) -> None:
    fig, axes = plt.subplots(1, len(methods), figsize=(6*len(methods), 4.5), sharey=True)
    for ax, method in zip(axes, methods):
        for collocation in collocations:
            ax.plot(results[(method, collocation)][0]['loss_history'], label=collocation, linewidth=2)
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_yscale('log')
        ax.set_title(method, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Loss (Log Scale)', fontsize=12)
    plt.tight_layout()
    save_figure("loss_curves")
    plt.show()

# Main function
def run_1D_advection_diffusion_resampling():
    # Hyperparameter settings
    n_layers = {'PINN': 4, 'STAR-PINN': 2, 'CGMPINN': 4}  # STAR-PINN: hidden layers per block
    hidden_dim = 50
    data_kwargs = {'n_pde': 3000, 'n_initial': 300, 'n_boundary': 300, 'n_test': 100}
    lr_adam_lbfgs = 0.8
    adam_lbfgs_adam_epochs = 5000
    adam_lbfgs_lbfgs_iter = 10000
    seeds = [0, 1, 2]

    # Curriculum learning + GMM parameters (default values)
    gmm_kwargs = {
        'n_components': 4,
        'update_interval': 200,
        'epsilon': 1e-6,
        'beta': 1.0,
        'tau_saturation': 0.8,
        'use_variance_factor': True
    }

    # ReLoBRaLo adaptive weight parameters
    relobralo_kwargs = {
        'n_losses': 3,
        'alpha': 0.999,
        'temperature': 1.0,
        'rho': 0.99,
        'device': 'cpu'
    }

    methods = ['PINN', 'STAR-PINN', 'CGMPINN']
    # Resampling interval in Adam steps (a multiple of the GMM update interval)
    collocations = {'fixed': None, 'resampled': 200}

    results = {}
    for method in methods:
        for collocation, resample_interval in collocations.items():
            current_results = []
            for seed in seeds:
                print("\n" + "="*80)
                print(f"Starting training - {method} | {collocation} collocation points | seed={seed}")
                print("="*80)
                current_results.append(run_single(
                    method, seed, resample_interval, n_layers[method], hidden_dim,
                    gmm_kwargs, relobralo_kwargs, data_kwargs,
                    adam_epochs=adam_lbfgs_adam_epochs, lbfgs_max_iter=adam_lbfgs_lbfgs_iter,
                    lr_lbfgs=lr_adam_lbfgs
                ))
            results[(method, collocation)] = current_results

    # Visualization
    plot_loss_curves(results, methods, collocations)

    # Print summary table
    print("\n" + "="*120)
    print("Fixed versus Resampled Interior Collocation Points: mean ± standard deviation (Advection-Diffusion Equation)")
    print("="*120)
    print(f"{'Method':<12} {'Points':<12} {'Finite runs':<12} "
          f"{'L2 Relative Error':<24} {'L2 Error':<24} {'L∞ Error':<24}")
    print("-"*120)
    for (method, collocation), runs in results.items():
        cells = []
        for metric in ['l2_relative_error', 'l2_error', 'linf_error']:
            mean, std, n_finite = summarize([r[metric] for r in runs])
            cells.append(f"{mean:.2e} ± {std:.2e}")
        print(f"{method:<12} {collocation:<12} {f'{n_finite}/{len(runs)}':<12} "
              f"{cells[0]:<24} {cells[1]:<24} {cells[2]:<24}")

# Execute main function
if __name__ == "__main__":
    run_1D_advection_diffusion_resampling()
