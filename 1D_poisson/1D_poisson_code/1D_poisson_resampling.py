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
SCRIPT_NAME = "1D_poisson_resampling"
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "1D_poisson_picture")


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

# Define equation parameters
ALPHA1 = 5.0  # Sine term parameter
ALPHA2 = 3.0  # Cosine term parameter
k = 20.0      # Steepness of hyperbolic tangent function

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

    # forward propagation
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def compute_second_derivative(self, x: torch.Tensor) -> torch.Tensor:
        u = self.forward(x)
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
        return u_xx

    # define source term f(x) = u_xx from analytical solution
    def source_term(self, x: torch.Tensor) -> torch.Tensor:
        pi = np.pi
        alpha1pi = ALPHA1 * pi
        alpha2pi = ALPHA2 * pi

        # second derivative of the first term: d²/dx² [sin(α1πx)cos(α2πx)]
        term1_second = -(alpha1pi**2 + alpha2pi**2) * torch.sin(alpha1pi * x) * torch.cos(alpha2pi * x) \
               - 2 * alpha1pi * alpha2pi * torch.cos(alpha1pi * x) * torch.sin(alpha2pi * x)

        # second derivative of tanh(kx)
        sech_kx = 1 / torch.cosh(k * x)
        term2_second = -2 * k**2 * sech_kx**2 * torch.tanh(k * x)

        # combine both terms
        u_xx_exact = term1_second + term2_second
        return u_xx_exact

    def pde_loss(self, x: torch.Tensor) -> torch.Tensor:
        u_xx_pred = self.compute_second_derivative(x)
        f_exact = self.source_term(x)
        pde_residual = u_xx_pred - f_exact
        return torch.mean(pde_residual ** 2)

    def boundary_loss(self) -> torch.Tensor:
        x0 = torch.tensor([[0.0]], requires_grad=True)
        u0_pred = self.forward(x0)
        u0_exact = self.analytical_solution(x0)
        x1 = torch.tensor([[1.0]], requires_grad=True)
        u1_pred = self.forward(x1)
        u1_exact = self.analytical_solution(x1)
        boundary_residual = (u0_pred - u0_exact)**2 + (u1_pred - u1_exact)**2
        return torch.mean(boundary_residual)

    # analytical solution
    def analytical_solution(self, x: torch.Tensor) -> torch.Tensor:
        """Analytical solution: u(x) = sin(α1πx)cos(α2πx) + tanh(kx)"""
        return torch.sin(ALPHA1 * np.pi * x) * torch.cos(ALPHA2 * np.pi * x) + torch.tanh(k * x)

    # compute final total loss
    def final_total_loss(self, pde_data) -> tuple[float, float, float]:
        x_pde = pde_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde).item()
            boundary_loss_val = self.boundary_loss().item()
            total_loss_val = pde_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, boundary_loss_val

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

    def forward(self, x):
        return self.layers(x)

# STAR-PINN model
class STAR_PINN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layers_per_block, activation, n_blocks=3):
        super().__init__()
        self.n_blocks = n_blocks  # number of stacked lightweight PINN blocks
        self.activation = activation

        # Create stacked lightweight PINN blocks
        self.pinn_blocks = nn.ModuleList([
            LightweightPINNBlock(input_dim, output_dim, hidden_dim, n_layers_per_block, activation)
            for _ in range(n_blocks)
        ])

        # Adaptive residual weights (trainable)
        self.adaptive_weights = nn.Parameter(torch.ones(n_blocks - 1) * 0.5)  # α1, α2,...α(n_blocks-1)

    # Forward propagation: stacked residual fusion
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation: stacked adaptive residual fusion
        A_z^0 = PINN0(x)
        A_z^1 = PINN1(x) + α1*A_z^0
        A_z^2 = PINN2(x) + α2*A_z^1
        ...
        Final output = fusion result of the last block
        """
        # Output of the first block
        current_output = self.pinn_blocks[0](x)

        # Subsequent blocks: residual fusion
        for i in range(1, self.n_blocks):
            block_output = self.pinn_blocks[i](x)
            # Adaptive weight fusion (weights constrained in [0,1] range)
            alpha = torch.sigmoid(self.adaptive_weights[i-1])  # Ensure weights are non-negative and reasonable
            current_output = block_output + alpha * current_output

        return current_output

    def compute_second_derivative(self, x: torch.Tensor) -> torch.Tensor:
        u = self.forward(x)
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
        return u_xx

    # Define source term f(x) = u_xx
    def source_term(self, x: torch.Tensor) -> torch.Tensor:
        pi = np.pi
        alpha1pi = ALPHA1 * pi
        alpha2pi = ALPHA2 * pi
        term1_second = -(alpha1pi**2 + alpha2pi**2) * torch.sin(alpha1pi * x) * torch.cos(alpha2pi * x) \
               - 2 * alpha1pi * alpha2pi * torch.cos(alpha1pi * x) * torch.sin(alpha2pi * x)
        sech_kx = 1 / torch.cosh(k * x)
        term2_second = -2 * k**2 * sech_kx**2 * torch.tanh(k * x)
        u_xx_exact = term1_second + term2_second
        return u_xx_exact

    def pde_loss(self, x: torch.Tensor) -> torch.Tensor:
        u_xx_pred = self.compute_second_derivative(x)
        f_exact = self.source_term(x)
        pde_residual = u_xx_pred - f_exact
        return torch.mean(pde_residual ** 2)

    def boundary_loss(self) -> torch.Tensor:
        x0 = torch.tensor([[0.0]], requires_grad=True)
        u0_pred = self.forward(x0)
        u0_exact = self.analytical_solution(x0)
        x1 = torch.tensor([[1.0]], requires_grad=True)
        u1_pred = self.forward(x1)
        u1_exact = self.analytical_solution(x1)
        boundary_residual = (u0_pred - u0_exact)**2 + (u1_pred - u1_exact)**2
        return torch.mean(boundary_residual)

    def analytical_solution(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(ALPHA1 * np.pi * x) * torch.cos(ALPHA2 * np.pi * x) + torch.tanh(k * x)

    def final_total_loss(self, pde_data) -> tuple[float, float, float]:
        x_pde = pde_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde).item()
            boundary_loss_val = self.boundary_loss().item()
            total_loss_val = pde_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, boundary_loss_val

# Adaptive loss weights base class
class AdaptiveLossWeights:
    """
    Base class for adaptive loss weights (provides foundation for ReLoBRaLo)
    """
    def __init__(self, n_losses=2, device='cpu'):
        super().__init__()
        self.n_losses = n_losses  # Number of loss components
        self.device = device      # Computing device
        self.weights = torch.ones(n_losses, device=device, dtype=torch.float32)  # Initialize weights to 1

class ReLoBRaLoWeights(AdaptiveLossWeights):
    """
    ReLoBRaLo: Relative Loss Balancing with Random Lookback
    Adaptive weights based on loss change rates
    Core ideas:
    - Loss components that decrease slowly should receive higher weights
    - Use random lookback to smooth weight updates
    """
    def __init__(self, n_losses=2, alpha=0.999, temperature=1.0,
                 rho=0.99, device='cpu'):
        super().__init__(n_losses, device)
        self.alpha = alpha           # Exponential moving average coefficient
        self.temperature = temperature  # Softmax temperature
        self.rho = rho               # Random lookback probability

        # Store historical losses
        self.loss_history = [[] for _ in range(n_losses)]
        self.ema_losses = None  # Exponential moving average of losses
        self.initial_losses = None  # Initial losses (for normalization)

    def update(self, losses):
        """
        Update weights
        :param losses: Current list of loss values [pde_loss, boundary_loss]
        """
        losses_tensor = torch.tensor(losses, device=self.device, dtype=torch.float32)

        # record history
        for i, loss in enumerate(losses):
            self.loss_history[i].append(loss)

        # Initialization
        if self.initial_losses is None:
            self.initial_losses = losses_tensor.clone()
            self.ema_losses = losses_tensor.clone()
            return

        # Update EMA losses
        self.ema_losses = self.alpha * self.ema_losses + (1 - self.alpha) * losses_tensor

        # Calculate relative loss change rates
        # Random lookback: use EMA with probability rho, otherwise use current value
        if np.random.rand() < self.rho:
            reference = self.ema_losses
        else:
            # Randomly select a point from history
            lookback_idx = np.random.randint(0, max(1, len(self.loss_history[0]) - 1))
            reference = torch.tensor(
                [self.loss_history[i][lookback_idx] for i in range(self.n_losses)],
                device=self.device, dtype=torch.float32
            )

        # Calculate relative change rates
        relative_losses = losses_tensor / (reference + 1e-8)

        # Use softmax to calculate weights
        scaled_losses = relative_losses / self.temperature
        self.weights = self.n_losses * torch.softmax(scaled_losses, dim=0)

# GMM weight calculation utility class (implements curriculum learning from easy to hard)
class GMMCurriculumWeight:
    def __init__(self, n_components=4, update_interval=200, epsilon=1e-6,
                 beta=1.0,  # Increase beta to enhance distinction
                 tau_saturation=0.8,
                 use_variance_factor=False,
                 random_state=1224):  # Whether to use variance factor
        """
        Initialize GMM curriculum learning weight calculator (from easy to hard, improved version)
        :param n_components: Number of Gaussian components K
        :param update_interval: Weight update interval
        :param epsilon: Small value to prevent division by zero
        :param beta: Curriculum learning intensity coefficient (larger beta means more drastic difficulty switching)
        :param tau_saturation: Tau saturation point (default 0.8, meaning tau reaches 1 at 80% of the steps)
        :param use_variance_factor: Whether to use variance factor to optimize weights
        :param random_state: Random seed of the GMM initialization
        """
        self.n_components = n_components
        self.update_interval = update_interval
        self.epsilon = epsilon
        self.beta = beta
        self.tau_saturation = tau_saturation
        self.use_variance_factor = use_variance_factor
        self.gmm = GaussianMixture(n_components=n_components, random_state=random_state)
        self._last_valid_weights = None  # Initialize valid weights cache

    def compute_weights(self, residuals: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Calculate weights based on residuals and training progress (core: tau controls the transition from easy to hard, improved version)
        :param residuals: PDE residual tensor (n_pde, 1)
        :param tau: Training progress (0=early, 1=late)
        :return: Weight tensor for each collocation point (n_pde, 1)
        """
        res_np = residuals.detach().cpu().numpy().reshape(-1, 1)

        try:
            # 1. GMM fit residual distribution
            self.gmm.fit(res_np)
            gamma = self.gmm.predict_proba(res_np)  # (n_pde, K) posterior probabilities
            sigma_sq = self.gmm.covariances_.flatten()  # (K,) variances of each component

            # 2. Use posterior probabilities to weight component difficulty (more accurate difficulty assessment)
            res_squared = res_np.flatten() ** 2
            component_difficulty = np.array([
                np.sum(gamma[:, j] * res_squared) / (np.sum(gamma[:, j]) + self.epsilon)
                for j in range(self.n_components)
            ])

            # 3. Normalize difficulty to [0, 1] (handle extreme cases to prevent division by zero)
            diff_min, diff_max = component_difficulty.min(), component_difficulty.max()
            if diff_max - diff_min > self.epsilon:
                normalized_diff = (component_difficulty - diff_min) / (diff_max - diff_min)
            else:
                normalized_diff = np.zeros_like(component_difficulty)

            # 4. Curriculum learning weights (larger beta increases distinction)
            easy_weight = np.exp(-self.beta * normalized_diff)  # Easy sample weights: lower difficulty → higher weight
            hard_weight = np.exp(-self.beta * (1 - normalized_diff))  # Hard sample weights: higher difficulty → higher weight

            # 5. Smooth transition controlled by tau (from easy to hard)
            curriculum_weight = (1 - tau) * easy_weight + tau * hard_weight

            # 6. Optional variance factor (improves stability early in training, diminishes with increasing tau)
            if self.use_variance_factor:
                variance_factor = 1 / (sigma_sq + self.epsilon)
                variance_factor = variance_factor / variance_factor.max()  # Normalize variance factor
                effective_variance_factor = (1 - tau) * variance_factor + tau * 1.0  # Smoothly reduce variance influence
                component_weights = curriculum_weight * effective_variance_factor
            else:
                component_weights = curriculum_weight

            # 7. Sample weights = weighted sum of posterior probabilities × component weights
            point_weights = np.sum(gamma * component_weights[np.newaxis, :], axis=1)
            self._last_valid_weights = point_weights.copy()  # Update valid weights cache

        except Exception as e:
            print(f"GMM training failed: {e}")
            # Exception handling: use last valid weights or all ones
            if self._last_valid_weights is not None and len(self._last_valid_weights) == len(res_np):
                point_weights = self._last_valid_weights
            else:
                point_weights = np.ones(len(res_np))

        # 8. Normalize weights (ensure mean is 1, do not change overall loss scale)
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
        self.total_train_steps = 0  # Record total training steps (for calculating tau)
        self.current_tau = 0.0     # Current training progress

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

        # Cache latest component loss values
        self.latest_pde_loss = None
        self.latest_boundary_loss = None

        # Initialize ReLoBRaLo adaptive loss weight calculator
        if self.use_relobralo:
            relobralo_kwargs = relobralo_kwargs or {}
            model_device = next(self.parameters()).device
            relobralo_kwargs['device'] = model_device
            relobralo_kwargs['n_losses'] = 2
            self.relobralo = ReLoBRaLoWeights(**relobralo_kwargs)

    def update_curriculum_weights(self, x: torch.Tensor) -> None:
        if not self.use_curriculum:
            return
        u_xx = self.compute_gradients(x)
        pde_residual = u_xx - self.source_term(x)
        # Calculate weights based on current training progress tau
        self.sample_weights = self.curriculum_weight.compute_weights(pde_residual, self.current_tau)

    def set_training_progress(self, current_step: int, total_steps: int) -> None:
        if total_steps == 0:
            self.current_tau = 0.0
        else:
            # Adapt GMM tau saturation point (default: tau reaches 1 at 80% of total steps)
            tau_base = total_steps * self.curriculum_weight.tau_saturation
            self.current_tau = min(current_step / tau_base, 1.0)  # Limit tau ≤ 1

    # Forward pass
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    # Compute gradients
    def compute_gradients(self, x: torch.Tensor) -> torch.Tensor:
        u = self.forward(x)
        u_x = torch.autograd.grad(
            outputs=u, inputs=x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        u_xx = torch.autograd.grad(
            outputs=u_x, inputs=x, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        return u_xx

    # Analytical solution
    def analytical_solution(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(ALPHA1 * np.pi * x) * torch.cos(ALPHA2 * np.pi * x) + torch.tanh(k * x)

    # Define source term f(x)
    def source_term(self, x: torch.Tensor) -> torch.Tensor:
        pi = np.pi
        alpha1pi = ALPHA1 * pi
        alpha2pi = ALPHA2 * pi
        term1_second = - (alpha1pi**2 + alpha2pi**2) * torch.sin(alpha1pi * x) * torch.cos(alpha2pi * x) \
                        - 2 * alpha1pi * alpha2pi * torch.cos(alpha1pi * x) * torch.sin(alpha2pi * x)
        sech_kx = 1 / torch.cosh(k * x)
        term2_second = -2 * k**2 * sech_kx**2 * torch.tanh(k * x)
        f = term1_second + term2_second
        return f

    def pde_loss(self, x: torch.Tensor) -> torch.Tensor:
        u_xx = self.compute_gradients(x)
        f = self.source_term(x)
        pde_residual = u_xx - f

        if self.use_curriculum and self.sample_weights is not None:
            # Weighted loss: simple samples have higher weights initially, gradually decreasing later
            weighted_residual = self.sample_weights.detach() * (pde_residual ** 2)
            pde_loss_val = torch.mean(weighted_residual)
        else:
            pde_loss_val = torch.mean(pde_residual ** 2)

        # Cache latest PDE loss value
        self.latest_pde_loss = pde_loss_val.item()

        return pde_loss_val

    def boundary_loss(self) -> torch.Tensor:
        x0 = torch.tensor([[0.0]], requires_grad=True).to(next(self.parameters()).device)
        u0_pred = self.forward(x0)
        u0_exact = self.analytical_solution(x0)
        x1 = torch.tensor([[1.0]], requires_grad=True).to(next(self.parameters()).device)
        u1_pred = self.forward(x1)
        u1_exact = self.analytical_solution(x1)
        boundary_residual1 = u0_pred - u0_exact
        boundary_residual2 = u1_pred - u1_exact
        boundary_loss_val = torch.mean(boundary_residual1 ** 2) + torch.mean(boundary_residual2 ** 2)
        self.latest_boundary_loss = boundary_loss_val.item()

        return boundary_loss_val

    def compute_weighted_total_loss(self, pde_data) -> torch.Tensor:
        x_pde = pde_data
        pde_loss_val = self.pde_loss(x_pde)
        boundary_loss_val = self.boundary_loss()
        if self.use_relobralo:
            current_losses = [self.latest_pde_loss, self.latest_boundary_loss]
            self.relobralo.update(current_losses)
            weights = self.relobralo.weights.detach()
            return weights[0] * pde_loss_val + weights[1] * boundary_loss_val
        else:
            return pde_loss_val + boundary_loss_val

    # Compute final total loss
    def final_total_loss(self, pde_data) -> tuple[float, float, float]:
        x_pde = pde_data

        with torch.enable_grad():
            pde_loss_val = self.pde_loss(x_pde).item()
            boundary_loss_val = self.boundary_loss().item()

            if self.use_relobralo:
                weights = self.relobralo.weights.detach().cpu().numpy()
                total_loss_val = weights[0] * pde_loss_val + weights[1] * boundary_loss_val
            else:
                total_loss_val = pde_loss_val + boundary_loss_val

        return total_loss_val, pde_loss_val, boundary_loss_val

# Generate training and testing data
def generate_data(
    n_pde: int,
    n_test: int
) -> tuple:
    x_pde = torch.rand(n_pde, 1, requires_grad=True)
    pde_data = x_pde
    x_test = torch.linspace(0.0, 1.0, n_test).reshape(-1, 1)
    test_data = x_test

    return pde_data, test_data

# Adam training function (PINN and STAR-PINN)
def train_with_optimizer(
    model: PINN | STAR_PINN,
    optimizer: optim.Optimizer,
    epochs: int,
    pde_data: torch.Tensor,
    loss_history: list
) -> None:
    model.train()

    for epoch in range(epochs):
        pde_loss = model.pde_loss(pde_data)
        boundary_loss = model.boundary_loss()
        total_loss = pde_loss + boundary_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 1000 == 0:
            print(
                f'Epoch {epoch+1:4d} | Total Loss: {total_loss.item():.2e} | '
                f'PDE Loss: {pde_loss.item():.2e} | Boundary Loss: {boundary_loss.item():.2e}'
            )

# L-BFGS training function (PINN and STAR-PINN)
def train_with_lbfgs(
    model: PINN | STAR_PINN,
    pde_data: torch.Tensor,
    loss_history: list,
    lr: float,
    max_iter: int
) -> None:
    model.train()
    pde_loss_val = boundary_loss_val = 0.0

    def closure() -> torch.Tensor:
        nonlocal pde_loss_val, boundary_loss_val
        optimizer.zero_grad()
        pde_loss = model.pde_loss(pde_data)
        boundary_loss = model.boundary_loss()
        total_loss = pde_loss + boundary_loss
        total_loss.backward()

        pde_loss_val = pde_loss.item()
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
                f'PDE Loss: {pde_loss_val:.2e} | Boundary Loss: {boundary_loss_val:.2e}'
            )

# Adam training function (CGMPINN)
def train_cgmpinn_with_optimizer(
    model: CGMPINN,
    optimizer: optim.Optimizer,
    epochs: int,
    pde_data: torch.Tensor,
    loss_history: list,
    step_offset: int = 0,           # Step offset
    global_total_steps: int | None = None  # Global total steps
) -> int:  # Return cumulative steps
    x_pde = pde_data
    model.train()

    # If global total steps not specified, use current phase's epochs
    if global_total_steps is None:
        global_total_steps = epochs

    for epoch in range(epochs):
        # Calculate global step (offset + current epoch)
        global_step = step_offset + epoch + 1

        # Use global step to calculate tau
        model.set_training_progress(global_step, global_total_steps)

        # Periodically update Gaussian mixture model weights
        if model.use_curriculum and epoch % model.curriculum_weight.update_interval == 0:
            model.update_curriculum_weights(x_pde)
            print(f"  → Epoch {epoch+1} (Global step {global_step}), current curriculum weights (tau={model.current_tau:.3f})")

        # Compute weighted total loss using ReLoBRaLo
        total_loss = model.compute_weighted_total_loss(pde_data)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 1000 == 0:
            curr_info = f" (tau={model.current_tau:.3f})" if model.use_curriculum else ""
            relobralo_info = ""

            # Retrieve cached component losses
            pde_loss = model.latest_pde_loss if model.latest_pde_loss is not None else 0.0
            boundary_loss = model.latest_boundary_loss if model.latest_boundary_loss is not None else 0.0

            if model.use_relobralo:
                weights = model.relobralo.weights.detach().cpu().numpy()
                relobralo_info = f" | ReLoBRaLo weights (PDE/BC): [{weights[0]:.2e}, {weights[1]:.2e}]"
            print(
                f'Epoch {epoch+1:4d}{curr_info}{relobralo_info} | Total loss: {total_loss.item():.2e} | '
                f'PDE loss: {pde_loss:.2e} | Boundary condition loss: {boundary_loss:.2e}'
            )

    # Return cumulative global steps
    return step_offset + epochs

# L-BFGS training function (CGMPINN)
def train_cgmpinn_with_lbfgs(
    model: CGMPINN,
    pde_data: torch.Tensor,
    loss_history: list,
    lr: float,
    max_iter: int,
    step_offset: int = 0,           # Step offset
    global_total_steps: int | None = None  # Global total steps
) -> int:  # Return cumulative steps
    x_pde = pde_data
    model.train()

    # If global total steps not specified, use current phase's max_iter
    if global_total_steps is None:
        global_total_steps = max_iter

    pde_loss_val = boundary_loss_val = 0.0

    # Initialize curriculum learning weights
    if model.use_curriculum:
        model.update_curriculum_weights(x_pde)

    def closure() -> torch.Tensor:
        nonlocal pde_loss_val, boundary_loss_val
        optimizer.zero_grad()
        # Compute weighted total loss using ReLoBRaLo
        total_loss = model.compute_weighted_total_loss(pde_data)
        total_loss.backward()

        # Cache component loss values (for printing)
        pde_loss_val = model.latest_pde_loss if model.latest_pde_loss is not None else 0.0
        boundary_loss_val = model.latest_boundary_loss if model.latest_boundary_loss is not None else 0.0

        return total_loss

    optimizer = optim.LBFGS(
        model.parameters(), max_iter=1, max_eval=10,
        line_search_fn='strong_wolfe', lr=lr
    )

    for iter_idx in range(max_iter):
        # Calculate global step
        global_step = step_offset + iter_idx + 1

        # Use global step to calculate tau
        model.set_training_progress(global_step, global_total_steps)

        total_loss = optimizer.step(closure)

        # Periodically update curriculum learning weights
        if model.use_curriculum and (iter_idx % model.curriculum_weight.update_interval == 0):
            model.update_curriculum_weights(x_pde)
            print(f"  → Iteration {iter_idx+1} (Global step {global_step}), current curriculum weight (tau={model.current_tau:.3f})")

        loss_history.append(total_loss.item())

        if (iter_idx + 1) % 500 == 0 or iter_idx == 0:
            curr_info = f" (tau={model.current_tau:.3f})" if model.use_curriculum else ""
            relobralo_info = ""
            if model.use_relobralo:
                weights = model.relobralo.weights.detach().cpu().numpy()
                relobralo_info = f" | ReLoBRaLo weights (PDE/BC): [{weights[0]:.2e}, {weights[1]:.2e}]"
            print(
                f'Iteration {iter_idx+1}/{max_iter}{curr_info}{relobralo_info} | Total loss: {total_loss.item():.2e} | '
                f'PDE loss: {pde_loss_val:.2e} | Boundary condition loss: {boundary_loss_val:.2e}'
            )

    # Return cumulative global steps
    return step_offset + max_iter

# Two-stage training function (Adam→L-BFGS); with a resampling interval, the interior
# points are redrawn during the Adam stage, and L-BFGS uses the fixed set pde_data
def train_adam_lbfgs(
    model: nn.Module,
    pde_data: torch.Tensor,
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
                pde_data=pde_points,
                loss_history=loss_history, step_offset=current_step, global_total_steps=global_total_steps
            )
        else:
            train_with_optimizer(
                model=model, optimizer=optimizer_adam, epochs=epochs,
                pde_data=pde_points,
                loss_history=loss_history
            )

    print("\n=== Stage 2: L-BFGS Local Refinement ===")
    if is_cgmpinn:
        train_cgmpinn_with_lbfgs(
            model=model, pde_data=pde_data,
            loss_history=loss_history, lr=lr_lbfgs, max_iter=lbfgs_max_iter,
            step_offset=adam_epochs, global_total_steps=global_total_steps
        )
    else:
        train_with_lbfgs(
            model=model, pde_data=pde_data,
            loss_history=loss_history, lr=lr_lbfgs, max_iter=lbfgs_max_iter
        )

# Evaluation function
def evaluate_model(
    model: nn.Module,
    test_data: torch.Tensor,
    u_exact: torch.Tensor
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Evaluate the model: compute standard L2 error, relative L2 error, and L∞ error
    Returns: (l2_error, l2_relative_error, linf_error, pointwise_error, u_pred_np)
    """
    x_test = test_data
    model.eval()
    with torch.no_grad():
        u_pred = model(x_test)

        # Standard L2 error
        l2_error = torch.sqrt(torch.mean((u_pred - u_exact) ** 2)).item()

        # Relative L2 error
        u_exact_l2_norm = torch.sqrt(torch.mean(u_exact ** 2)).item()
        l2_relative_error = l2_error / u_exact_l2_norm if u_exact_l2_norm > 1e-10 else float('inf')

        # L∞ error (maximum absolute error)
        linf_error = torch.max(torch.abs(u_pred - u_exact)).item()

        # Pointwise error and predictions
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
    input_dim: int = 1,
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
    pde_data, test_data = generate_data(**data_kwargs)

    # Calculate analytical solution
    model_temp = build_model(method, seed, 1 if method != 'STAR-PINN' else 2, hidden_dim, gmm_kwargs, relobralo_kwargs)
    u_exact = model_temp.analytical_solution(test_data)

    # The third network is trained, so that the initialization for a given seed
    # is that of the Adam→L-BFGS model in the training script of the method
    for _ in range(3):
        model = build_model(method, seed, n_layers, hidden_dim, gmm_kwargs, relobralo_kwargs)

    loss_history = []
    start_time = time.time()
    train_adam_lbfgs(
        model=model, pde_data=pde_data,
        loss_history=loss_history, adam_epochs=adam_epochs, lr_lbfgs=lr_lbfgs,
        lbfgs_max_iter=lbfgs_max_iter, data_kwargs=data_kwargs, resample_interval=resample_interval
    )
    training_time = time.time() - start_time

    l2_err, l2_rel_err, linf_err, _, _ = evaluate_model(model, test_data, u_exact)
    final_total = model.final_total_loss(pde_data)[0]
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
def run_1D_poisson_resampling():
    # Hyperparameter settings
    n_layers = {'PINN': 4, 'STAR-PINN': 2, 'CGMPINN': 4}  # STAR-PINN: hidden layers per block
    hidden_dim = 50
    data_kwargs = {'n_pde': 1500, 'n_test': 200}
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
        'n_losses': 2,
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
    print("Fixed versus Resampled Interior Collocation Points: mean ± standard deviation (Poisson Equation)")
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
    run_1D_poisson_resampling()
