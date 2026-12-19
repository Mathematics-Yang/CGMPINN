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
from sklearn.mixture import GaussianMixture

# Output locations (resolved relative to this script, not the working directory)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # interactive session without __file__
    SCRIPT_DIR = os.getcwd()
SCRIPT_NAME = "3D_poisson_ablation"
PARAMETER_DIR = os.path.join(SCRIPT_DIR, "..", "3D_poisson_parameter")
PICTURE_DIR = os.path.join(SCRIPT_DIR, "..", "3D_poisson_picture")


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


# Define activation function
class TanhActivation(nn.Module):
    def forward(self, x):
        return torch.tanh(x)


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


def source_term(coords: torch.Tensor) -> torch.Tensor:
    """Apply the negative Laplacian to the sine product and Gaussian."""
    wave, gaussian, rho2 = solution_terms(coords)
    rate = GAUSSIAN_RATE
    return 14 * math.pi**2 * wave + (6 * rate - 4 * rate**2 * rho2) * gaussian


# 1. CGMPINN model
class CGMPINN3D(nn.Module):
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

    def residuals(self, data):
        interior, boundary = data
        coords = interior.detach().requires_grad_(True)
        u = self(coords)
        grad = torch.autograd.grad(u.sum(), coords, create_graph=True)[0]
        laplacian = torch.zeros_like(u)
        for dim in range(3):
            second = torch.autograd.grad(grad[:, dim].sum(), coords, create_graph=True)[0]
            laplacian = laplacian + second[:, dim:dim + 1]
        pde = -laplacian - source_term(coords)
        bc = self(boundary) - exact_solution(boundary)
        return pde, bc


class ReLoBRaLoWeights:
    """Balance the PDE and boundary terms using relative loss changes."""

    def __init__(self, n_losses, seed, device, alpha=0.999, temperature=1.0, rho=0.99):
        self.n_losses = n_losses
        self.alpha, self.temperature, self.rho = alpha, temperature, rho
        self.rng = np.random.default_rng(seed)
        self.device = device
        self.weights = torch.ones(n_losses, device=device)
        self.history = [[] for _ in range(n_losses)]
        self.ema = None

    def update(self, losses):
        values = torch.tensor([float(x.detach()) for x in losses], device=self.device)
        for i, value in enumerate(values.tolist()):
            self.history[i].append(value)
        if self.ema is None:
            self.ema = values.clone()
            return self.weights
        self.ema = self.alpha * self.ema + (1.0 - self.alpha) * values
        if self.rng.random() < self.rho:
            reference = self.ema
        else:
            idx = int(self.rng.integers(0, max(1, len(self.history[0]) - 1)))
            reference = torch.tensor([self.history[i][idx] for i in range(self.n_losses)],
                                     device=self.device)
        self.weights = self.n_losses * torch.softmax((values / (reference + 1e-8)) / self.temperature, dim=0)
        return self.weights


class GMMCurriculumWeight:
    """Fit the residual distribution and map component weights back to points."""

    def __init__(self, n_components, update_interval, tau_saturation, beta, variant,
                 seed=1224, device="cpu"):
        self.variant = variant
        self.update_interval = update_interval
        self.tau_saturation = tau_saturation
        self.beta = beta
        self.gmm = GaussianMixture(n_components=n_components, random_state=seed,
                                   reg_covar=1e-6)
        self.point_weights = None
        self.balance = ReLoBRaLoWeights(2, seed=seed, device=device)

    def compute_weights(self, residual, tau):
        values = residual.detach().cpu().numpy().reshape(-1, 1)
        if self.variant == "clpinn":
            # Curriculum only, with pointwise difficulty and no clustering.
            squared = values[:, 0] ** 2
            span = np.ptp(squared)
            difficulty = ((squared - squared.min()) / span if span > 1e-6
                          else np.zeros_like(squared))
            weights = ((1.0 - tau) * np.exp(-self.beta * difficulty) +
                       tau * np.exp(-self.beta * (1.0 - difficulty)))
            weights /= weights.mean() + 1e-6
            return residual.new_tensor(weights[:, None])

        self.gmm.fit(values)
        gamma = self.gmm.predict_proba(values)
        squares = values[:, 0] ** 2
        difficulty = np.asarray([
            (col * squares).sum() / (col.sum() + 1e-6) for col in gamma.T
        ])
        span = np.ptp(difficulty)
        normalized = ((difficulty - difficulty.min()) / span if span > 1e-6
                      else np.zeros_like(difficulty))

        # Interpolate from low to high residuals and gradually relax the precision factor.
        easy = np.exp(-self.beta * normalized)
        hard = np.exp(-self.beta * (1.0 - normalized))
        curriculum = (1.0 - tau) * easy + tau * hard
        precision = 1.0 / (self.gmm.covariances_.reshape(-1) + 1e-6)
        precision /= precision.max() + 1e-12
        if self.variant == "gmmpinn":
            # Fixed preference for high-residual clusters without a curriculum.
            component = np.exp(self.beta * normalized) * precision
        elif self.variant == "cgmpinn_noprec":
            component = curriculum
        else:
            component = curriculum * ((1.0 - tau) * precision + tau)
        weights = gamma @ component
        weights /= weights.mean() + 1e-6
        return residual.new_tensor(weights[:, None])

    def update(self, residuals, step, total_steps, *, adam):
        pde, bc = residuals
        if not adam or self.point_weights is None or step % self.update_interval == 0:
            tau = min(step / (total_steps * self.tau_saturation), 1.0)
            self.point_weights = self.compute_weights(pde, tau)
        # Adam adapts to the weighted loss. L-BFGS updates only between line searches.
        squared = pde.detach().square()
        pde_loss = (self.point_weights * squared).mean() if adam else squared.mean()
        self.balance.update((pde_loss, bc.detach().square().mean()))

    def total_loss(self, residuals):
        pde, bc = residuals
        w_pde, w_bc = self.balance.weights
        return w_pde * (self.point_weights * pde.square()).mean() + w_bc * bc.square().mean()


# 2. Generate training and testing data
def generate_test_data(n_test):
    """Flatten the uniform grid in (x, y, z) order with z varying fastest."""
    axis = np.linspace(0.0, 1.0, n_test, dtype=np.float32)
    grid = np.meshgrid(axis, axis, axis, indexing="ij")
    return torch.from_numpy(np.stack(grid, axis=-1).reshape(-1, 3))


def generate_data(n_pde, n_boundary, n_test, device="cpu"):
    interior = torch.rand(n_pde, 3, device=device)
    faces = []
    for dim in range(3):
        for side in (0.0, 1.0):
            face = torch.rand(n_boundary, 3, device=device)
            face[:, dim] = side
            faces.append(face)
    boundary = torch.cat(faces)
    return (interior, boundary), generate_test_data(n_test)


# 3. Training function (Adam)
def train_with_optimizer(model, data, curriculum, loss_history, epochs, lr, total_steps):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for step in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        residuals = model.residuals(data)
        curriculum.update(residuals, step, total_steps, adam=True)
        loss = curriculum.total_loss(residuals)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Adam loss at step {step}")
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if step % 1000 == 0 or step == epochs:
            print(f"Adam {step}/{epochs} | Total loss {loss.item():.4e}")


# 4. Training function (L-BFGS)
def train_with_lbfgs(model, data, curriculum, loss_history, max_iter, lr, step_offset=0):
    model.train()
    def make_optimizer(step_size):
        return optim.LBFGS(model.parameters(), lr=step_size, max_iter=1, max_eval=10,
                           history_size=100, line_search_fn="strong_wolfe")

    optimizer = make_optimizer(lr)
    current_lr = lr
    last_loss = float("nan")

    def closure():
        nonlocal last_loss
        optimizer.zero_grad(set_to_none=True)
        loss = curriculum.total_loss(model.residuals(data))
        loss.backward()
        last_loss = loss.item()
        return loss

    for step in range(1, max_iter + 1):
        # Update once per outer step, keeping the objective fixed inside the closure.
        if (step - 1) % curriculum.update_interval == 0:
            curriculum.update(model.residuals(data), step_offset + step,
                              step_offset + max_iter, adam=False)
        saved = [p.detach().clone() for p in model.parameters()]
        while True:
            optimizer.step(closure)
            if math.isfinite(last_loss) and all(
                torch.isfinite(p).all() and (p.grad is None or torch.isfinite(p.grad).all())
                for p in model.parameters()
            ):
                break
            with torch.no_grad():
                for param, old_value in zip(model.parameters(), saved):
                    param.copy_(old_value)
            current_lr *= 0.5
            if current_lr < lr / 64:
                raise FloatingPointError(f"Non-finite L-BFGS update at step {step}")
            print(f"Retrying step {step} with learning rate {current_lr:g}")
            optimizer = make_optimizer(current_lr)
        loss_history.append(last_loss)
        if step % 1000 == 0 or step == max_iter:
            print(f"L-BFGS {step}/{max_iter} | Total loss {last_loss:.4e}")


# 5. Two-stage training function (Adam→L-BFGS)
def train_adam_lbfgs(model, data, curriculum, loss_history, adam_epochs, lbfgs_max_iter,
                     lr_adam, lr_lbfgs):
    train_with_optimizer(model, data, curriculum, loss_history, adam_epochs, lr_adam,
                         adam_epochs + lbfgs_max_iter)
    train_with_lbfgs(model, data, curriculum, loss_history, lbfgs_max_iter, lr_lbfgs, step_offset=adam_epochs)


def build_save_path(problem_name: str, activation_name: str, method_name: str) -> str:
    suffix_map = {'GMM': 'gmmpinn', 'CL': 'clpinn', 'CGM': 'cgmpinn', 'NOPREC': 'cgmpinn_noprec'}
    filename = f"{problem_name}_{activation_name.lower()}_adam2lbfgs_{suffix_map[method_name]}.pth"
    os.makedirs(PARAMETER_DIR, exist_ok=True)
    return os.path.join(PARAMETER_DIR, filename)


def save_training_artifacts(
    save_path: str,
    model,
    loss_history: list,
    final_total_loss: float,
    training_time: float,
    activation_name: str,
    weight_strategy: str,
    hyper_parameters: dict
) -> None:
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'loss_history': loss_history,
            'final_total_loss': final_total_loss,
            'training_time': training_time,
            'activation_name': activation_name,
            'weight_strategy': weight_strategy,
            'hyper_parameters': hyper_parameters,
        },
        save_path
    )


# 6. Evaluation function (with multiple error metrics)
def evaluate_model(model, test_data, u_exact):
    model.eval()
    device = next(model.parameters()).device
    test_data = test_data.to(device)
    u_exact = u_exact.to(device)
    with torch.no_grad():
        u_pred = torch.cat([model(batch) for batch in test_data.split(16384)])
        error = (u_pred - u_exact).abs()
        l2_error = error.square().mean().sqrt().item()
        relative = l2_error / u_exact.square().mean().sqrt().item()
        linf_error = error.max().item()
    return l2_error, relative, linf_error, error.cpu().numpy(), u_pred.cpu().numpy()


# 7. Visualization Functions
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


def plot_combined(activation_loss_histories: dict, activation_results: dict,
                  test_data: torch.Tensor, u_exact_np: np.ndarray, optim_labels: list) -> None:
    """Compare four loss histories and show the central slice of the CGMPINN solution."""
    axis = torch.unique(test_data[:, 0]).cpu().numpy()
    n_test = len(axis)
    mid = n_test // 2
    x_grid, y_grid = np.meshgrid(axis, axis, indexing='ij')
    u_exact_grid = u_exact_np.reshape(n_test, n_test, n_test)[:, :, mid]

    for activation_name, results in activation_results.items():
        fig, axes = plt.subplots(1, 4, figsize=(28, 6))
        ax_loss, ax_pred, ax_exact, ax_error = axes
        histories = activation_loss_histories[activation_name]
        for method_name, label, style in zip(optim_labels, ['GMMPINN', 'CLPINN', 'CGMPINN',
                                                           'CGMPINN w/o precision factor'],
                                             ['-', '--', '-.', ':']):
            if histories[method_name] is not None:
                steps, losses = histories[method_name]
                ax_loss.semilogy(steps, losses, linestyle=style, label=label, linewidth=2)
        ax_loss.set(xlabel='Iteration', ylabel='Loss (Log Scale)', title='Training Loss Comparison')
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend()

        u_pred_grid = results['CGM']['u_pred'].reshape(n_test, n_test, n_test)[:, :, mid]
        error_grid = np.abs(u_pred_grid - u_exact_grid)
        limits = dict(vmin=u_exact_grid.min(), vmax=u_exact_grid.max())
        for ax, values, label, cmap, bounds in [
            (ax_pred, u_pred_grid, 'CGMPINN - Predicted', cm.jet, limits),
            (ax_exact, u_exact_grid, 'Exact Solution', cm.jet, limits),
            (ax_error, error_grid, 'Absolute Error', cm.viridis, dict(vmin=0))
        ]:
            im = ax.pcolormesh(x_grid, y_grid, values, shading='gouraud', cmap=cmap, **bounds)
            ax.set(xlabel='x', ylabel='y', title=f'{label} at z = {axis[mid]:.2f}', aspect='equal')
            fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        save_figure("combined", fig)
        plt.show()
        plt.close(fig)


# 8. Main Function (Execution Flow)
def run_3D_poisson_ablation():
    # 1. Hyperparameter Settings
    torch.set_num_threads(20)
    problem_name = '3D_poisson'
    n_layers = 4
    input_dim = 3
    output_dim = 1
    hidden_dim = 80
    n_pde = 8000
    n_boundary = 400  # Points on each of the six faces
    n_test = 41       # Points per axis
    lr_adam = 0.001
    lr_adam_lbfgs = 0.8
    adam_lbfgs_adam_epochs = 8000
    adam_lbfgs_lbfgs_iter = 12000
    G = 4
    k_upd = 200
    c_sat = 0.8
    beta = 1.0

    activations = {'Tanh': TanhActivation()}
    method_labels = ['GMM', 'CL', 'CGM', 'NOPREC']
    variants = {'GMM': 'gmmpinn', 'CL': 'clpinn', 'NOPREC': 'cgmpinn_noprec'}

    # 2. Generate Data
    data, test_data = generate_data(n_pde, n_boundary, n_test)
    u_exact = exact_solution(test_data)
    u_exact_np = u_exact.numpy()

    # 3. Initialize Storage Variables
    activation_loss_histories = {}
    activation_results = {}

    # 4. Reuse the main comparison model and train only missing ablation models.
    for activation_name, activation_fn in activations.items():
        baseline_path = build_save_path(problem_name, activation_name, 'CGM')
        if not os.path.isfile(baseline_path):
            raise FileNotFoundError(f"Missing CGMPINN comparison model: {baseline_path}")
        initial_model = CGMPINN3D(input_dim, output_dim, hidden_dim, n_layers, activation_fn)
        current_loss_histories = {}
        current_results = {}
        for method_name in method_labels:
            save_path = build_save_path(problem_name, activation_name, method_name)
            model = deepcopy(initial_model)
            if os.path.isfile(save_path):
                print(f"Loading model from: {save_path}")
                checkpoint = torch.load(save_path, map_location='cpu', weights_only=True)
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
                final_loss = checkpoint['final_total_loss']
                training_time = checkpoint['training_time']
                current_loss_histories[method_name] = recorded_loss(checkpoint)
            else:
                print(f"Training {method_name} with Adam→L-BFGS...")
                curriculum = GMMCurriculumWeight(G, k_upd, c_sat, beta, variants[method_name])
                loss_history = []
                start_time = time.perf_counter()
                train_adam_lbfgs(model, data, curriculum, loss_history, adam_lbfgs_adam_epochs,
                                 adam_lbfgs_lbfgs_iter, lr_adam, lr_adam_lbfgs)
                training_time = time.perf_counter() - start_time
                final_loss = curriculum.total_loss(model.residuals(data)).detach().item()
                if not np.isfinite(final_loss):
                    raise FloatingPointError(f"Non-finite final loss for {method_name}")
                weight_strategy = 'cgm' if method_name == 'NOPREC' else method_name.lower()
                save_training_artifacts(
                    save_path, model, loss_history, final_loss, training_time,
                    activation_name, weight_strategy,
                    hyper_parameters={'n_layers': n_layers, 'hidden_dim': hidden_dim}
                )
                current_loss_histories[method_name] = recorded_loss({'loss_history': loss_history})

            l2, relative, linf, _, prediction = evaluate_model(model, test_data, u_exact)
            current_results[method_name] = {
                'u_pred': prediction, 'l2_error': l2, 'l2_relative_error': relative,
                'linf_error': linf, 'final_total_loss': final_loss, 'training_time': training_time
            }
        activation_loss_histories[activation_name] = current_loss_histories
        activation_results[activation_name] = current_results

    # 5. Results Visualization
    plot_combined(activation_loss_histories, activation_results, test_data, u_exact_np, method_labels)

    # 6. Print Comprehensive Comparison Table
    print("\n" + "="*100)
    print("3D Poisson Equation - Ablation Study")
    print("="*100)
    print(f"{'Activation':<14}{'Method':<12}{'Time (s)':>12}{'L2':>14}{'Relative L2':>16}"
          f"{'L-inf':>14}{'Final Loss':>14}")
    for activation_name, results in activation_results.items():
        for method_name in method_labels:
            item = results[method_name]
            print(f"{activation_name:<14}{method_name:<12}{item['training_time']:>12.1f}"
                  f"{item['l2_error']:>14.4e}{item['l2_relative_error']:>16.4e}"
                  f"{item['linf_error']:>14.4e}{item['final_total_loss']:>14.4e}")
    return activation_results


# Execute Main Function
if __name__ == "__main__":
    run_3D_poisson_ablation()
