"""Hutchinson Jacobian Energy (JE) and Shear-vs-Volume (JE vs LogDet) diagnostics.

Implements the Jacobian Energy diagnostic from Preechakul et al. / Efros (arXiv:2612.27729):
    JE_G(z) = (1 / d_out) * ||J_G(z)||_F^2 = (1 / d_out) * sum_i sigma_i^2
estimated via K Rademacher Hutchinson vector-Jacobian products (VJPs), and pairs it
with LogDet volume change via the exact AM-GM Shear Excess identity:
    JE_G(z) >= exp((2 / d) * log |det J_G(z)|)   (equality iff J is conformal / zero shear),
    shear_excess(z) = JE_G(z) / exp((2 / d) * log |det J_G(z)|) - 1 >= 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import torch


@dataclass
class JacobianEnergyReport:
    """Per-sample and aggregate Jacobian Energy & Shear-vs-Volume diagnostics."""

    per_sample_je: np.ndarray
    mean_je: float
    median_je: float
    p10_je: float
    p90_je: float
    num_probes: int
    out_dim: int
    per_sample_logdet_per_dim: Optional[np.ndarray] = None
    per_sample_shear_excess: Optional[np.ndarray] = None
    per_sample_lipschitz: Optional[np.ndarray] = None


def estimate_jacobian_energy_hutchinson(
    fn: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    num_probes: int = 8,
    seed: int = 0,
    input_cov_sqrt: Optional[torch.Tensor] = None,
) -> JacobianEnergyReport:
    """Estimate per-sample Jacobian Energy JE_G(z) = (1 / d_out) ||J(z)||_F^2
    using K Rademacher Hutchinson VJPs (only K backward passes total!).

    If ``input_cov_sqrt`` (shape ``(d_in, d_in)``) is supplied, computes the
    covariance-weighted Jacobian Energy (1 / d_out) ||J(z) Sigma^{1/2}||_F^2.
    """
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")

    z_req = z.detach().clone().requires_grad_(True)
    y = fn(z_req)
    bsz = z_req.shape[0]
    y_flat = y.reshape(bsz, -1)
    d_out = int(y_flat.shape[1])

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    accum = torch.zeros(bsz, dtype=torch.float64, device="cpu")
    for k in range(num_probes):
        v_cpu = torch.randint(0, 2, (bsz, d_out), generator=gen, dtype=torch.int8)
        v = (v_cpu.to(dtype=y_flat.dtype, device=y_flat.device) * 2.0 - 1.0)
        (vjp,) = torch.autograd.grad(
            outputs=y_flat,
            inputs=z_req,
            grad_outputs=v,
            retain_graph=(k < num_probes - 1),
            create_graph=False,
        )
        vjp_flat = vjp.reshape(bsz, -1)
        if input_cov_sqrt is not None:
            vjp_flat = vjp_flat @ input_cov_sqrt.to(device=vjp_flat.device, dtype=vjp_flat.dtype)
        sq_norm = torch.sum(vjp_flat.to(torch.float64) ** 2, dim=1)
        accum += sq_norm.detach().cpu()

    per_sample = (accum / float(d_out * num_probes)).numpy()
    return JacobianEnergyReport(
        per_sample_je=per_sample,
        mean_je=float(np.mean(per_sample)),
        median_je=float(np.median(per_sample)),
        p10_je=float(np.percentile(per_sample, 10)),
        p90_je=float(np.percentile(per_sample, 90)),
        num_probes=int(num_probes),
        out_dim=d_out,
    )


def exact_jacobian_energy_and_shear(
    fn: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    eps: float = 1e-12,
) -> JacobianEnergyReport:
    """Compute exact per-sample Jacobian Energy, local Lipschitz constant (sigma_max),
    LogDet per dim, and AM-GM Shear Excess = JE / exp((2/d) log|det J|) - 1 >= 0.
    """
    bsz = z.shape[0]
    z_det = z.detach()

    def single_flat(zi: torch.Tensor) -> torch.Tensor:
        return fn(zi.unsqueeze(0)).reshape(-1)

    jac_fn = torch.func.vmap(torch.func.jacrev(single_flat))
    J = jac_fn(z_det).reshape(bsz, -1, z_det[0].numel()).detach().to(dtype=torch.float64, device="cpu")
    d_out = int(J.shape[1])
    d_in = int(J.shape[2])

    svals = torch.linalg.svdvals(J)  # (bsz, min(d_out, d_in))
    s2 = svals ** 2
    per_je = (torch.sum(s2, dim=1) / float(d_out)).numpy()
    per_lip = svals[:, 0].numpy()

    per_logdet = None
    per_shear = None
    if d_out == d_in:
        log_s = torch.log(torch.clamp(svals, min=eps))
        per_logdet = (torch.sum(log_s, dim=1) / float(d_out)).numpy()
        geom_mean_s2 = np.exp(2.0 * per_logdet)
        per_shear = np.maximum(per_je / np.maximum(geom_mean_s2, eps) - 1.0, 0.0)

    return JacobianEnergyReport(
        per_sample_je=per_je,
        mean_je=float(np.mean(per_je)),
        median_je=float(np.median(per_je)),
        p10_je=float(np.percentile(per_je, 10)),
        p90_je=float(np.percentile(per_je, 90)),
        num_probes=-1,
        out_dim=d_out,
        per_sample_logdet_per_dim=per_logdet,
        per_sample_shear_excess=per_shear,
        per_sample_lipschitz=per_lip,
    )


@dataclass
class ActiveNonlinearEnergyReport:
    """Zero-backprop paired (+h, -h) active probing report separating first-order
    Jacobian Energy (odd channel) from second-order Nonlinear Interaction Energy (even channel).
    """

    per_sample_je_zerobp: np.ndarray
    per_sample_nie: np.ndarray
    mean_je_zerobp: float
    mean_nie: float
    nonlinearity_ratio: float
    step_h: float
    num_probes: int
    out_dim: int


def estimate_active_je_and_nie_zerobp(
    fn: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    step_h: float = 1e-2,
    num_probes: int = 16,
    seed: int = 0,
) -> ActiveNonlinearEnergyReport:
    """Zero-backprop paired finite-step active probing:
        odd_k  = (f(z + h sigma_k) - f(z - h sigma_k)) / (2 h)      -> J(z) sigma_k
        even_k = (f(z + h sigma_k) + f(z - h sigma_k) - 2 f(z)) / h^2 -> (1/2) sigma_k^T H_f(z) sigma_k
    Recovers both Jacobian Energy (JE) and second-order Nonlinear Interaction Energy (NIE)
    using strictly forward passes (zero autograd/backprop), exposing linearly-blind saddles
    where J(z) == 0 (JE == 0) while NIE > 0!
    """
    if step_h <= 0.0:
        raise ValueError("step_h must be > 0")
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")

    z_det = z.detach()
    bsz = z_det.shape[0]
    in_shape = z_det.shape[1:]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    with torch.no_grad():
        f0 = fn(z_det).reshape(bsz, -1).to(torch.float64)
        d_out = int(f0.shape[1])
        je_acc = torch.zeros(bsz, dtype=torch.float64, device="cpu")
        nie_acc = torch.zeros(bsz, dtype=torch.float64, device="cpu")

        for _ in range(num_probes):
            s_cpu = torch.randint(0, 2, (bsz,) + in_shape, generator=gen, dtype=torch.int8)
            sigma = (s_cpu.to(dtype=z_det.dtype, device=z_det.device) * 2.0 - 1.0)
            fp = fn(z_det + step_h * sigma).reshape(bsz, -1).to(torch.float64)
            fm = fn(z_det - step_h * sigma).reshape(bsz, -1).to(torch.float64)
            odd = (fp - fm) / (2.0 * step_h)
            even = (fp + fm - 2.0 * f0) / (step_h * step_h)
            je_acc += torch.sum(odd * odd, dim=1).cpu()
            nie_acc += torch.sum(even * even, dim=1).cpu()

    per_je = (je_acc / float(d_out * num_probes)).numpy()
    per_nie = (nie_acc / float(d_out * num_probes)).numpy()
    mean_je = float(np.mean(per_je))
    mean_nie = float(np.mean(per_nie))
    return ActiveNonlinearEnergyReport(
        per_sample_je_zerobp=per_je,
        per_sample_nie=per_nie,
        mean_je_zerobp=mean_je,
        mean_nie=mean_nie,
        nonlinearity_ratio=mean_nie / max(mean_je, 1e-12),
        step_h=float(step_h),
        num_probes=int(num_probes),
        out_dim=d_out,
    )


def select_low_je_typical_samples(
    per_sample_je: np.ndarray,
    keep_fraction: float = 0.25,
) -> Tuple[np.ndarray, float]:
    """Select the lowest-JE fraction of latent noises (mode-interior typical samples)."""
    if not (0.0 < keep_fraction <= 1.0):
        raise ValueError("keep_fraction must lie in (0, 1]")
    n = len(per_sample_je)
    k = max(1, int(round(n * keep_fraction)))
    order = np.argsort(per_sample_je)
    chosen = order[:k]
    threshold = float(per_sample_je[chosen[-1]])
    return chosen, threshold
