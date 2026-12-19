"""Ordered-Norm Real-Time Markov Certificate for Quantum Gibbs & Bulk States.

Implements Proposition 1 and Theorem 2 of Isaac H. Kim (hexagon:2612.03328v1,
"Global Markov property of quantum Gibbs states", Dec 2026):

    I(A:C|B)_sigma  <=  F* - F*_{A:C|B}  <=  int_R (pi / sinh^2(pi*t)) * log(||Delta(t)||_{A:C|B}) dt
    D(rho || sigma) >=  I(A:C|B)_rho  -  B_Kim(H, beta)

where Delta(t) = exp(+i*beta*t*H_L) * exp(-i*beta*t*H) * exp(+i*beta*t*H_R)
measures the real-time noncommutative ordering defect between H_L (on AB) and
H_R (on BC). When [H_L, H_R] = 0, Delta(t) == I and B_Kim == 0 identically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class MarkovCertificateReport:
    """Summary of Kim ordered-norm Markov bound and certified non-Gibbs KL lower bound."""

    state_cmi_nats: float
    kim_integral_bound_nats: float
    certified_kl_lower_bound_nats: float
    exact_kl_nats: float
    certifies_non_gibbs: bool


def partial_trace_qubits(rho: np.ndarray, keep: Tuple[int, ...], n_qubits: int) -> np.ndarray:
    """Vectorized partial trace of an n-qubit density matrix keeping subsystem `keep`."""
    keep_s = tuple(sorted(keep))
    trace_out = tuple(i for i in range(n_qubits) if i not in keep_s)
    if not trace_out:
        return rho.copy()
    d_keep = 1 << len(keep_s)
    d_tr = 1 << len(trace_out)
    perm = list(keep_s) + [i + n_qubits for i in keep_s] + list(trace_out) + [i + n_qubits for i in trace_out]
    t = np.transpose(rho.reshape((2,) * (2 * n_qubits)), perm).reshape(d_keep, d_keep, d_tr, d_tr)
    return np.einsum("ijaa->ij", t)


def von_neumann_entropy(rho: np.ndarray) -> float:
    """Exact von Neumann entropy S(rho) = -Tr(rho log rho) in nats."""
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def quantum_gibbs_state(H: np.ndarray, beta: float) -> Tuple[np.ndarray, float]:
    """Exact Gibbs state sigma = exp(-beta H) / Z and free energy -log Z."""
    evals, evecs = np.linalg.eigh(0.5 * (H + H.conj().T))
    shift = float(np.min(evals))
    w = np.exp(-beta * (evals - shift))
    Z_shift = float(np.sum(w))
    sigma = (evecs * (w / Z_shift)[None, :]) @ evecs.conj().T
    return sigma, beta * shift - math.log(Z_shift)


def quantum_cmi_and_relative_entropy(
    rho: np.ndarray,
    sigma: np.ndarray,
    A: Tuple[int, ...],
    B: Tuple[int, ...],
    C: Tuple[int, ...],
    n_qubits: int,
) -> Tuple[float, float]:
    """Compute exact CMI I(A:C|B)_rho and exact quantum KL D(rho || sigma) in nats."""
    s_ab = von_neumann_entropy(partial_trace_qubits(rho, A + B, n_qubits))
    s_bc = von_neumann_entropy(partial_trace_qubits(rho, B + C, n_qubits))
    s_b = von_neumann_entropy(partial_trace_qubits(rho, B, n_qubits))
    s_abc = von_neumann_entropy(rho)
    cmi = max(0.0, s_ab + s_bc - s_b - s_abc)

    ev_s, U_s = np.linalg.eigh(0.5 * (sigma + sigma.conj().T))
    ev_s = np.maximum(ev_s, 1e-15)
    log_sigma = (U_s * np.log(ev_s)[None, :]) @ U_s.conj().T
    kl = max(0.0, -s_abc - float(np.real(np.trace(rho @ log_sigma))))
    return float(cmi), float(kl)


def ordered_norm_upper_bound(Delta: np.ndarray, dA: int, dB: int, dC: int) -> float:
    """Computable rigorous operator-Schmidt upper bound on Kim's ordered norm ||Delta||_{A:C|B}."""
    d_tot = dA * dB * dC
    E = Delta - np.eye(d_tot, dtype=np.complex128)
    if np.linalg.norm(E, ord="fro") < 1e-14:
        return 1.0

    dBC = dB * dC
    E_a_bc = E.reshape(dA, dBC, dA, dBC).transpose(0, 2, 1, 3).reshape(dA * dA, dBC * dBC)
    U1, s1, Vh1 = np.linalg.svd(E_a_bc, full_matrices=False)
    b1 = 1.0
    for idx in np.where(s1 > 1e-13)[0]:
        b1 += float(s1[idx]) * float(np.linalg.norm(U1[:, idx].reshape(dA, dA), ord=2)) * float(
            np.linalg.norm(Vh1[idx, :].reshape(dBC, dBC), ord=2)
        )

    dAB = dA * dB
    E_ab_c = E.reshape(dAB, dC, dAB, dC).transpose(0, 2, 1, 3).reshape(dAB * dAB, dC * dC)
    U2, s2, Vh2 = np.linalg.svd(E_ab_c, full_matrices=False)
    b2 = 1.0
    for idx in np.where(s2 > 1e-13)[0]:
        b2 += float(s2[idx]) * float(np.linalg.norm(U2[:, idx].reshape(dAB, dAB), ord=2)) * float(
            np.linalg.norm(Vh2[idx, :].reshape(dC, dC), ord=2)
        )

    D_a_bc = Delta.reshape(dA, dBC, dA, dBC).transpose(0, 2, 1, 3).reshape(dA * dA, dBC * dBC)
    Ud, sd, Vhd = np.linalg.svd(D_a_bc, full_matrices=False)
    bd = 0.0
    for idx in np.where(sd > 1e-13)[0]:
        bd += float(sd[idx]) * float(np.linalg.norm(Ud[:, idx].reshape(dA, dA), ord=2)) * float(
            np.linalg.norm(Vhd[idx, :].reshape(dBC, dBC), ord=2)
        )
    return float(min(b1, b2, bd))


def kim_markov_integral_bound(
    H: np.ndarray,
    H_L: np.ndarray,
    H_R: np.ndarray,
    beta: float,
    dA: int,
    dB: int,
    dC: int,
    t_max: float = 3.5,
    n_quad: int = 36,
) -> float:
    """Computable upper bound on Kim's Proposition 1 strip integral B_Kim(H, beta)."""
    evH, UH = np.linalg.eigh(0.5 * (H + H.conj().T))
    evL, UL = np.linalg.eigh(0.5 * (H_L + H_L.conj().T))
    evR, UR = np.linalg.eigh(0.5 * (H_R + H_R.conj().T))

    gl_x, gl_w = np.polynomial.legendre.leggauss(max(8, n_quad // 2))
    total = 0.0
    for a, b in ((1e-4, 0.35), (0.35, t_max)):
        ts = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
        ws = 0.5 * (b - a) * gl_w
        for t, w in zip(ts, ws):
            uH = (UH * np.exp(-1j * beta * t * evH)[None, :]) @ UH.conj().T
            uL = (UL * np.exp(+1j * beta * t * evL)[None, :]) @ UL.conj().T
            uR = (UR * np.exp(+1j * beta * t * evR)[None, :]) @ UR.conj().T
            onorm = ordered_norm_upper_bound(uL @ uH @ uR, dA, dB, dC)
            kernel = math.pi / (math.sinh(math.pi * float(t)) ** 2)
            total += 2.0 * float(w) * kernel * math.log(max(1.0, onorm))

    tail_cap = 2.0 * math.log(float(min(dA, dC) ** 2)) * (1.0 / math.tanh(math.pi * t_max) - 1.0)
    return float(total + max(0.0, tail_cap))


def certify_non_gibbs_kl_lower_bound(
    rho: np.ndarray,
    H_local: np.ndarray,
    H_L: np.ndarray,
    H_R: np.ndarray,
    beta: float,
    A: Tuple[int, ...],
    B: Tuple[int, ...],
    C: Tuple[int, ...],
    n_qubits: int,
) -> MarkovCertificateReport:
    """Certify D(rho || sigma_local) >= I(A:C|B)_rho - B_Kim(H_local, beta)."""
    sigma, _ = quantum_gibbs_state(H_local, beta)
    cmi, kl_true = quantum_cmi_and_relative_entropy(rho, sigma, A, B, C, n_qubits)
    b_kim = kim_markov_integral_bound(
        H_local, H_L, H_R, beta, 1 << len(A), 1 << len(B), 1 << len(C)
    )
    lb = max(0.0, cmi - b_kim)
    return MarkovCertificateReport(
        state_cmi_nats=cmi,
        kim_integral_bound_nats=b_kim,
        certified_kl_lower_bound_nats=lb,
        exact_kl_nats=kl_true,
        certifies_non_gibbs=bool(lb > 1e-6),
    )
