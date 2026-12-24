# crystal-xray

**Standalone neural network geometry X-ray, attention-sink auditing, $\mathrm{II}_1$-factor free-probability antipodality, Bott–Dirac chiral curvature, past–future Hankel Rényi-2 / CPTP Born-QMPS sequence tomography, Hodge holonomy diagnostics, ELPO relational attention decomposition, Lie-bracket commutator controllability probing, and reversible native neuron surgery.**

`crystal-xray` attaches lightweight forward hooks to any PyTorch or HuggingFace Transformer (decoder, encoder, or hybrid architecture) to diagnose *how* representations behave inside the network—and lets you isolate and reversibly intervene on natively monosemantic neurons with zero sparse autoencoder (SAE) training and zero backpropagation.

## Install

```bash
pip install -e .          # Core (NumPy + PyTorch only)
pip install -e ".[hf]"    # + HuggingFace transformers for `crystal-xray scan <model>`
pip install -e ".[dev]"   # + pytest
```

## 10-Line Quickstart

```python
import torch
from crystal_xray import xray_model, GoodfireNeuronLens, SurgicalIntervention

# 1. Full geometric X-ray in one pass (or pass stream_layers=True for minimal peak RAM)
report = xray_model(model, input_ids)
print(report.to_markdown())

# 2. Zero-SAE native neuron discovery on contrastive Concept A vs. Concept B batches
lens = GoodfireNeuronLens()
neurons = lens.fit_model(model, math_batch, trivia_batch)
print("Top selective neurons:", neurons.top_neurons[:5], "regimes:", neurons.regime_mass_pct)

# 3. Strictly reversible neuron surgery (exact 0.0 diff after exiting `with` block)
with SurgicalIntervention(model, neurons.hook_target, neurons.top_neurons[:5], mode="ablate", hook_point=neurons.hook_point):
    ablated_logits = model(math_batch)
```

Run the standalone end-to-end synthetic SwiGLU Transformer walkthrough:

```bash
python examples/quickstart_xray.py
```

## Real-Model Comparison: `Qwen/Qwen3.5-0.8B` vs. `BAAI/bge-small-en-v1.5`

Running `xray_model` + `GoodfireNeuronLens` + `SurgicalIntervention` directly on 4 math vs. 4 trivia prompts across two real architectures—a modern 24-layer causal hybrid Gated-DeltaNet + Full Attention + SwiGLU model (`Qwen/Qwen3.5-0.8B`) and a classic 12-layer bidirectional BERT encoder (`BAAI/bge-small-en-v1.5`)—reveals sharp structural differences in one pass:

| Diagnostic Metric | `Qwen/Qwen3.5-0.8B` (24L Hybrid DeltaNet+Attn, SwiGLU) | `BAAI/bge-small-en-v1.5` (12L BERT Encoder, GELU) |
|---|---:|---:|
| **Max Sink Ratio** ($\sigma_1 / \sigma_2$, threshold `25x`) | `2.39x` (median `1.67x`) | `2.22x` (median `1.34x`) |
| **Max BOS / Position-0 Norm Spike** | `5.65x` (2/24 mild BOS layers) | `1.00x` (0/12 flagged) |
| **Max / Median Excess Kurtosis** | `216.4` / `54.1` | `13.98` / `11.19` |
| **Mean Effective Rank (`RankMe`)** | `75.6` (`59.1%` norm.) | `79.0` (`61.7%` norm.) |
| **Mean Intrinsic Dim (`TwoNN`)** | `8.10` | `3.95` |
| **Mean / Peak Layer Shattering (`1 - kNN`)** | `0.131` / `0.471` (`layers.1`) | `0.194` / `0.344` (`layer.10`) |
| **Hodge Gradient / Curl / Holonomy** | `0.954` / `0.046` / `0.114` | `0.927` / `0.073` / `0.066` |
| **ELPO Attention (`S` / `A` / Curl)** | `56.6%` / `43.4%` / `0.061` (6/24 attn layers) | `57.5%` / `42.5%` / `1.129` (12/12 attn layers) |
| **Native Neuron Lens (Top-1 Specificity / Gini)** | `0.807` / `0.712` (`layers.12.mlp`, `D_ff=3584`) | `0.959` / `0.771` (`layer.6.mlp`, `D_ff=1536`) |
| **SwiGLU Double-Negative Pole Mass** | **`35.2%`** (`gate < 0, up < 0 -> act > 0`) | N/A (ungated GELU) |
| **Contrastive $J$-Spine Fisher SNR** | **`537.8x`** (`orth err = 6.7e-16`) | N/A (encoder, no `lm_head`) |
| **Top-5 Neuron Ablation Shift / Post-Exit Diff** | `7.03%` top-1 flips (`max diff = 1.046`) / **`0.0`** | `max diff = 0.137` / **`0.0`** |

**Key findings:**
- **Clean spectra without catastrophic rank-1 sinks:** Modern normalized blocks in `Qwen3.5-0.8B` stay well below the `25x` rank-1 attention-sink threshold (`max 2.39x`), with only two layers showing a mild `5.65x` BOS norm bump, while `bge-small` stays completely sink-free (`max 2.22x`).
- **Auto-detected hybrid structure:** `crystal-xray` automatically identified all 6 full-attention layers inside the 24-layer 3:1 DeltaNet/Attention hybrid and decomposed their QK weights into orthogonal symmetric similarity (`56.6%`) and oriented directional flow (`43.4%`).
- **Double-negative SwiGLU pole & high-SNR $J$-spine:** Over a third (`35.2%`) of `Qwen3.5-0.8B`'s math attribution mass sits in the double-negative SwiGLU regime (`gate < 0, up < 0`), and the zero-backprop generalized-eigenvalue $J$-spine isolates math vs. trivia logit Fisher geometry at `537.8x` SNR.
- **Reversible micro-surgery:** Ablating just 5 out of 3,584 neurons (`0.14%` of a single MLP layer) flips `7.03%` of top-1 next-token predictions—and exiting `SurgicalIntervention` restores exact bit-identical `0.0` difference.

## Core Modules

- **Sinks & Spectral Outliers (`crystal_xray.sinks`)**: `detect_sinks_and_outliers` measures leading singular ratio ($\sigma_1 / \sigma_2$), BOS position-0 spike ratio, global and per-channel excess kurtosis, `EffRank` (`RankMe`), participation ratio, and clean-vs-spiky diagnosis. `shave_attention_sink` surgically removes only a pathological rank-1 sink axis without distorting the remaining spectrum.
- **Layer Geometry & Holonomy (`crystal_xray.geometry`)**:
  - `layer_entanglement_and_shattering`: Facco et al. `TwoNN` intrinsic dimension, inter-layer `k-NN` neighborhood preservation & shattering score, exact FP64 Linear CKA, 2-step batched Lanczos Polar X-Ray on the layer `k-NN` graph, Gaussian synergy ($-\Omega$), and collective Rényi curvature.
  - `hodge_holonomy_audit`: Exact FP64 Discrete Hodge–Helmholtz 1-form decomposition ($\omega = \omega_{\text{grad}} + \omega_{\text{curl}} + \omega_{\text{harm}}$) with outlier-immune L1-Hodge IRLS, non-abelian $O(r)$ loop holonomy across layer transitions, and sheaf Dirichlet energy.
- **ELPO Relational Attention (`crystal_xray.attention`)**: `elpo_attention_geometry` decomposes attention maps `(H, T, T)` or QK weight matrices `(W_q, W_k)` orthogonally into symmetric similarity lines `S` and skew-symmetric oriented planes `A` (exact to `~1e-15` in FP64 with zero SciPy dependency), plus discrete Hodge–Peierls triangle curl, head entropy, and Gini concentration.
- **Native Neuron Lens & Reversible Surgery (`crystal_xray.neuron_lens`)**: `GoodfireNeuronLens` ranks natively monosemantic MLP/SwiGLU neurons from contrastive activation batches with exact 3-regime SwiGLU pole accounting and zero-backprop contrastive $J$-spine directions (`compute_contrastive_jspace`). `SurgicalIntervention` provides a safe context manager supporting `ablate`, `clamp`, `steer`, and `scale` with guaranteed hook cleanup.
- **Lie-Bracket Commutator Controllability (`crystal_xray.commutator`)**: `compute_commutator_profile` probes order sensitivity (`[op_A, op_B] != 0`) across layers via normalized commutator norm $C_\ell$, angular commutator gap $\theta_\ell$, Roy–Vetterli effective commutator rank (`EffRank` of the difference matrix $\Delta^{(\ell)} = h_{AB}^{(\ell)} - h_{BA}^{(\ell)}$), output logit KL / top-1 flip rate, and permutation-tested class separation (`AUROC`, Cohen's $d$). `score_probe_commutativity` ranks candidate probes by commutator sensitivity for active probe curation, and `make_builtin_commutator_suite()` ships a 28-pair length- and tokenization-matched suite (12 non-commutative reasoning pairs across arithmetic, code, logic, and stack/spatial ops vs. 12 commutative trivia pairs + 4 exact-zero identity controls).
- **Hippocampal Abstraction Geometry (`crystal_xray.abstraction`)**: `analyze_abstraction_geometry` and `scan_layer_abstraction` compute Cross-Condition Generalization Performance (`CCGP`), Parallelism Score (`PS`), exact balanced-dichotomy Shattering Dimensionality (`SD`), and the joint Hippocampal Abstraction Index (`4 * max(0, CCGP - 0.5) * max(0, SD - 0.5)`) in pure NumPy—separating high-dimensional memorizers (`high SD, low CCGP`), over-collapsed linear projections (`high CCGP, low SD`), and curved abstract inference manifolds (`high CCGP + high SD`).
- **Active Orthogonal-Tie Coordinate Discovery (`crystal_xray.active_coordinates`)**: `ActiveTropicalChartDiscoverer`, `recover_hidden_basis`, and `discover_neural_algorithm_chart` recover hidden scrambled coordinate bases, low-margin piecewise-linear / tropical branches, and directed dynamical transition graphs from pure black-box forward and gradient/Jacobian queries (zero weight inspection). By probing the orthogonal complement $D^\perp$ of already-discovered slope differences anchored at the affine tie-point $x_{\text{tie}}$, rare low-margin branches surface in $O(d)$ rounds where passive sampling stalls, while a two-scale local curvature & micro-noise audit reliably flags smooth non-polytopal maps (e.g., quadratics) without hallucinating spurious branches.
- **Jacobian Energy, Shear-vs-Volume & Zero-Backprop Active-NIE (`crystal_xray.jacobian_energy`)**: `estimate_jacobian_energy_hutchinson` (K-probe Rademacher VJPs, optional input-covariance weighting) and `exact_jacobian_energy_and_shear` compute Efros's Jacobian Energy $\mathrm{JE}_G(z) = \frac{1}{d}\|J(z)\|_F^2$ alongside `LogDet` via the exact AM–GM Shear Excess $\mathcal{S}_{\text{shear}} = \mathrm{JE}_G(z)/\exp(\frac{2}{d}\log|\det J|) - 1 \ge 0$, exposing pure stretch invisible to volume-based diagnostics, plus `select_low_je_typical_samples` for mode-interior selection and `estimate_active_je_and_nie_zerobp` (paired symmetric `(+h, -h)` forward-only finite differences) to recover both linear `JE` and quadratic Nonlinear Interaction Energy (`NIE`) on linearly-blind saddles where autograd `JE == 0`.
- **Free-Probability Antipodality, Bott–Dirac Flux & Born-QMPS (`crystal_xray.free_topology`)**:
  - `free_probability_antipodality`: Stabilized tropical Fuglede–Kadison log-volume $L(\gamma; A, B) = \frac{1}{2\gamma N}\operatorname{Tr}\log(e^{2\gamma A} + e^{2\gamma B})$ via overflow-free shifted Householder thin-QR (`3.5x` faster than SVD, `~4e-16` parity), calibrated against exact $O(N\log N)$ finite-$\gamma$ commuting, classical-independence, and Voiculescu $\mathrm{II}_1$-free antipodal benchmarks—with median-bulk `log_spd` normalization immune to `2000x` rank-1 attention sinks.
  - `bott_flux_obstruction` & `fuzzy_sphere_generators`: Pauli-coupled Bott–Dirac spectral localizer $H_{\mathrm{BD}} = \sum_{a=1}^3 \sigma_a \otimes X_a$ measuring exact Bott index, spectral gap, Lichnerowicz commutator curvature ratio, Husimi–Bott localization cost, and multiscale off-center monopole flux.
  - `layer_stream_free_topology_scan`: End-to-end transformer residual-stream, mixer-vs-MLP, and weight-Gram audit combining $\Phi_{\mathrm{free}}$, Log-Euclidean SPD Laplacian detail energy, Sra Stein divergence, Linear CKA, and directed chiral cross-layer Bott–Dirac curvature.
  - `past_future_renyi2_hankel_audit`, `build_hankel_symbol_matrices`, & `fit_cptp_born_qmps`: Model-free past–future amplitude Hankel Rényi-2 minimal bond-dimension lower bound $d_{\min} = \exp(S_2) = \mathrm{PR}(H_{\mathrm{amp}})$ and right-polar CPTP-normalized Born-QMPS Kraus operators ($\sum_a K_a^\top K_a = I$) that guarantee strictly nonnegative sequence probabilities even under aggressive rank truncation.
- **Model Scanner (`crystal_xray.scanner`)**: `xray_model` and `scan_activations` auto-detect transformer blocks across Llama/Qwen/Mistral/Gemma, GPT-2, BERT/RoBERTa/BGE, and custom PyTorch models, supporting single-pass or memory-capped `stream_layers=True` scanning and exporting `.summary()`, `.to_markdown()`, and `.to_dict()`.

## Free-Probability Antipodality, Attention-Sink Immunity & Born-QMPS (`free_topology`)

### Dual-Regime Discovery on Live Pretrained Models (`Qwen/Qwen3.5-0.8B` & `BAAI/bge-small-en-v1.5`)

Scanning locally cached open-weight transformers with `layer_stream_free_topology_scan` and `free_probability_antipodality` (`normalize="log_spd"`, $\gamma_{\mathrm{ref}} = 5.0$) uncovers a sharp operator-algebraic split between activations and weights:

| Model & Operator Slice | Pairs | Mean $\Phi_{\mathrm{free}}$ (`log_spd`) | Mean Commutator | Dominant Regime |
|---|---:|---:|---:|---|
| **`Qwen3.5-0.8B` Residual Stream (`LIN` 18L / `FULL` 6L)** | 18 / 6 | `0.2115` / `0.2335` | `0.034` / `0.032` | `COMMUTING_ALIGNED` (`24/24` layers) |
| **`Qwen3.5-0.8B` Mixer vs. MLP Updates (`LIN` / `FULL`)** | 18 / 6 | `0.3139` / `0.3606` | `0.067` / `0.083` | `COMMUTING_ALIGNED` (`24/24` layers) |
| **`Qwen3.5-0.8B` Weight Grams (`Up/Gate`, `LIN Q/K`, `FULL Q/K`, `K/V`)** | 48 | **`0.872–0.890`** (range `0.850–0.913`) | **`0.85–0.92`** | **`FREELY_NONCOMMUTING_II1` (`48/48` = `100%`)** |
| **`bge-small-en-v1.5` Residual Stream (12L)** | 12 | `0.4088` (`L11->12`: `0.260`) | `0.064` | `COMMUTING_ALIGNED` (`L0–3` near classical) |
| **`bge-small-en-v1.5` Weight Grams (`Q/K`, `Q/V`, `K/V`)** | 36 | **`0.864–0.896`** (range `0.853–0.913`) | **`0.83–0.92`** | **`FREELY_NONCOMMUTING_II1` (`36/36` = `100%`)** |

- **Commuting activation stream driven by $\mathrm{II}_1$-free weights:** Residual-stream transitions and mixer-vs-MLP updates stay strictly `COMMUTING_ALIGNED`, whereas `100%` of weight-Gram pairs (`W_up^T W_up` vs. `W_gate^T W_gate`, `W_Q^T W_Q` vs. `W_K^T W_K`, `W_K^T W_K` vs. `W_V^T W_V`) sit deep inside Voiculescu $\mathrm{II}_1$ freeness (`+0.55` to `+0.79` excess above classical independence).
- **Mid-layer alignment U-curve & repetition fingerprint:** Relative to shape-matched i.i.d. Gaussian init (`phi = 0.920`, `comm = 0.999`), pretraining pulls `Qwen3.5-0.8B` mid-network `L08–L12` weights `25%` closer to shared eigenspaces (`comm = 0.750` at `L09`) without leaving the $\mathrm{II}_1$ regime; on repeated-token prompts (`"the the the ..."`), residual-stream $\Phi_{\mathrm{free}}$ drops `3.0x–3.6x` (`0.0729` vs. `0.217–0.262` on Math/Code/Prose).
- **Chiral Bott–Dirac curvature:** On calibrated fuzzy spheres $S^2_j$ (`n = 7..63`), `bott_flux_obstruction` returns exact `bott_index = +1.0` (`-1.0` under $J_y \mapsto -J_y$) vs. `0.0` on flat commuting spheres. On live LLMs, the Hermitian chiral triple $(\tilde{K}_\ell, i\tilde{A}_{\mathrm{skew}}, \tilde{K}_{\ell+1})$ honestly reports `NONCOMMUTING_CURVED` (no spurious gapped monopole), with Lichnerowicz curvature `Bott_K` peaking at embedding entry (`0.1379` in `Qwen3.5`, `0.0964` in `bge-small`) and spiking at full-attention / output transitions (`0.0377` at `H15->H16`, `0.0374` at `H23->H24`).

### `2000x` Attention-Sink Immunity (Where Linear CKA & Trace-Stein Collapse)

Injecting an identical rank-1 BOS attention sink up to `2000x` ($\sigma_1 / \sigma_2 = 243.1$) into real `Qwen3.5-0.8B` hidden states (`H06` vs. `H18`, and `H06` vs. bulk Haar-rotated `H06`):

| Comparison (`Qwen3.5-0.8B`) | Sink Amp ($\sigma_1 / \sigma_2$) | Linear CKA | Trace-Stein $d_{\mathrm{Mod}}$ (`tau=1e-4`) | **$\Phi_{\mathrm{free}}$ (`log_spd`)** | Drift (`0x -> 2000x`) |
|---|---:|---:|---:|---:|---:|
| **`H06` vs. `H18`** | `0x` (`1.84`) $\to$ **`2000x` (`243.1`)** | `0.9176` $\to$ **`1.000000`** | `4.351` $\to$ `0.0161` (**`270x` collapse**) | `0.3164` $\to$ **`0.3145`** | **`-0.60%`** |
| **`H06` vs. `HaarRot(H06)`** | `0x` (`1.84`) $\to$ **`2000x` (`243.1`)** | `0.0649` $\to$ **`1.000000`** | `11.50` $\to$ `0.0656` (**`175x` collapse**) | `0.9061` $\to$ **`0.8922`** | **`-1.53%`** |

While Linear CKA saturates to `1.000000` (completely blind to bulk rotation) and trace-normalized Sra Stein shrinks `175x–270x`, median-bulk `log_spd` $\Phi_{\mathrm{free}}$ stays within `~1.5%` across the full `2000x` sink sweep.

### Past–Future Amplitude Hankel Rényi-2 Bond Bound & Right-Polar CPTP Born-QMPS

- **Model-free bond-dimension lower bound (`past_future_renyi2_hankel_audit`):** Forms $H_{\mathrm{amp}}(u,v) = \sqrt{P(u,v)}$ and computes exact Rényi-2 entropy $S_2$ and minimal bond dimension $d_{\min} = \exp(S_2) = \mathrm{PR}(H_{\mathrm{amp}})$ (`100,000` tokens of the non-Markovian Even Process in `7.4 ms` $\to$ $S_2 = 0.4588$, $d_{\min} = 1.5822$; `1.0000` on IID; `4.00` on a 4-cycle).
- **Strictly positive CPTP Born-QMPS (`fit_cptp_born_qmps`):** Right-polar projection $K_a \leftarrow K_a (\sum_b K_b^\top K_b + \varepsilon I)^{-1/2}$ eliminates negative probability blowups of truncated Hankel WFAs: on a sparse 8-state HMM aggressively truncated to `rank = 3`, raw WFA yields `12/81` (`14.8%`) negative length-4 probabilities (`min = -0.00548`), whereas `fit_cptp_born_qmps` achieves **`0/81` negative probabilities**, exact sum `1.000000`, and completeness error $\|\sum_a K_a^\top K_a - I_3\|_F = 6.96 \times 10^{-10}$ in `0.25 ms`.

### Free-Topology & Born-QMPS Quickstart

```python
import numpy as np
from crystal_xray import (
    bott_flux_obstruction,
    build_hankel_symbol_matrices,
    fit_cptp_born_qmps,
    free_probability_antipodality,
    fuzzy_sphere_generators,
    layer_stream_free_topology_scan,
    past_future_renyi2_hankel_audit,
)

rng = np.random.default_rng(0)

# 1. Sink-immune II_1 free-probability antipodality between weight Grams (W_Q^T W_Q vs W_K^T W_K)
W_q, W_k = rng.standard_normal((128, 64)), rng.standard_normal((128, 64))
fp = free_probability_antipodality(W_q.T @ W_q, W_k.T @ W_k, normalize="log_spd")
print(f"Phi_free={fp.phi_free:.3f}, comm={fp.normalized_commutator:.3f}, regime={fp.regime}")

# 2. Bott-Dirac topological flux (exact Bott index +1 on fuzzy sphere S^2_j)
Jx, Jy, Jz = fuzzy_sphere_generators(dim=15)
bf = bott_flux_obstruction(Jx, Jy, Jz)
print(f"Bott index={bf.bott_index:+.1f}, gap={bf.spectral_gap:.3f}, regime={bf.regime}")

# 3. Layer-by-layer residual stream + weight-Gram free topology scan
H0 = rng.standard_normal((48, 64))
H1 = H0 + 0.08 * rng.standard_normal((48, 64))
H2 = H1 + 0.08 * rng.standard_normal((48, 64))
stream = layer_stream_free_topology_scan(
    {"l0": H0, "l1": H1, "l2": H2},
    weight_grams={"qk": (W_q.T @ W_q, W_k.T @ W_k)},
)
print("Residual Phi_free:", [round(t.free_antipodality.phi_free, 3) for t in stream.transitions])

# 4. Past-future amplitude Hankel Renyi-2 bond lower bound & CPTP Born-QMPS
seq = np.tile(np.array([0, 1], dtype=np.int64), 300)
hk = past_future_renyi2_hankel_audit(seq, past_len=2, future_len=2)
H_base, H_syms = build_hankel_symbol_matrices(seq, past_len=1, future_len=1)
qmps = fit_cptp_born_qmps(H_syms, rank=2, hankel_base=H_base)
print(f"d_min={hk.d_min_bond_dim:.2f}, P(0,1)={qmps.sequence_probability([0, 1]):.3f}, CPTP err={qmps.cptp_completeness_error:.1e}")
```

## Commutator Controllability Quickstart

```python
from crystal_xray import (
    compute_commutator_profile,
    make_builtin_commutator_suite,
    score_probe_commutativity,
)

pairs = make_builtin_commutator_suite()
profile = compute_commutator_profile(model, tokenizer, pairs)
print(profile.to_markdown())

# Rank candidate probes by commutator sensitivity at the peak separation layer
ranked = score_probe_commutativity(
    model,
    tokenizer,
    pairs,
    target_layers=[profile.peak_separation_layer],
)
print([(s.rank, s.name, round(s.priority_score, 4)) for s in ranked[:5]])
```

On `Qwen/Qwen3.5-0.8B` (24-layer hybrid Gated-DeltaNet + Full Attention, offline Apple Silicon MPS, `~21s` for all 24 layers × 28 pairs):
- **Identity controls (`step_a == step_b`)** hit exact `0.00e+00` commutator norm and `0%` top-1 flips across all 24 layers.
- **Reasoning vs. commutative trivia separation** peaks in early recurrent layers `layers.1–2` (`AUROC = 0.8819`, Cohen's $d = +1.43$, permutation $p = 0.0007$; ranking `10/12` reasoning probes in the top 12), while raw commutator amplitude peaks at Full-Attention `layers.15` (`C = 0.2443`, `40.7x` above `layers.0`).
- **Same-domain different-verb arithmetic control** (exact `38.0` vs. `38.0` tokens; non-commutative `add/mul`, `sub/mul`, `div/add`, `div/sub` vs. commutative `add/sub`, `div/mul`) reaches **`AUROC = 1.0000`** at `layers.4, 11, 12` (peak Cohen's $d = +4.22$, $p = 0.0019$ at `layers.12`).
- **Effective commutator rank** reaches `22.54 / 24` (`93.9%` of max rank), showing that distinct operator commutators span nearly independent controllable directions rather than collapsing onto a single scalar axis.

## CLI

```bash
crystal-xray demo                                       # Offline SwiGLU Transformer showcase
crystal-xray demo --json                                # Machine-readable JSON output
crystal-xray scan Qwen/Qwen3.5-0.8B --prompt "..."      # Scan any HuggingFace causal LM
crystal-xray commutator demo                            # Offline commutator controllability demo
crystal-xray commutator Qwen/Qwen3.5-0.8B --local-only  # 24-layer commutator audit on an HF model
```

## References

- E. Facco, M. d'Errico, A. Rodriguez, A. Laio (2017), *Estimating the intrinsic dimension of datasets by a minimal neighborhood information* (`TwoNN`), Scientific Reports.
- Q. Garrido et al. (2023), *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*, ICML 2023.
- M. Sun et al. (2024), *Massive Activations in Large Language Models*, COLM 2024.
- H. S. Courellis, J. Minxha, ..., S. Fusi, & U. Rutishauser (2024), *Abstract representations emerge in human hippocampal neurons during inference*, Nature 632, 841–849.
- X. Jiang, L.-H. Lim, Y. Yao, Y. Ye (2011), *Statistical ranking and combinatorial Hodge theory*, Mathematical Programming.
- N. Cammarata, C. Tigges (2026), *Neural Networks Are Already Clean* (native SwiGLU 3-regime neuron interpretability).
- D. Voiculescu (1983), *Asymptotically commuting finite rank unitary operators without commuting approximants*, Acta Sci. Math. (Szeged) 45, 429–431; T. A. Loring (1988), *$K$-theory and asymptotically commuting matrices*, Canad. J. Math. 40, 197–216.

## License

MIT License — see [LICENSE](LICENSE).
