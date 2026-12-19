"""Unit tests for order-sensitivity & Lie-bracket commutator controllability probing."""

from __future__ import annotations

import json
import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from crystal_xray import (
    CommutatorPair,
    __version__,
    compute_auroc,
    compute_cohens_d,
    compute_commutator_profile,
    compute_permutation_pvalue,
    effective_commutator_rank,
    make_builtin_commutator_suite,
    normalized_commutator_metrics,
    score_probe_commutativity,
)
from crystal_xray.cli import main as cli_main


class _SimpleWordTokenizer:
    """Deterministic whitespace tokenizer for synthetic unit tests."""

    def __init__(self, vocab: Dict[str, int]) -> None:
        self.vocab = dict(vocab)
        self.inv = {v: k for k, v in vocab.items()}

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors=None):
        _ = add_special_tokens
        ids = [self.vocab[tok] for tok in text.split()]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids: List[int]) -> str:
        return " ".join(self.inv.get(int(i), "<unk>") for i in ids)


class _CommutativeBagModel(nn.Module):
    """Purely order-invariant bag-of-embeddings model: every permutation produces the exact same state."""

    def __init__(self, vocab_size: int = 16, d_model: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([nn.Identity(), nn.Linear(d_model, d_model, bias=True)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Mean-pool over all tokens in float64-friendly sum so AB and BA are identical
        pooled = self.emb(input_ids).sum(dim=1, keepdim=True)  # (B, 1, D)
        seq = pooled.expand(-1, input_ids.shape[1], -1).contiguous()
        h = seq
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class _ExactAffineOperatorLayer(nn.Module):
    """Exact token-driven affine operator machine:

    - Token 1 ('INIT'): sets state x = x0 = (1, 0, 0, 0)
    - Token 2 ('MUL2'): f_A(x) = 2 * x
    - Token 3 ('ADD1'): f_B(x) = x + (0, 1, 0, 0)
    - Token 4 ('ADDX'): f_C(x) = x + (1, 0, 0, 0)   (commutes with ADD1!)
    - Token 5 ('ADDZ'): f_D(x) = x + (0, 0, 1, 0)   (commutes with ADD1 and ADDX!)
    - Token 6 ('ROT'):  90-deg rotation in dims (0, 2) (non-commutative with ADD1/ADDX/ADDZ!)
    - Token 7 ('QUERY'): identity readout step
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("x0", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        self.register_buffer("v_add1", torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64))
        self.register_buffer("v_addx", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
        self.register_buffer("v_addz", torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        state = torch.zeros((bsz, 4), dtype=torch.float64, device=input_ids.device)
        traj: List[torch.Tensor] = []
        for t in range(seq_len):
            tok = input_ids[:, t]
            next_state = state.clone()
            for b in range(bsz):
                tid = int(tok[b].item())
                s = state[b]
                if tid == 1:
                    s = self.x0.clone()
                elif tid == 2:
                    s = 2.0 * s
                elif tid == 3:
                    s = s + self.v_add1
                elif tid == 4:
                    s = s + self.v_addx
                elif tid == 5:
                    s = s + self.v_addz
                elif tid == 6:
                    # 90-degree rotation in (0, 2) plane + shift
                    s = torch.stack([-s[2], s[1], s[0], s[3]])
                elif tid == 7:
                    s = s
                next_state[b] = s
            state = next_state
            traj.append(state)
        return torch.stack(traj, dim=1)


class _ExactAffineOperatorModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ExactAffineOperatorLayer()])
        self.lm_head = nn.Linear(4, 8, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            for i in range(4):
                self.lm_head.weight[i, i] = 3.0
                self.lm_head.weight[i + 4, i] = -3.0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.layers[0](input_ids)
        return self.lm_head(h)


def test_version_and_builtin_suite_structure():
    assert __version__ == "0.9.0"
    suite = make_builtin_commutator_suite()
    reasoning = [p for p in suite if p.label == "reasoning"]
    commutative = [p for p in suite if p.label == "commutative"]
    identity = [p for p in suite if p.is_identity]

    assert len(reasoning) >= 12
    assert len(commutative) >= 12
    assert len(identity) >= 4
    assert all(p.step_a == p.step_b for p in identity)
    # Reasoning covers arithmetic, code, logic, and stack/spatial domains
    domains = {p.domain for p in reasoning}
    assert {"arithmetic", "code", "logic", "stack", "spatial"}.issubset(domains)


def test_identity_pairs_give_exact_zero_commutator():
    vocab = {"INIT": 1, "MUL2": 2, "ADD1": 3, "ADDX": 4, "ADDZ": 5, "ROT": 6, "QUERY": 7}
    tok = _SimpleWordTokenizer(vocab)
    model = _ExactAffineOperatorModel()
    pairs = [
        CommutatorPair("INIT ", "MUL2 ", "MUL2 ", "QUERY", label="identity", name="id_mul"),
        CommutatorPair("INIT ", "ADD1 ", "ADD1 ", "QUERY", label="identity", name="id_add"),
    ]
    prof = compute_commutator_profile(model, tok, pairs, layers=["layers.0"])
    assert prof.identity_max_commutator_norm == 0.0
    assert prof.identity_top1_flip_rate == 0.0
    for pr in prof.pairs:
        assert pr.commutator_norms["layers.0"] == 0.0
        assert pr.angles_rad["layers.0"] == 0.0
        assert pr.suffix_commutator_norms["layers.0"] == 0.0
        assert pr.logit_sym_kl == 0.0
        assert pr.top1_flipped is False


def test_purely_commutative_bag_model_gives_exact_zero_on_all_pairs():
    torch.manual_seed(123)
    vocab = {"INIT": 1, "A": 2, "B": 3, "C": 4, "D": 5, "QUERY": 6}
    tok = _SimpleWordTokenizer(vocab)
    model = _CommutativeBagModel(vocab_size=8, d_model=8)
    # Run in float64 so addition order is bit-exact
    model.double()
    pairs = [
        CommutatorPair("INIT ", "A ", "B ", "QUERY", label="reasoning", name="p_ab"),
        CommutatorPair("INIT ", "C ", "D ", "QUERY", label="commutative", name="p_cd"),
        CommutatorPair("INIT ", "A ", "A ", "QUERY", label="identity", name="p_aa"),
    ]
    prof = compute_commutator_profile(model, tok, pairs)
    for st in prof.layers:
        assert st.mean_commutator_norm < 1e-14
        assert st.mean_angle_rad < 1e-14
        assert st.effective_rank == 0.0
    for pr in prof.pairs:
        for ln in prof.layer_names:
            assert pr.commutator_norms[ln] < 1e-14
            assert pr.angles_rad[ln] < 1e-14
        assert pr.logit_sym_kl is not None and pr.logit_sym_kl < 1e-14
        assert pr.top1_flipped is False


def test_exact_analytical_affine_commutator_and_probe_ranking():
    vocab = {"INIT": 1, "MUL2": 2, "ADD1": 3, "ADDX": 4, "ADDZ": 5, "ROT": 6, "QUERY": 7}
    tok = _SimpleWordTokenizer(vocab)
    model = _ExactAffineOperatorModel()

    # Analytical ground truth for f_A(x) = 2x, f_B(x) = x + (0, 1, 0, 0) from x0 = (1, 0, 0, 0):
    # h_AB = f_B(f_A(x0)) = (2, 1, 0, 0), ||h_AB||^2 = 5
    # h_BA = f_A(f_B(x0)) = (2, 2, 0, 0), ||h_BA||^2 = 8
    # ||h_AB - h_BA||_2 = 1.0
    # C_exact = 1.0 / sqrt(0.5 * (5 + 8)) = 1.0 / sqrt(6.5)
    # theta_exact = arccos((2*2 + 1*2) / (sqrt(5) * sqrt(8))) = arccos(6 / sqrt(40))
    expected_c = 1.0 / math.sqrt(6.5)
    expected_theta = math.acos(6.0 / math.sqrt(40.0))

    pairs = [
        # Non-commutative pairs
        CommutatorPair("INIT ", "MUL2 ", "ADD1 ", "QUERY", label="reasoning", name="mul_add1"),
        CommutatorPair("INIT ", "MUL2 ", "ADDX ", "QUERY", label="reasoning", name="mul_addx"),
        CommutatorPair("INIT ", "ROT ", "ADDX ", "QUERY", label="reasoning", name="rot_addx"),
        CommutatorPair("INIT ", "ROT ", "ADDZ ", "QUERY", label="reasoning", name="rot_addz"),
        # Purely commutative translation pairs: (x + u) + v == (x + v) + u
        CommutatorPair("INIT ", "ADD1 ", "ADDX ", "QUERY", label="commutative", name="add1_addx"),
        CommutatorPair("INIT ", "ADD1 ", "ADDZ ", "QUERY", label="commutative", name="add1_addz"),
        CommutatorPair("INIT ", "ADDX ", "ADDZ ", "QUERY", label="commutative", name="addx_addz"),
        # Identity control
        CommutatorPair("INIT ", "MUL2 ", "MUL2 ", "QUERY", label="identity", name="id_mul2"),
    ]

    prof = compute_commutator_profile(model, tok, pairs, layers=["layers.0"], n_permutations=2000)
    by_name = {pr.name: pr for pr in prof.pairs}

    # Exact match to analytical commutator formula
    p0 = by_name["mul_add1"]
    assert abs(p0.commutator_norms["layers.0"] - expected_c) < 1e-12
    assert abs(p0.angles_rad["layers.0"] - expected_theta) < 1e-12

    # Commutative translations have exact 0.0 commutator
    for cname in ("add1_addx", "add1_addz", "addx_addz"):
        assert by_name[cname].commutator_norms["layers.0"] == 0.0
        assert by_name[cname].angles_rad["layers.0"] == 0.0

    # Separation stats & multi-dimensional commutator controllability rank
    st = prof.layers[0]
    assert st.auroc == 1.0
    assert st.cohens_d is not None and st.cohens_d > 2.0
    assert st.permutation_p is not None and st.permutation_p < 0.05
    # Difference vectors span 3 independent axes (x, y, z) -> EffRank close to 3
    assert st.effective_rank > 2.5

    # score_probe_commutativity ranks ALL 4 non-commutative probes strictly above all commutative probes
    ranked = score_probe_commutativity(model, tok, pairs, target_layers=["layers.0"])
    assert [s.rank for s in ranked] == list(range(1, len(pairs) + 1))
    assert all(s.label == "reasoning" for s in ranked[:4])
    pos_sc = [s.priority_score for s in ranked if s.label == "reasoning"]
    neg_sc = [s.priority_score for s in ranked if s.label == "commutative"]
    assert compute_auroc(pos_sc, neg_sc) == 1.0

    # Zero leftover forward hooks
    for _, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0


def test_statistical_helpers_and_effrank_edge_cases():
    c0, a0, d0 = normalized_commutator_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert c0 == 0.0 and a0 == 0.0 and float(np.linalg.norm(d0)) == 0.0

    # Orthogonal unit vectors: C = sqrt(2), angle = pi/2
    c_orth, a_orth, _ = normalized_commutator_metrics(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert abs(c_orth - math.sqrt(2.0)) < 1e-12
    assert abs(a_orth - 0.5 * math.pi) < 1e-12

    # Effective rank of identity matrix I_4 is exact 4.0; rank-1 matrix is exact 1.0
    er_full, ner_full = effective_commutator_rank(np.eye(4))
    assert abs(er_full - 4.0) < 1e-12 and abs(ner_full - 1.0) < 1e-12
    er_one, _ = effective_commutator_rank(np.ones((4, 4)))
    assert abs(er_one - 1.0) < 1e-12
    er_zero, _ = effective_commutator_rank(np.zeros((4, 4)))
    assert er_zero == 0.0

    # AUROC, Cohen's d, permutation p
    assert compute_auroc([5.0, 6.0, 7.0], [1.0, 2.0, 3.0]) == 1.0
    assert compute_auroc([2.0, 2.0], [2.0, 2.0]) == 0.5
    assert compute_cohens_d([2.0, 2.0], [2.0, 2.0]) == 0.0
    p_sig = compute_permutation_pvalue([10.0, 11.0, 12.0, 13.0], [0.0, 1.0, 2.0, 3.0], n_permutations=1000, seed=0)
    assert p_sig < 0.05


def test_cli_commutator_demo_text_and_json(capsys):
    rc_txt = cli_main(["commutator", "demo", "--permutations", "200", "--seed", "0"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "crystal-xray Commutator Profile" in out_txt
    assert "Top Commutator-Ranked Probes" in out_txt

    rc_json = cli_main(["commutator", "demo", "--permutations", "200", "--seed", "0", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_layers"] == 2
    assert data["n_pairs"] == 28
    assert data["identity_max_commutator_norm"] == 0.0
    assert len(data["top_ranked_probes"]) == 8
