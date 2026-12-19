"""End-to-end quickstart for crystal-xray on a tiny PyTorch SwiGLU Transformer.

Demonstrates:
  1. Injecting a synthetic BOS attention sink into layer 1 and catching it cleanly
     (sigma_1 / sigma_2 > 25x, BOS norm spike > 5x) while untouched layers stay clean.
  2. Auditing layer shattering (k-NN neighborhood preservation), TwoNN intrinsic dimension,
     Lanczos polar conditioning, collective Renyi curvature, and Hodge holonomy.
  3. Decomposing attention geometry with zero-training ELPO (S + A).
  4. Isolating a planted concept-selective SwiGLU neuron via GoodfireNeuronLens and
     reversibly ablating/steering output logits with SurgicalIntervention (0.0 diff after exit).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from crystal_xray import (
    GoodfireNeuronLens,
    SurgicalIntervention,
    shave_attention_sink,
    xray_model,
)


class TinySwiGLUBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        inject_bos_sink: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.inject_bos_sink = bool(inject_bos_sink)
        self.register_buffer("sink_axis", F.normalize(torch.ones(d_model), dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + attn_out
        m = self.norm2(x)
        act = F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m)
        x = x + self.mlp.down_proj(act)
        if self.inject_bos_sink:
            out = x.clone()
            out[:, 0, :] = out[:, 0, :] + 650.0 * self.sink_axis.view(1, -1)
            return out
        return x


class TinySwiGLUTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 64,
        n_layers: int = 4,
        max_seq_len: int = 32,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList(
            [
                TinySwiGLUBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    inject_bos_sink=(i == 1),
                )
                for i in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + 0.35 * self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def main() -> None:
    torch.manual_seed(42)
    model = TinySwiGLUTransformer(vocab_size=64, d_model=32, n_heads=4, d_ff=64, n_layers=4)
    planted_neuron = 11
    target_token = 9

    # Plant a clean monosemantic concept axis in tokens [4..19] and SwiGLU neuron 11 of layer 2
    concept_dir = F.normalize(torch.randn(32), dim=0)
    with torch.no_grad():
        model.tok_emb.weight[4:20] = model.tok_emb.weight[4:20] * 0.2 + 3.0 * concept_dir
        model.tok_emb.weight[20:44] = model.tok_emb.weight[20:44] * 0.2 - 1.5 * concept_dir
        blk2 = model.layers[2]
        blk2.mlp.gate_proj.weight[planted_neuron] = 5.0 * concept_dir
        blk2.mlp.up_proj.weight[planted_neuron] = 5.0 * concept_dir
        blk2.mlp.down_proj.weight[:, planted_neuron] = 2.5 * model.lm_head.weight[target_token]

    concept_batch = torch.randint(4, 20, (8, 16))
    concept_batch[:, 0] = 1  # BOS
    control_batch = torch.randint(20, 44, (8, 16))
    control_batch[:, 0] = 1

    # 1. Full model X-Ray (sinks, shattering, Hodge holonomy, ELPO attention)
    report = xray_model(
        model,
        concept_batch,
        model_name="TinySwiGLUTransformer",
    )
    print(report.to_markdown())
    print("")

    sink_l1 = report.sinks["layers.1"]
    assert sink_l1.sink_detected and sink_l1.sink_ratio > 25.0, (
        f"Expected synthetic BOS sink > 25x on layers.1, got {sink_l1.sink_ratio:.2f}x"
    )
    assert not report.sinks["layers.0"].sink_detected

    # Quick check of surgical rank-1 sink shaving on the flagged layer's representation
    with torch.no_grad():
        h1 = model.layers[1](model.layers[0](model.tok_emb(concept_batch)))
    h1_shaved, shave_audit = shave_attention_sink(h1, ratio_threshold=25.0)
    assert shave_audit.rank1_sink_detected
    print(
        f"Sink Shaving Check: layers.1 sigma_1/sigma_2 = {shave_audit.sink_ratio:.1f}x "
        f"(BOS={shave_audit.bos_spike_ratio:.1f}x) -> shaved norm ratio = "
        f"{float(h1_shaved[:, 0, :].norm(dim=-1).mean() / h1_shaved[:, 1:, :].norm(dim=-1).median()):.2f}x"
    )

    # 2. Goodfire "Already Clean" Native Neuron Lens (zero SAE training, zero backprop)
    lens = GoodfireNeuronLens()
    nl = lens.fit_model(
        model,
        concept_batch,
        control_batch,
        target_layer="layers.2.mlp",
        top_k=5,
    )
    top_neuron = nl.top_neurons[0]
    assert top_neuron == planted_neuron, (
        f"Expected planted neuron {planted_neuron}, got top_neurons={nl.top_neurons}"
    )
    print(
        f"Goodfire Neuron Lens: isolated planted neuron #{top_neuron} "
        f"(specificity={nl.top_specificities[0]:.4f}, pos/neg={nl.top_pos_over_neg_ratio:.2f}x, "
        f"regimes={nl.regime_mass_pct})"
    )

    # 3. Reversible SurgicalIntervention (ablate on concept + steer on control + verify exact 0.0 diff)
    with torch.no_grad():
        base_concept = model(concept_batch)
        base_control = model(control_batch)

        with SurgicalIntervention(
            model,
            "layers.2.mlp.down_proj",
            [top_neuron],
            mode="ablate",
            hook_point="input",
        ):
            abl_logits = model(concept_batch)

        with SurgicalIntervention(
            model,
            "layers.2.mlp.down_proj",
            [top_neuron],
            mode="steer",
            value=8.0,
            hook_point="input",
        ):
            steered_logits = model(control_batch)

        post_exit_logits = model(concept_batch)

    abl_metrics = SurgicalIntervention.measure_shift(
        base_concept, abl_logits, target_token_id=target_token
    )
    steer_metrics = SurgicalIntervention.measure_shift(
        base_control, steered_logits, target_token_id=target_token
    )
    restore_diff = float((post_exit_logits - base_concept).abs().max().item())
    assert restore_diff == 0.0, f"Expected exact 0.0 post-exit diff, got {restore_diff}"
    assert abl_metrics.target_logit_delta is not None and abl_metrics.target_logit_delta < -0.5
    assert steer_metrics.target_logit_delta is not None and steer_metrics.target_logit_delta > 0.5

    print(
        f"Reversible Surgery: ablate target delta={abl_metrics.target_logit_delta:+.3f} "
        f"(KL={abl_metrics.kl_divergence:.4f}) | steer(+8 on control) target delta={steer_metrics.target_logit_delta:+.3f} "
        f"(KL={steer_metrics.kl_divergence:.4f}) | post-exit diff={restore_diff:.1f}"
    )


if __name__ == "__main__":
    main()
