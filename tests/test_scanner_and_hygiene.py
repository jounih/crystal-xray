"""Unit tests for xray_model scanner, streaming parity, CLI, quickstart example, and zero-leak hygiene."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from crystal_xray import (
    scan_activations,
    xray_model,
)
from crystal_xray.cli import _build_demo_model_and_batches, main as cli_main

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_xray_model_single_pass_and_streaming_parity_and_hook_cleanup():
    model, batch_a, batch_b, planted = _build_demo_model_and_batches(seed=7)

    rep_fast = xray_model(
        model,
        batch_a,
        stream_layers=False,
        contrastive_inputs=(batch_a, batch_b),
        neuron_layer="layers.2.mlp",
        model_name="TestSwiGLU",
    )
    rep_stream = xray_model(
        model,
        batch_a,
        stream_layers=True,
        model_name="TestSwiGLU",
    )

    assert rep_fast.n_layers_scanned == 4
    assert rep_fast.layer_names == rep_stream.layer_names
    assert rep_stream.streaming_mode is True
    assert "layers.1" in rep_fast.flagged_sink_layers
    assert "layers.0" not in rep_fast.flagged_sink_layers
    assert rep_fast.sinks["layers.1"].sink_ratio > 25.0

    # Streaming mode produces identical sink and geometry diagnostics
    for ln in rep_fast.layer_names:
        assert abs(rep_fast.sinks[ln].sink_ratio - rep_stream.sinks[ln].sink_ratio) < 1e-5
        assert abs(rep_fast.geometry[ln].intrinsic_dim - rep_stream.geometry[ln].intrinsic_dim) < 1e-5

    # Holonomy, ELPO attention, and Goodfire neuron lens all populated
    assert rep_fast.holonomy is not None
    assert len(rep_fast.attention) == 4
    assert rep_fast.neuron_lens is not None
    assert rep_fast.neuron_lens.top_neurons[0] == planted

    # Report formats: summary, Markdown, and JSON-serializable dict
    md = rep_fast.to_markdown()
    assert "# crystal-xray Audit: `TestSwiGLU`" in md
    assert "ELPO Relational Attention" in md
    assert "Goodfire Native Neuron Lens" in md
    parsed = json.loads(json.dumps(rep_fast.to_dict()))
    assert parsed["n_layers_scanned"] == 4

    # Zero leftover forward hooks anywhere in the model
    for _, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0


def test_scan_activations_standalone_api():
    rng = np.random.default_rng(77)
    acts = {
        "layer_0": rng.normal(size=(4, 12, 16)),
        "layer_1": rng.normal(size=(4, 12, 16)),
        "layer_2": rng.normal(size=(4, 12, 16)),
    }
    attn_maps = {
        "layer_0": np.abs(rng.normal(size=(2, 12, 12))) + 1e-3,
    }
    rep = scan_activations(acts, attention_maps=attn_maps, model_name="StandaloneArrays")
    assert rep.n_layers_scanned == 3
    assert rep.holonomy is not None
    assert "layer_0" in rep.attention
    assert "StandaloneArrays" in rep.summary()


def test_cli_demo_text_and_json(capsys):
    rc_txt = cli_main(["demo", "--seed", "0"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "crystal-xray Audit" in out_txt
    assert "Reversible Surgery Verification" in out_txt

    rc_json = cli_main(["demo", "--seed", "0", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n_layers_scanned"] == 4
    assert "layers.1" in data["flagged_sink_layers"]
    assert data["surgery_demo"]["post_exit_max_diff"] == 0.0
    assert data["surgery_demo"]["detected_top_neuron"] == data["surgery_demo"]["planted_neuron"]


def test_quickstart_example_runs_cleanly_with_warnings_as_errors():
    example_path = PKG_ROOT / "examples" / "quickstart_xray.py"
    env = dict(os.environ)
    src_dir = str(PKG_ROOT / "src")
    env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", str(example_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "Sink Shaving Check:" in proc.stdout
    assert "Goodfire Neuron Lens:" in proc.stdout
    assert "Reversible Surgery:" in proc.stdout
    assert "post-exit diff=0.0" in proc.stdout


def test_zero_private_repository_leaks():
    """Verify the standalone open-source package contains zero internal or private references."""
    forbidden_patterns = [
        r"\bavain\b",
        r"\bsvf\b",
        r"\be_?8\b",
        r"\bd_?4\b",
        r"symbyte",
        r"monty3090",
        r"probe\s*\d{3,4}",
        r"crystal_brain",
        r"ramanujan-mining",
        r"/Users/",
        r"sparrow_landauer",
        r"cytomic",
        r"mystran",
    ]
    combined = re.compile("|".join(forbidden_patterns), flags=re.IGNORECASE)

    this_file = Path(__file__).resolve()
    offenders: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(
            part in ("__pycache__", ".pytest_cache", ".git") or part.endswith(".egg-info")
            for part in path.parts
        ):
            continue
        if path.resolve() == this_file:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        match = combined.search(text)
        if match is not None:
            offenders.append(f"{path.relative_to(PKG_ROOT)}: matched {match.group(0)!r}")

    assert not offenders, f"Forbidden internal references found: {offenders}"


def test_xray_model_max_layers_preserves_true_attention_layer_indices():
    """Verify max_layers subsampling & subset layers attribute out.attentions by original layer index."""
    from types import SimpleNamespace
    import torch.nn as nn
    from crystal_xray import elpo_attention_geometry

    class DistinctAttnTransformer(nn.Module):
        def __init__(self, n_layers: int = 6, d_model: int = 16, seq_len: int = 8) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
            self.n_layers = n_layers
            self.seq_len = seq_len
            # Build strictly distinct attention matrices per layer (skew fraction increases monotonically with layer idx)
            rng = np.random.default_rng(2026)
            base_sym = rng.normal(size=(seq_len, seq_len))
            base_sym = 0.5 * (base_sym + base_sym.T)
            base_skew = np.zeros((seq_len, seq_len), dtype=np.float64)
            for i in range(seq_len):
                j = (i + 1) % seq_len
                base_skew[i, j] = 1.0
                base_skew[j, i] = -1.0
            base_skew[2, 0] += 1.0
            base_skew[0, 2] -= 1.0
            self.fixed_attns = []
            for idx in range(n_layers):
                alpha = idx / float(n_layers - 1)  # 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
                mat = (1.0 - alpha) * base_sym + alpha * base_skew
                # Shape (B=1, H=1, T, T)
                self.fixed_attns.append(torch.tensor(mat, dtype=torch.float32).unsqueeze(0).unsqueeze(0))

        def forward(self, x: torch.Tensor, output_attentions: bool = False):
            h = x
            for layer in self.layers:
                h = h + 0.05 * layer(h)
            if output_attentions:
                return SimpleNamespace(logits=h, attentions=tuple(self.fixed_attns))
            return h

    torch.manual_seed(17)
    model = DistinctAttnTransformer(n_layers=6, d_model=16, seq_len=8)
    x = torch.randn(2, 8, 16)
    expected_elpo = [elpo_attention_geometry(a.numpy()) for a in model.fixed_attns]

    # Single-pass and streaming with max_layers=3 must pick layers.0, layers.2, layers.5 AND map attns[0], attns[2], attns[5]!
    for stream_flag in (False, True):
        rep = xray_model(model, x, max_layers=3, stream_layers=stream_flag, capture_attention=True)
        assert rep.layer_names == ["layers.0", "layers.2", "layers.5"]
        assert list(rep.attention.keys()) == ["layers.0", "layers.2", "layers.5"]
        for orig_idx, lname in ((0, "layers.0"), (2, "layers.2"), (5, "layers.5")):
            got = rep.attention[lname]
            ref = expected_elpo[orig_idx]
            assert abs(got.skew_energy_frac - ref.skew_energy_frac) < 1e-5
            assert abs(got.mean_triangle_curl - ref.mean_triangle_curl) < 1e-5
        # Explicitly verify layers.2 did NOT get layer 1's attention and layers.5 did NOT get layer 2's!
        assert abs(rep.attention["layers.2"].skew_energy_frac - expected_elpo[1].skew_energy_frac) > 0.05
        assert abs(rep.attention["layers.5"].skew_energy_frac - expected_elpo[2].skew_energy_frac) > 0.05

    # Explicit non-contiguous subset of layers must also map by original layer index
    rep_sub = xray_model(model, x, layers=["layers.1", "layers.4"], capture_attention=True)
    assert list(rep_sub.attention.keys()) == ["layers.1", "layers.4"]
    assert abs(rep_sub.attention["layers.1"].skew_energy_frac - expected_elpo[1].skew_energy_frac) < 1e-5
    assert abs(rep_sub.attention["layers.4"].skew_energy_frac - expected_elpo[4].skew_energy_frac) < 1e-5
