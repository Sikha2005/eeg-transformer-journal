"""Smoke-test baseline vs journal Conformer models and XAI attention hooks."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bonn" / "original"))

from model import TransformerEncoderClassifier as BonnBaseline
from models import (
    EEGJournalTransformer,
    JournalTransformerConfig,
    attention_rollout,
    count_parameters,
    plot_attention_heatmap,
    plot_channel_importance,
    plot_signal_with_importance,
    summarize_token_importance,
)


def check_config(name: str, cfg: JournalTransformerConfig, x: torch.Tensor) -> None:
    model = EEGJournalTransformer(cfg)
    model.train()
    logits, emb = model(x)
    assert logits.shape == (x.size(0),) if cfg.num_classes == 1 else (x.size(0), cfg.num_classes)
    assert emb.shape == (x.size(0), cfg.d_model)
    loss = logits.sum()
    loss.backward()
    grads_ok = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
    assert grads_ok, f"{name}: zero gradients!"

    model.eval()
    with torch.inference_mode():
        logits2, emb2, xai = model(x, return_attention=True)
    assert len(xai["layer_attns"]) == cfg.num_layers
    for attn in xai["layer_attns"]:
        expected_n = cfg.expected_tokens + (1 if cfg.pooling == "cls" else 0)
        assert attn.shape == (x.size(0), cfg.nhead, expected_n, expected_n)
        sums = attn.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), f"{name}: attention rows do not sum to 1"

    imp = summarize_token_importance(xai)
    assert imp.shape == (x.size(0), cfg.expected_tokens), f"{name}: bad importance shape {imp.shape}"
    assert np.allclose(imp.sum(axis=-1), 1.0, atol=1e-5), f"{name}: importance does not sum to 1"
    roll = attention_rollout(xai["layer_attns"])
    assert roll.shape[0] == x.size(0)

    print(f"PASS | {name:38s} | params={count_parameters(model):>8,} | emb={tuple(emb2.shape)} | imp={imp.shape}")

    if name == "Bonn Conformer + Attention":
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            plot_signal_with_importance(x[0].numpy(), imp[0], td / "sig.png")
            plot_attention_heatmap(roll[0], td / "roll.png")
            assert (td / "sig.png").exists() and (td / "roll.png").exists()
    elif name == "CHB-MIT Conformer + Attention":
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            plot_channel_importance(imp[0], td / "ch.png")
            assert (td / "ch.png").exists()


def main() -> None:
    torch.manual_seed(42)
    x_bonn = torch.randn(4, 1024)
    x_chb = torch.randn(4, 23, 32)

    bonn_base = BonnBaseline(segment_length=1024, patch_size=32, d_model=128, nhead=2, num_layers=3, dim_feedforward=512)
    print(f"BASE | {'Bonn Baseline (original model.py)':38s} | params={count_parameters(bonn_base):>8,}")

    configs = [
        ("Bonn Ablation: Patch+Mean (no Conv)", JournalTransformerConfig(
            input_mode="signal_1d", stem_type="patch", pooling="mean",
            use_conv_module=False, use_macaron_ffn=False, nhead=2, dim_feedforward=512)),
        ("Bonn Conformer + Attention", JournalTransformerConfig(
            input_mode="signal_1d", stem_type="conv", pooling="attention", nhead=4, dim_feedforward=256)),
        ("Bonn Conformer + CLS", JournalTransformerConfig(
            input_mode="signal_1d", stem_type="conv", pooling="cls", nhead=4, dim_feedforward=256)),
        ("Bonn Conformer + MeanMax + RMSNorm", JournalTransformerConfig(
            input_mode="signal_1d", stem_type="conv", pooling="mean_max", norm_type="rmsnorm", nhead=4, dim_feedforward=256)),
        ("CHB-MIT Conformer + Attention", JournalTransformerConfig(
            input_mode="tokens_2d", num_tokens=23, token_dim=32, stem_type="conv", pooling="attention", nhead=4, dim_feedforward=256)),
        ("CHB-MIT Conformer + CLS", JournalTransformerConfig(
            input_mode="tokens_2d", num_tokens=23, token_dim=32, stem_type="conv", pooling="cls", nhead=4, dim_feedforward=256)),
        ("Bonn 5-Class Conformer + Attention", JournalTransformerConfig(
            input_mode="signal_1d", stem_type="conv", pooling="attention", nhead=4, dim_feedforward=256, num_classes=5)),
    ]
    for name, cfg in configs:
        x = x_bonn if cfg.input_mode == "signal_1d" else x_chb
        check_config(name, cfg, x)
    print("\nAll model verification checks passed.")


if __name__ == "__main__":
    main()
