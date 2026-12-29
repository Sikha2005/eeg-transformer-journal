"""Shared journal-grade EEG Transformer / Conformer models and XAI utilities."""

from .conformer_transformer import (
    AttentionPooling,
    ConformerConvModule,
    ConformerEncoderBlock,
    EEGJournalTransformer,
    JournalTransformerConfig,
    MultiHeadSelfAttention,
    MultiScaleConvStem1D,
    PatchEmbedding1D,
    PositionalEncoding,
    RMSNorm,
    TokenFeatureStem2D,
    count_parameters,
)
from .metrics import (
    benchmark_macs_and_latency,
    compute_fp_per_hour,
    compute_specificity,
    select_best_f1_threshold,
)
from .xai import (
    attention_rollout,
    plot_attention_heatmap,
    plot_channel_importance,
    plot_signal_with_importance,
    summarize_token_importance,
)

__all__ = [
    "AttentionPooling",
    "ConformerConvModule",
    "ConformerEncoderBlock",
    "EEGJournalTransformer",
    "JournalTransformerConfig",
    "MultiHeadSelfAttention",
    "MultiScaleConvStem1D",
    "PatchEmbedding1D",
    "PositionalEncoding",
    "RMSNorm",
    "TokenFeatureStem2D",
    "attention_rollout",
    "benchmark_macs_and_latency",
    "compute_fp_per_hour",
    "compute_specificity",
    "count_parameters",
    "plot_attention_heatmap",
    "plot_channel_importance",
    "plot_signal_with_importance",
    "select_best_f1_threshold",
    "summarize_token_importance",
]
