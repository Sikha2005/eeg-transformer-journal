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
    "count_parameters",
    "plot_attention_heatmap",
    "plot_channel_importance",
    "plot_signal_with_importance",
    "summarize_token_importance",
]
