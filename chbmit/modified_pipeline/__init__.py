"""Modified Transformer Encoder pipeline matching Figure 9 (Steps 1-5) for CHB-MIT."""

from .modified_transformer import (
    CANONICAL_CHANNELS,
    CHANNELS,
    TOKEN_DIM,
    ModifiedTransformerEncoderClassifier,
    count_parameters,
)

__all__ = [
    "CANONICAL_CHANNELS",
    "CHANNELS",
    "TOKEN_DIM",
    "ModifiedTransformerEncoderClassifier",
    "count_parameters",
]
