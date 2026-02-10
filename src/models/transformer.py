"""Simple Transformer model for demonstrating ORTModule training.

This module provides a lightweight transformer encoder model suitable for
classification tasks. It serves as a concrete example for the ORTModule
training workflow -- any torch.nn.Module can be used in its place.
"""

import math

import torch
import torch.nn as nn


class SimpleTransformer(nn.Module):
    """Transformer encoder model for sequence classification.

    Args:
        vocab_size: Size of the token vocabulary.
        hidden_size: Dimensionality of embeddings and transformer hidden states.
        num_layers: Number of transformer encoder layers.
        num_heads: Number of attention heads.
        max_seq_length: Maximum input sequence length.
        num_classes: Number of output classification classes.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        hidden_size: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        max_seq_length: int = 512,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_length, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Xavier uniform for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_length).
            attention_mask: Optional mask of shape (batch_size, seq_length).
                Values of 0 indicate tokens to mask.

        Returns:
            Logits tensor of shape (batch_size, num_classes).
        """
        seq_length = input_ids.size(1)
        positions = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)

        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.layer_norm(x)
        x = self.dropout(x)

        # TransformerEncoder expects src_key_padding_mask where True = ignore
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0

        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Pool over sequence dimension (use [CLS]-style first token)
        pooled = x[:, 0, :]
        logits = self.classifier(pooled)
        return logits
