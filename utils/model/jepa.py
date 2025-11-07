import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split




#JEPA Architecture for Cricket
class Encoder_TransformerCausal(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim,
                 num_layers=2, n_heads=4, max_seq_len=120, dropout=0.1):
        super().__init__()

        # project input tabular features into Transformer hidden size
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # learned positional embeddings to prevent model from seeing future states
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            batch_first=True,
            dropout=dropout,
            dim_feedforward=hidden_dim * 4, 
            activation="relu"   # can use gelu but will be computationally expensive
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # final projection to latent space
        self.fc = nn.Linear(hidden_dim, latent_dim)

    def _generate_causal_mask(self, seq_len, device='cpu'):
        """
        Returns a [seq_len, seq_len] mask where
        mask[i, j] = -inf if j > i (future), else 0.
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x):
        """
        x: [B, L, D]
        """
        B, L, _ = x.shape
        device = 'cpu'

        # linear projection to model dimension
        x = self.input_proj(x)  # [B, L, H]

        # add positional embeddings
        x = x + self.pos_emb[:, :L, :]  # [B, L, H]

        # build causal mask (same for all batch items)
        causal_mask = self._generate_causal_mask(L, device)  # [L, L]

        # pass through transformer (with causal self-attention)
        out = self.transformer(x, mask=causal_mask)  # [B, L, H]

        # option 1: use last time-step (like LSTM)
        #final_hidden = out[:, -1, :]

        # option 2 (recommended): mean-pool
        final_hidden = out.mean(dim=1)

        # latent projection
        latent = self.fc(final_hidden)  # [B, latent_dim]
        return latent


class Predictor_MLP(nn.Module):
    """Simple MLP predictor replacing transformer block"""
    def __init__(self, latent_dim, hidden_dim, target_dim, num_layers=2):
        super().__init__()
        
        self.mlp = nn.Sequential(nn.Linear(latent_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, target_dim))

    def forward(self, latent):
        """
        latent: [B, latent_dim]
        returns: [B, target_dim]
        """
        return self.mlp(latent)


class CricketJEPA(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, target_dim):
        super().__init__()
        self.encoder = Encoder_TransformerCausal(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=2,
            n_heads=4,
            max_seq_len=120
        )
        self.predictor = Predictor_MLP(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            target_dim=target_dim
        )

    def forward(self, x):
        latent = self.encoder(x)
        return self.predictor(latent)
