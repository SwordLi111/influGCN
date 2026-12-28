import torch
import torch.nn as nn
from .layers.Embed import DataEmbedding


class Model(nn.Module):
    """Vanilla Transformer encoder with temporal tokens (one token per time step, all variables
    embedded together, positional + time-feature embedding). A linear head maps the encoded
    sequence to pred_len steps for all variables."""

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model,
                                           getattr(configs, 'embed', 'timeF'),
                                           getattr(configs, 'freq', 'h'), configs.dropout)
        layer = nn.TransformerEncoderLayer(d_model=configs.d_model, nhead=configs.n_heads,
                                           dim_feedforward=configs.d_ff, dropout=configs.dropout,
                                           activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers,
                                             norm=nn.LayerNorm(configs.d_model))
        self.time_proj = nn.Linear(configs.seq_len, configs.pred_len)
        self.out_proj = nn.Linear(configs.d_model, configs.c_out)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        h = self.encoder(self.enc_embedding(x_enc, x_mark_enc))          # (B, L, d)
        h = self.time_proj(h.permute(0, 2, 1)).permute(0, 2, 1)         # (B, pred_len, d)
        return self.out_proj(h)                                          # (B, pred_len, c_out)
