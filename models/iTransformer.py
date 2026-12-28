import torch
import torch.nn as nn
from .layers.Embed import DataEmbedding_inverted


class Model(nn.Module):
    """
    iTransformer: Inverted Transformers Are Effective for Time Series Forecasting
    Paper link: https://arxiv.org/abs/2310.06625

    Treats each variate as a token (inverted view).
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = getattr(configs, 'task_name', 'short_term_forecast')
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model,
            getattr(configs, 'embed', 'timeF'),
            getattr(configs, 'freq', 'h'),
            configs.dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model,
            nhead=configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation='gelu',
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=configs.e_layers,
            norm=nn.LayerNorm(configs.d_model),
        )

        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc):
        n_vars = x_enc.shape[-1]
        # x_enc: (B, T, N) -> inverted embedding: (B, N+N_mark, d_model)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.encoder(enc_out)
        # (B, N+N_mark, d_model) -> (B, N+N_mark, pred_len)
        dec_out = self.projector(enc_out)
        # only keep the first n_vars tokens
        dec_out = dec_out[:, :n_vars, :]
        # (B, N, pred_len) -> (B, pred_len, N)
        dec_out = dec_out.permute(0, 2, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc)
        return dec_out[:, -self.pred_len:, :]
