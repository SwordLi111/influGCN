"""Trigger generators for the cross-variable estimation backdoor.

All generators map (ABC context, DEF context, reference value) to a trigger on the ABC variables:
    trigger = ref + delta,  |delta| <= epsilon
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fft_compress(raw_data_seq, n_components=200):
    """
    compress the time series data using fft to have global representation for each variable.
    """
    if len(raw_data_seq.shape) == 2:
        raw_data_seq = raw_data_seq[:, :, None]
    data_seq = raw_data_seq[:, :, 0:1]
    # data_seq: (l, n, c)
    l, n, c = data_seq.shape
    data_seq = data_seq.reshape(l, -1).transpose()
    # use fft to have the amplitude, phase, and frequency for each time series data
    fft_data = np.fft.fft(data_seq, axis=1)
    amplitude = np.abs(fft_data)
    phase = np.angle(fft_data)
    frequency = np.fft.fftfreq(l)

    # choose the top n_components frequency components
    top_indices = np.argsort(amplitude, axis=1)[::-1][:, :n_components]
    amplitude_top = amplitude[np.arange(amplitude.shape[0])[:, None], top_indices]
    phase_top = phase[np.arange(phase.shape[0])[:, None], top_indices]
    frequency_top = frequency[top_indices]
    feature_top = np.concatenate([amplitude_top, phase_top, frequency_top], axis=1)
    return feature_top


class GraphConvolutionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        """
        :param x: the input features, shape: (batch_size, n, in_features)
        :param adj: the adjacency matrix, shape: (n, n)
        """
        support = torch.einsum("bnc,ck->bnk", x, self.weight)  # torch.bmm(x, self.weight)
        output = torch.einsum("mn,bnk->bmk", adj, support)  # torch.bmm(adj.unsqueeze(0), support)
        return output


class TgrInfluenceGCN(nn.Module):
    """GCN with gradient-based ABC→DEF influence conditioning.
    Keeps GCN message passing between ABC vars, enriches input with DEF info."""
    def __init__(self, config, sim_feats, atk_vars, n_tgt_vars, device='cuda'):
        super().__init__()
        self.input_dim = config.bef_tgr_len
        self.output_dim = config.trigger_len
        self.epsilon = config.epsilon
        self.hidden_dim = config.hidden_dim
        self.device = device

        atk_vars_list = atk_vars if isinstance(atk_vars, list) else atk_vars.tolist() if hasattr(atk_vars, 'tolist') else list(atk_vars)
        self.sim_feats = torch.from_numpy(sim_feats).float().to(device)[atk_vars_list]

        self.register_buffer('influence_matrix', torch.ones(len(atk_vars_list), n_tgt_vars) / n_tgt_vars)

        enriched_dim = self.input_dim * 2

        self.structure_MLP = nn.Sequential(
            nn.Linear(sim_feats.shape[-1], 256),
            nn.ReLU(),
            nn.Linear(256, 64)
        )
        self.conv1 = GraphConvolutionLayer(enriched_dim, self.hidden_dim)
        self.conv2 = GraphConvolutionLayer(self.hidden_dim, self.output_dim)

        self.constant_MLP = nn.Sequential(
            nn.Linear(enriched_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )
        for m in self.constant_MLP:
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.uniform_(m.bias, -0.2, 0.2)

        self.alpha = 0.5

    def set_influence_matrix(self, J):
        self.influence_matrix.copy_(J)

    def cal_structure(self):
        node_num = self.sim_feats.shape[0]
        node_outs = self.structure_MLP(self.sim_feats.detach())
        A = F.cosine_similarity(node_outs.unsqueeze(0), node_outs.unsqueeze(1), dim=-1)
        A[A < 0] *= 0
        identity = torch.eye(node_num).to(self.device)
        A = (1 - identity) * A + identity
        return A

    def forward(self, abc_feat, def_feat, ref):
        h_influenced = torch.einsum('ij,bjt->bit', self.influence_matrix, def_feat)
        x = torch.cat([abc_feat, h_influenced], dim=-1)

        bias = self.constant_MLP(torch.zeros(x.shape[1], x.shape[2]).to(self.device))

        A = self.cal_structure()
        D = torch.diag(torch.pow(A.sum(dim=1), -0.5))
        A = torch.matmul(torch.matmul(D, A), D)

        h = self.conv1(x, A)
        h = F.relu(h)
        perturb = self.conv2(h, A)

        bias = torch.tanh(bias) * self.epsilon * self.alpha
        perturb = torch.tanh(perturb) * self.epsilon * (1 - self.alpha)
        perturbation = perturb + bias
        triggers = ref.unsqueeze(-1) + perturbation
        return triggers, perturbation


class TgrCrossAttnGCN(nn.Module):
    """GCN with learnable cross-attention ABC→DEF conditioning.
    Keeps GCN message passing between ABC vars, enriches input with attended DEF info."""
    def __init__(self, config, sim_feats, atk_vars, n_tgt_vars, device='cuda'):
        super().__init__()
        self.input_dim = config.bef_tgr_len
        self.output_dim = config.trigger_len
        self.epsilon = config.epsilon
        self.hidden_dim = config.hidden_dim
        self.device = device

        atk_vars_list = atk_vars if isinstance(atk_vars, list) else atk_vars.tolist() if hasattr(atk_vars, 'tolist') else list(atk_vars)
        self.sim_feats = torch.from_numpy(sim_feats).float().to(device)[atk_vars_list]

        d_attn = 32
        self.q_proj = nn.Linear(self.input_dim, d_attn)
        self.k_proj = nn.Linear(self.input_dim, d_attn)
        self.v_proj = nn.Linear(self.input_dim, d_attn)

        enriched_dim = self.input_dim + d_attn

        self.structure_MLP = nn.Sequential(
            nn.Linear(sim_feats.shape[-1], 256),
            nn.ReLU(),
            nn.Linear(256, 64)
        )
        self.conv1 = GraphConvolutionLayer(enriched_dim, self.hidden_dim)
        self.conv2 = GraphConvolutionLayer(self.hidden_dim, self.output_dim)

        self.constant_MLP = nn.Sequential(
            nn.Linear(enriched_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )
        for m in self.constant_MLP:
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.uniform_(m.bias, -0.2, 0.2)

        self.alpha = 0.5

    def cal_structure(self):
        node_num = self.sim_feats.shape[0]
        node_outs = self.structure_MLP(self.sim_feats.detach())
        A = F.cosine_similarity(node_outs.unsqueeze(0), node_outs.unsqueeze(1), dim=-1)
        A[A < 0] *= 0
        identity = torch.eye(node_num).to(self.device)
        A = (1 - identity) * A + identity
        return A

    def forward(self, abc_feat, def_feat, ref):
        Q = self.q_proj(abc_feat)
        K = self.k_proj(def_feat)
        V = self.v_proj(def_feat)
        attn = torch.bmm(Q, K.transpose(1, 2)) / (Q.shape[-1] ** 0.5)
        attn = F.softmax(attn, dim=-1)
        h_cross = torch.bmm(attn, V)

        x = torch.cat([abc_feat, h_cross], dim=-1)

        bias = self.constant_MLP(torch.zeros(x.shape[1], x.shape[2]).to(self.device))

        A = self.cal_structure()
        D = torch.diag(torch.pow(A.sum(dim=1), -0.5))
        A = torch.matmul(torch.matmul(D, A), D)

        h = self.conv1(x, A)
        h = F.relu(h)
        perturb = self.conv2(h, A)

        bias = torch.tanh(bias) * self.epsilon * self.alpha
        perturb = torch.tanh(perturb) * self.epsilon * (1 - self.alpha)
        perturbation = perturb + bias
        triggers = ref.unsqueeze(-1) + perturbation
        return triggers, perturbation


class TgrPlainGCN(TgrInfluenceGCN):
    """Baseline: identical to TgrInfluenceGCN but without any DEF conditioning
    (GCN input is the ABC context only). Used for the with/without-conditioning ablation."""
    def __init__(self, config, sim_feats, atk_vars, n_tgt_vars, device='cuda'):
        super().__init__(config, sim_feats, atk_vars, n_tgt_vars, device)
        in_dim = self.input_dim
        self.conv1 = GraphConvolutionLayer(in_dim, self.hidden_dim)
        self.constant_MLP = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )
        for m in self.constant_MLP:
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.uniform_(m.bias, -0.2, 0.2)

    def forward(self, abc_feat, def_feat, ref):
        x = abc_feat
        bias = self.constant_MLP(torch.zeros(x.shape[1], x.shape[2]).to(self.device))

        A = self.cal_structure()
        D = torch.diag(torch.pow(A.sum(dim=1), -0.5))
        A = torch.matmul(torch.matmul(D, A), D)

        h = F.relu(self.conv1(x, A))
        perturb = self.conv2(h, A)

        bias = torch.tanh(bias) * self.epsilon * self.alpha
        perturb = torch.tanh(perturb) * self.epsilon * (1 - self.alpha)
        perturbation = perturb + bias
        triggers = ref.unsqueeze(-1) + perturbation
        return triggers, perturbation


class TgrRandom(nn.Module):
    """Baseline: a fixed random trigger, delta ~ U(-eps, eps), sampled once and never trained."""
    def __init__(self, n_tgr_vars, trigger_len, epsilon):
        super().__init__()
        self.register_buffer('template', (torch.rand(n_tgr_vars, trigger_len) * 2 - 1) * epsilon)

    def forward(self, abc_feat, def_feat, ref):
        perturbation = self.template.unsqueeze(0).expand(ref.shape[0], -1, -1)
        triggers = ref.unsqueeze(-1) + perturbation
        return triggers, perturbation
