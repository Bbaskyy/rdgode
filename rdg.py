import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from odegcn import DiffODEG, ReacODEG


class Chomp1d(nn.Module):
    """Remove the extra entries added on the right by padding."""

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :, :-self.chomp_size].contiguous()


class TemporalConvNet(nn.Module):
    """Stack of dilated temporal convolutions with residual connections."""

    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        for i, out_channels in enumerate(num_channels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            padding = (kernel_size - 1) * dilation_size
            conv = nn.Conv2d(in_channels, out_channels, (1, kernel_size),
                             dilation=(1, dilation_size), padding=(0, padding))
            conv.weight.data.normal_(0, 0.01)
            layers.append(nn.Sequential(
                conv,
                Chomp1d(padding),
                nn.ReLU(),
                nn.Dropout(dropout),
            ))

        self.network = nn.Sequential(*layers)
        self.downsample = nn.Conv2d(num_inputs, num_channels[-1], (1, 1)) if num_inputs != num_channels[-1] else None
        if self.downsample:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """Args: x of shape (B, N, T, F)."""
        y = x.permute(0, 3, 1, 2)
        if self.downsample:
            y = self.network(y) + self.downsample(y)
        y = F.relu(y)
        return y.permute(0, 2, 3, 1)


class RDG(nn.Module):
    """Reaction-Diffusion Graph network for spatio-temporal forecasting."""

    def __init__(self, num_nodes, num_features, num_timesteps_input, num_timesteps_output, A_se_hat, args):
        super(RDG, self).__init__()
        self.topk = args.topk
        self.blocks = args.blocks
        self.attention = args.attention
        self.order = args.order

        self.wk = nn.Parameter(torch.ones(num_timesteps_input, num_timesteps_input))
        self.wq = nn.Parameter(torch.ones(num_timesteps_input, num_timesteps_input))
        self.dk = 1
        self.register_buffer('a_raw', A_se_hat)
        self.at_fc = nn.Linear(2 * num_timesteps_input, 1)

        self.encoderTCN1 = nn.ModuleList(
            [TemporalConvNet(num_inputs=num_features, num_channels=[64, 32, 64]) for _ in range(self.blocks)]
        )
        self.decoderTCN1 = nn.ModuleList(
            [TemporalConvNet(num_inputs=64, num_channels=[64, 32, 64]) for _ in range(self.blocks)]
        )
        self.encoderTCN2 = nn.ModuleList(
            [TemporalConvNet(num_inputs=64, num_channels=[64, 32, 64]) for _ in range(self.blocks)]
        )
        self.decoderTCN2 = nn.ModuleList(
            [TemporalConvNet(num_inputs=64, num_channels=[64, 32, 64]) for _ in range(self.blocks)]
        )

        self.batch_norm1 = nn.ModuleList([nn.BatchNorm2d(num_nodes) for _ in range(self.blocks)])
        self.batch_norm2 = nn.ModuleList([nn.BatchNorm2d(num_nodes) for _ in range(self.blocks)])

        self.diff1 = nn.ModuleList([DiffODEG(num_nodes, time=5) for _ in range(self.blocks)])
        self.rea1 = nn.ModuleList(
            [ReacODEG(num_nodes, 64, num_timesteps_input, time=5, reaction=args.reaction) for _ in range(self.blocks)]
        )
        self.diff2 = nn.ModuleList([DiffODEG(num_nodes, time=5) for _ in range(self.blocks)])
        self.rea2 = nn.ModuleList(
            [ReacODEG(num_nodes, 64, num_timesteps_input, time=5, reaction=args.reaction) for _ in range(self.blocks)]
        )

        self.pred = nn.Sequential(
            nn.Linear(num_timesteps_input * 64, num_timesteps_output * 64),
            nn.ReLU(),
            nn.Linear(num_timesteps_output * 64, num_timesteps_output * 32),
            nn.ReLU(),
            nn.Linear(num_timesteps_output * 32, num_timesteps_output),
        )

    def a_diff_at(self, x):
        """Build the adjacency matrix with the temporal attention mechanism."""
        x = x.squeeze(-1)
        x_i = x.unsqueeze(2)
        x_j = x.unsqueeze(1)
        x_i = x_i.expand(-1, -1, x.size(1), -1)
        x_j = x_j.expand(-1, x.size(1), -1, -1)
        concat_x = torch.cat([x_i, x_j], dim=-1)
        e = F.leaky_relu(self.at_fc(concat_x).squeeze(-1))
        a_diff = e * self.a_raw.unsqueeze(0)
        return F.softmax(a_diff, dim=-1)

    def a_diff_o(self, x):
        """Build the adjacency matrix with learned node projections."""
        x = x.squeeze(-1)
        a1 = torch.einsum('kjl, lm->kjm', x, self.wk)
        a2 = torch.einsum('kjl, lm->kjm', x, self.wq).permute(0, 2, 1)
        a = torch.einsum('k jl,k lm->kjm', a1, a2) / self.dk
        a_diff = a * self.a_raw.unsqueeze(0)
        return F.softmax(a_diff, dim=2)

    def a_topk_no(self, x):
        """Keep the top-k pivotal nodes per sample and normalize the adjacency."""
        x = x.squeeze(-1)
        adj_score = torch.einsum('nij, njk->nik', x, x.transpose(1, 2))
        adj_score = adj_score * self.a_raw
        score = adj_score.sum(dim=1) + adj_score.sum(dim=2)

        num_nodes = x.size(1)
        k = math.floor(self.topk * num_nodes)
        _, topk_indices = torch.topk(score, k, dim=1)

        batch = x.size(0)
        node_mask = torch.zeros(batch, num_nodes, dtype=torch.bool, device=x.device)
        node_mask.scatter_(1, topk_indices, True)
        mask = node_mask.unsqueeze(2) | node_mask.unsqueeze(1)

        adj_score = adj_score * mask
        return F.softmax(F.sigmoid(adj_score), dim=-1)

    def forward(self, x):
        if self.attention == 'w':
            a_diff = self.a_diff_o(x)
        elif self.attention == 'at':
            a_diff = self.a_diff_at(x)
        else:
            raise ValueError('Unknown attention mechanism: ' + str(self.attention))

        a_order = torch.linalg.matrix_power(a_diff, self.order - 1)
        a_topk = self.a_topk_no(x)
        A_topk = torch.matmul(a_order, a_topk)

        outs = []
        for i in range(self.blocks):
            out = self.encoderTCN1[i](x)
            out_diff1 = self.diff1[i](out, a_diff)
            out_rea1 = self.rea1[i](out, A_topk)
            out = self.batch_norm1[i](out_diff1 + out_rea1)
            out = self.decoderTCN1[i](out)

            out = self.encoderTCN2[i](out)
            out_diff2 = self.diff2[i](out, a_diff)
            out_rea2 = self.rea2[i](out, A_topk)
            out = self.batch_norm2[i](out_diff2 + out_rea2)
            out = self.decoderTCN2[i](out)
            outs.append(out)

        x = torch.max(torch.stack(outs), dim=0)[0]
        x = x.reshape((x.shape[0], x.shape[1], -1))
        return self.pred(x)
