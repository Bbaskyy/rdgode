import torch
from torch import nn
import torch.nn.functional as F
from torchdiffeq import odeint


class Diffusion(nn.Module):
    """Graph diffusion term of the neural ODE."""

    def __init__(self, num_nodes):
        super(Diffusion, self).__init__()
        self.alpha_vec = nn.Parameter(0.8 * torch.ones(num_nodes))

    def forward(self, t, x, a_diff):
        alpha_vec = torch.sigmoid(self.alpha_vec).unsqueeze(-1).unsqueeze(-1).unsqueeze(0)
        eye = torch.eye(a_diff.shape[1], device=x.device).unsqueeze(0).repeat(a_diff.shape[0], 1, 1)
        a_diff = a_diff - eye
        diff = torch.einsum('k ij, k jlm->k ilm', a_diff, x)
        return alpha_vec * diff


class Reaction(nn.Module):
    """Reaction term of the neural ODE."""

    def __init__(self, num_nodes, feature_dim, temporal_dim, reaction):
        super(Reaction, self).__init__()
        self.beta_vec = nn.Parameter(0.8 * torch.ones(num_nodes))
        self.w = nn.Parameter(torch.eye(feature_dim))
        self.d = nn.Parameter(torch.zeros(feature_dim) + 1)
        self.w2 = nn.Parameter(torch.eye(temporal_dim))
        self.d2 = nn.Parameter(torch.zeros(temporal_dim) + 1)
        self.reaction = reaction

    def forward(self, t, x, a_topk):
        beta_vec = torch.sigmoid(self.beta_vec).unsqueeze(-1).unsqueeze(-1).unsqueeze(0)

        if self.reaction == 'AHUW':
            xa = torch.einsum('kij, kjlm->kilm', a_topk, x)
            d = torch.clamp(self.d, min=0, max=1)
            w = torch.mm(self.w * d, torch.t(self.w))
            xw = torch.einsum('ijkl, lm->ijkm', x, w)
            d2 = torch.clamp(self.d2, min=0, max=1)
            w2 = torch.mm(self.w2 * d2, torch.t(self.w2))
            xw2 = torch.einsum('ijkl, km->ijml', x, w2)
            reac = xa - x + xw - x + xw2 - x

        elif self.reaction == 'AHU':
            xa = torch.einsum('kij, kjlm->kilm', a_topk, x)
            d2 = torch.clamp(self.d2, min=0, max=1)
            w2 = torch.mm(self.w2 * d2, torch.t(self.w2))
            xw2 = torch.einsum('ijkl, km->ijml', x, w2)
            reac = xa - x + xw2 - x

        elif self.reaction == 'LHUW':
            xa = torch.einsum('kij, kjlm->kilm', a_topk, x)
            d = torch.clamp(self.d, min=0, max=1)
            w = torch.mm(self.w * d, torch.t(self.w))
            xw = torch.einsum('ijkl, lm->ijkm', x, w)
            d2 = torch.clamp(self.d2, min=0, max=1)
            w2 = torch.mm(self.w2 * d2, torch.t(self.w2))
            xw2 = torch.einsum('ijkl, km->ijml', x, w2)
            reac = -xa + xw - x + xw2 - x

        elif self.reaction == 'H(1-H)':
            reac = x * (1 - x)

        elif self.reaction == 'H(1-H^2)':
            reac = x * (1 - torch.pow(x, 2))

        elif self.reaction == 'H(H-H^2)':
            reac = x * (x - torch.pow(x, 2))

        elif self.reaction == 'H0':
            reac = x / 5

        else:
            raise ValueError('Unknown reaction mechanism: ' + str(self.reaction))

        return beta_vec * reac


class ODEblock(nn.Module):
    """Euler solver for a neural ODE with an extra adjacency argument."""

    def __init__(self, odefunc, t=torch.tensor([0, 1])):
        super(ODEblock, self).__init__()
        self.t = t
        self.odefunc = odefunc

    def forward(self, x, adj=None):
        t = self.t.type_as(x)
        func = lambda t, y: self.odefunc(t, y, adj)
        z = odeint(func, x, t, method='euler')[1]
        return z


class DiffODEG(nn.Module):
    def __init__(self, num_nodes, time):
        super(DiffODEG, self).__init__()
        self.odeblock = ODEblock(Diffusion(num_nodes), t=torch.tensor([0, time]))

    def forward(self, x, a_diff):
        return F.relu(self.odeblock(x, a_diff))


class ReacODEG(nn.Module):
    def __init__(self, num_nodes, feature_dim, temporal_dim, time, reaction):
        super(ReacODEG, self).__init__()
        self.odeblock = ODEblock(
            Reaction(num_nodes, feature_dim, temporal_dim, reaction),
            t=torch.tensor([0, time]),
        )

    def forward(self, x, a_topk):
        return F.relu(self.odeblock(x, a_topk))
