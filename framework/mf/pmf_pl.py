import torch.nn as nn
from numpy.random import RandomState
import torch


class PMF(torch.nn.Module):
    def __init__(self, config, lam_u=0.03, lam_v=0.03):
        super().__init__()
        self.config = config
        self.lam_u = nn.Parameter(torch.randn(1, 1))
        self.lam_v = nn.Parameter(torch.randn(1, 1))

    def forward(self, u_features, v_features, data):
        # non_zero_mask = (matrix != -1).type(torch.FloatTensor)
        predicted = (u_features @ v_features.T).to(self.config.device)

        u_regularization = self.lam_u * torch.sum(u_features.norm(dim=1))
        v_regularization = self.lam_v * torch.sum(v_features.norm(dim=1))

        predicted = (predicted + u_regularization + v_regularization)

        return predicted
