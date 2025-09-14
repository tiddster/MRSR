import torch
import torch.nn as nn

class SVD(nn.Module):
    def __init__(self, config):
        super(SVD, self).__init__()
        self.config = config
        self.bu = nn.Parameter(torch.randn(config.user_num))
        self.bi = nn.Parameter(torch.randn(config.item_num))

        self.avg_rating = config.avg_rating

    def forward(self, u_features, v_features, data):
        user_id, item_id, _, _, _, _, _ = data
        user_id = user_id.to(self.config.device)
        item_id = item_id.to(self.config.device)

        # U, lamb, V = torch.linalg.svd(rating_matrix)
        # U, lamb, V = U.to(self.config.device), lamb.to(self.config.device), V.to(self.config.device)
        #
        # u = U[user_id, :].squeeze(1)
        # v = V[:, item_id].squeeze(1)
        # lamb = lamb.unsqueeze(1)
        predicted = (u_features @ v_features.T).to(self.config.device)
        pred = self.avg_rating + self.bu[user_id] + self.bi[item_id] + predicted
        return pred.to(self.config.device)
